"""Bounded-memory streaming Offline IQL pipeline for contiguous source-v3 RL streams (§2, §3)."""

from __future__ import annotations

import copy
import gzip
import math
import queue
import random
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch import Tensor

from kanachan.constants import (
    MAX_LENGTH_OF_PROGRESSION_FEATURES,
    MAX_NUM_ACTION_CANDIDATES,
    MAX_NUM_ACTIVE_SPARSE_FEATURES,
    NUM_NUMERIC_FEATURES,
    NUM_TYPES_OF_PROGRESSION_FEATURES,
    NUM_TYPES_OF_SPARSE_FEATURES,
    SEAT_INDEX,
    SEAT_OFFSET,
)
from kanachan.data.validation import check_terminal_identity
from kanachan.training.core.public_actions import SKIP, compatible_calls, override_limit
from kanachan.structured_v2 import (
    DEFAULT_REWARD_WEIGHTS,
    OFFSETS_136,
    PAD_ACTION_ID,
    permute_structured_batch,
    validate_reward_weights,
)
from kanachan.training.core.dataset_fingerprint import (
    SOURCE_V3_RL_FORMAT_VERSION,
    combine_dataset_identity,
    compute_iql_preprocess_fingerprint,
    compute_reward_plugin_sha256,
    compute_source_data_fingerprint,
    ddp_sync_local_call,
    resolve_dataset_source_files,
    resolve_dataset_source_with_manifest,
)
from kanachan.training.core.offline_rl.data_iterator import DataIterator
from kanachan.training.core.ranking import scores_to_ranks
from kanachan.training.core.rl.rewards import configured_reward
from kanachan.training.grp import FrozenGRP, FrozenGRPPBRSReward, load_frozen_grp
from kanachan.training.iql.joint_v2 import attach_structured_v2_transition_features

_SENTINEL = object()


def _episode_returns(reward: Tensor, discount: Tensor, done: Tensor) -> Tensor:
    """Compute observed returns on the ordered CPU trajectory before sampling."""
    # Iterate Python scalars rather than dispatching several ops per CPU row.
    values = reward.float().tolist()
    gamma = discount.float().tolist()
    stop = done.tolist()
    future = 0.0
    for i in reversed(range(len(values))):
        future = values[i] + (0.0 if stop[i] else gamma[i] * future)
        values[i] = future
    return torch.tensor(values, dtype=torch.float32, device="cpu")


def _overridden_skips(
    sp: Tensor, pr: Tensor, ca: Tensor, act: Tensor, npr: Tensor, eor: Tensor, rs: Tensor,
    *, histories: dict[tuple[int, int, int], list[int]] | None = None, nu: Tensor | None = None,
) -> Tensor:
    # Restrict Python decoding to actual skips with a legal call.
    limits = torch.zeros_like(act, dtype=torch.long)
    chosen = ca.gather(1, act.long()[:, None]).squeeze(1)
    skip = (chosen == SKIP) & ((ca >= 222) & (ca < 543)).any(-1)
    lengths = (pr != NUM_TYPES_OF_PROGRESSION_FEATURES).sum(-1)
    for i in skip.nonzero().flatten().tolist():
        length = int(lengths[i])
        following = None
        if histories is not None:
            assert nu is not None
            key = (int(sp[i, 7]) - 75, int(sp[i, 8]) - 78, int(nu[i, 0]))
            history = histories[key]
            if history[:length] != pr[i, :length].tolist():
                raise RuntimeError(f"Conflicting cross-seat public history in round {key}.")
            if length < len(history):
                following = history[length]
        elif not eor[i] and length < npr.shape[1]:
            following = int(npr[i, length])
        limits[i] = override_limit(
            int(sp[i, SEAT_INDEX]) - SEAT_OFFSET, int(pr[i, length - 1]),
            following, rs[i].tolist() if following is None and eor[i] else (),
        )
    return compatible_calls(ca, limits).any(-1)


def _bridge_overridden_skips(game: dict[str, Tensor]) -> None:
    """Fold each run into its trusted predecessor, stopping at plugin episode boundaries."""
    mask = game["overridden_skip"]
    predecessors = (mask[1:] & ~mask[:-1]).nonzero().flatten().tolist()
    if not predecessors:
        return
    # Plugins may return views, including expanded scalars with stride zero.
    for key in ("reward", "discount", "done"):
        game[key] = game[key].clone()
    reward, discount, done = game["reward"], game["discount"], game["done"]
    for start in predecessors:
        if done[start]:
            continue
        end = start
        r, gamma = float(reward[start]), float(discount[start])
        while end + 1 < len(mask) and mask[end + 1] and not done[end]:
            end += 1
            r += gamma * float(reward[end])
            gamma *= float(discount[end])
        reward[start], discount[start] = r, gamma
        for name in ("nsp", "nnu", "npr", "nca", "done", "eog"):
            game[name][start].copy_(game[name][end])
    if not torch.isfinite(reward).all():
        raise RuntimeError("Non-finite reward after folding overridden skips.")


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFF_FFFF_FFFF_FFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFF_FFFF_FFFF_FFFF
    return z ^ (z >> 31)


def _block_owner_perm(seed: int, block_idx: int, world_size: int) -> tuple[int, ...]:
    """Deterministic per-block permutation across ranks eliminating seat/class aliasing."""
    if world_size <= 1:
        return (0,)
    arr = list(range(world_size))
    base = (int(seed) * 0xD1342543DE82EF95 + int(block_idx) * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
    for i in range(world_size - 1, 0, -1):
        j = _splitmix64(base + i) % (i + 1)
        arr[i], arr[j] = arr[j], arr[i]
    return tuple(arr)


def _resolve_rl_source_files(source: Path | Sequence[Path]) -> list[Path]:
    files, _ = resolve_dataset_source_files(source, kind="rl", split="train")
    return files


def _extract_raw_seat(sparse_col: str, *, loc: str) -> int:
    tokens = sparse_col.split(",")
    if len(tokens) <= SEAT_INDEX:
        raise RuntimeError(f"Malformed sparse column (too short for seat) at {loc}.")
    try:
        seat_val = int(tokens[SEAT_INDEX]) - SEAT_OFFSET
    except ValueError as exc:
        raise RuntimeError(f"Non-integer seat token in sparse column at {loc}.") from exc
    if not 0 <= seat_val < 4:
        raise RuntimeError(
            f"Invalid observer seat {seat_val} (token={tokens[SEAT_INDEX]!r}) at {loc}."
        )
    return seat_val


def _extract_raw_temporal_meta(
    cols: list[str], *, loc: str
) -> tuple[int, tuple[int, int, int], list[int], int, int]:
    """Parse ``(seat, (chang, ju, ben), prog_tokens, left_tiles, is_own_turn)`` before rewrite."""
    sp_toks = cols[1].split(",")
    nu_toks = cols[2].split(",")
    if len(sp_toks) < 10 or len(nu_toks) < 1:
        raise RuntimeError(f"Malformed sparse/numeric header at {loc}.")
    try:
        seat_val = int(sp_toks[SEAT_INDEX]) - SEAT_OFFSET
        chang = int(sp_toks[7]) - 75
        ju = int(sp_toks[8]) - 78
        left_tiles = int(sp_toks[9]) - 82
        ben = int(nu_toks[0])
        prog_tokens = [int(t) for t in cols[3].split(",") if t != ""]
        cand_tokens = [int(t) for t in cols[4].split(",") if t != ""]
    except ValueError as exc:
        raise RuntimeError(f"Non-integer token in RL state columns at {loc}.") from exc
    if not (0 <= seat_val < 4 and 0 <= chang < 3 and 0 <= ju < 4 and 0 <= left_tiles <= 69 and ben >= 0):
        raise RuntimeError(
            f"Invalid RL temporal header at {loc}: seat={seat_val}, round=({chang},{ju},{ben}), left={left_tiles}."
        )
    if not prog_tokens or not cand_tokens:
        raise RuntimeError(f"Empty progression or candidates at {loc}.")
    if prog_tokens[0] != 0:
        raise RuntimeError(f"Progression missing BOS=0 at {loc}.")
    if len(cand_tokens) > 30:
        raise RuntimeError(
            f"Candidate count {len(cand_tokens)} exceeds V2 upper bound 30 at {loc}."
        )
    if any(cand_tokens[i] >= cand_tokens[i + 1] for i in range(len(cand_tokens) - 1)):
        raise RuntimeError(
            f"Action candidates must be strictly ascending and unique at {loc}."
        )
    is_own_turn = 1 if any(0 <= c < 221 for c in cand_tokens) else 0
    return seat_val, (chang, ju, ben), prog_tokens, left_tiles, is_own_turn


def _validate_rl_source_prefix(
    source_files: Sequence[Path],
    *,
    allow_all_terminal_stream: bool,
    require_nonempty_uuid: bool,
    max_scan_rows_per_file: int = 256,
) -> None:
    """Fast per-file prefix guard rejecting BC datasets or duplicated (uuid, seat) terminals early."""
    for fpath in source_files:
        scanned_rows = 0
        non_terminal_rows = 0
        seen_terminal_keys: set[tuple[str, int]] = set()
        with _open_rl_text(fpath) as fp:
            for line_no, raw_line in enumerate(fp, start=1):
                if scanned_rows >= max_scan_rows_per_file:
                    break
                stripped = raw_line.rstrip("\r\n")
                if not stripped:
                    break
                cols = stripped.split("\t")
                if len(cols) not in (8, 10, 12):
                    break
                try:
                    seat = _extract_raw_seat(cols[1], loc=f"{fpath}:{line_no}")
                except RuntimeError:
                    break
                row_uuid = cols[0]
                if require_nonempty_uuid and not row_uuid.strip():
                    raise RuntimeError(
                        f"Empty game UUID at {fpath}:{line_no} while require_nonempty_uuid=True."
                    )
                scanned_rows += 1
                if len(cols) == 8:
                    if row_uuid.strip():
                        key = (row_uuid, seat)
                        if key in seen_terminal_keys:
                            raise RuntimeError(
                                f"Duplicate terminal row for (uuid={row_uuid!r}, seat={seat}) "
                                f"at {fpath}:{line_no} — likely a BC dataset passed to StreamingIQLDataset."
                            )
                        seen_terminal_keys.add(key)
                else:
                    non_terminal_rows += 1
        if not allow_all_terminal_stream and scanned_rows >= 8 and non_terminal_rows == 0:
            raise RuntimeError(
                f"Prefix of {scanned_rows} rows in {fpath} contains only 8-column "
                "terminal rows with zero 10/12-column RL transitions — likely a BC dataset passed "
                "to StreamingIQLDataset. Pass allow_all_terminal_stream=True only for verified "
                "all-single-step RL streams."
            )


def _open_rl_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def _apply_suit_perm_transition(
    td: TensorDict, perm_idx: int
) -> TensorDict:
    """Apply consistent suit permutation `perm_idx` to current state, action, and non-terminal next state."""
    if perm_idx == 0:
        return td
    # Resolve the current/next risk jointly. Both raw and structured fields
    # are transformed in the same traversal, including the chosen action slot.
    out = permute_structured_batch(td, perm_idx)
    done = td["next", "done"].bool()
    for key in ("sparse", "progression", "candidates", "v2_tile_feats", "v2_events",
                "v2_cand_ids", "v2_cand_mask", "v2_cand_mode", "v2_cand_dyn"):
        if key in td["next"].keys():
            value = out["next", key]
            mask = done.view(-1, *([1] * (value.ndim - 1)))
            out["next", key] = torch.where(mask, td["next", key], value)
    return out


class _CompactTransitionReservoir:
    """Fixed-capacity raw transition store with LIFO rollback support.

    Algorithm R maintains uniform expected slot inclusion per ingested transition *appearance*
    over the ingested prefix (``M / total_seen``). Across multiple passes, the same logical
    transition may appear in multiple ingested occurrences (so unique-item coverage can be
    < 1 even when ``M == N_unique`` while expected slot multiplicity remains uniform).
    """

    def __init__(self, max_size: int) -> None:
        if max_size < 1:
            raise ValueError("reservoir_size must be >= 1.")
        self.max_size = int(max_size)
        self.cap = 0
        self.length = 0
        self.total_seen = 0
        self._bufs: dict[str, Tensor] = {}

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.cap:
            return
        new_cap = max(256, self.cap * 2 if self.cap > 0 else 256, needed)
        new_cap = min(self.max_size, new_cap)
        specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
            "sp": ((MAX_NUM_ACTIVE_SPARSE_FEATURES,), torch.int16),
            "nu": ((NUM_NUMERIC_FEATURES,), torch.int32),
            "pr": ((MAX_LENGTH_OF_PROGRESSION_FEATURES,), torch.int16),
            "ca": ((MAX_NUM_ACTION_CANDIDATES,), torch.int16),
            "act": ((), torch.uint8),
            "nsp": ((MAX_NUM_ACTIVE_SPARSE_FEATURES,), torch.int16),
            "nnu": ((NUM_NUMERIC_FEATURES,), torch.int32),
            "npr": ((MAX_LENGTH_OF_PROGRESSION_FEATURES,), torch.int16),
            "nca": ((MAX_NUM_ACTION_CANDIDATES,), torch.int16),
            "reward": ((), torch.float32),
            "discount": ((), torch.float32),
            "done": ((), torch.bool),
            "eog": ((), torch.bool),
            "final_rank": ((), torch.int8),
            "final_rank_weight": ((), torch.float32),
            "mc_return": ((), torch.float32),
            "overridden_skip": ((), torch.bool),
        }
        new_bufs: dict[str, Tensor] = {}
        for name, (shape_tail, dtype) in specs.items():
            t = torch.empty((new_cap, *shape_tail), dtype=dtype, device="cpu")
            if self.length > 0 and name in self._bufs:
                t[: self.length].copy_(self._bufs[name][: self.length])
            new_bufs[name] = t
        self._bufs = new_bufs
        self.cap = new_cap

    def ingest_game(
        self, game: dict[str, Tensor], rng: torch.Generator
    ) -> tuple[list[tuple[int, dict[str, Tensor] | None]], int, int]:
        """Insert one complete game via Algorithm R and return ``(undo_log, prev_len, prev_total_seen)``."""
        prev_len = self.length
        prev_seen = self.total_seen
        n_rows = int(game["act"].shape[0])
        if n_rows == 0:
            return [], prev_len, prev_seen
        if "overridden_skip" not in game:
            game = {**game, "overridden_skip": torch.zeros(n_rows, dtype=torch.bool)}
        self._ensure_capacity(min(self.max_size, self.length + n_rows))
        undo: list[tuple[int, dict[str, Tensor] | None]] = []

        # Keep only the pre-game value of each overwritten, previously live slot.
        # Newly appended slots disappear when length is restored.
        saved_slots: set[int] = set()
        prev_rng = rng.get_state()
        try:
            for r in range(n_rows):
                self.total_seen += 1
                if self.length < self.max_size:
                    slot = self.length
                    self.length += 1
                else:
                    # Vitter Algorithm R: slot inclusion probability M / total_seen per transition.
                    j = int(torch.randint(0, self.total_seen, (1,), generator=rng).item())
                    if j >= self.max_size:
                        continue
                    slot = j
                    if slot < prev_len and slot not in saved_slots:
                        prev = {k: v[slot].clone() for k, v in self._bufs.items()}
                        undo.append((slot, prev))
                        saved_slots.add(slot)

                for k, buf in self._bufs.items():
                    buf[slot].copy_(game[k][r].to(dtype=buf.dtype))
        except BaseException:
            self.rollback_ingest(undo, prev_len, prev_seen)
            rng.set_state(prev_rng)
            raise
        return undo, prev_len, prev_seen

    def rollback_ingest(
        self,
        undo: list[tuple[int, dict[str, Tensor] | None]],
        prev_length: int,
        prev_total_seen: int,
    ) -> None:
        for slot, prev in reversed(undo):
            if prev is not None:
                for k, t in prev.items():
                    self._bufs[k][slot].copy_(t)
        self.length = int(prev_length)
        self.total_seen = int(prev_total_seen)

    def sample_batch(
        self,
        batch_size: int,
        rng: torch.Generator,
    ) -> dict[str, Tensor]:
        if self.length <= 0:
            raise RuntimeError("Cannot sample from empty RL transition reservoir.")
        if self.length >= batch_size:
            if batch_size * 4 < self.length:
                # O(batch_size) exact uniform ordered sampling without replacement (sparse Fisher-Yates).
                swaps: dict[int, int] = {}
                picked: list[int] = []
                n = self.length
                for i in range(batch_size):
                    j = int(torch.randint(i, n, (1,), generator=rng).item())
                    val_j = swaps.get(j, j)
                    val_i = swaps.get(i, i)
                    picked.append(val_j)
                    swaps[j] = val_i
                idx = torch.tensor(picked, dtype=torch.long)
            else:
                idx = torch.randperm(self.length, generator=rng)[:batch_size]
        else:
            idx = torch.randint(0, self.length, (batch_size,), generator=rng)
        return {k: v[idx].clone() for k, v in self._bufs.items()}

    def shuffle_batch(
        self,
        incoming: list[dict[str, Tensor]],
        batch_size: int,
        rng: torch.Generator,
        snap: dict[str, Any],
    ) -> dict[str, Tensor]:
        """Emit a random live row per incoming row, then drain at EOF.

        Simulate the swaps on integer indices first. This handles repeated
        draws of a slot (even when batch_size > capacity) without copying
        every field of every transition in a Python loop.
        """
        n = self.length
        count = sum(int(chunk["act"].shape[0]) for chunk in incoming)
        # Stage rows [0, count) from the stream followed by the old contents
        # of touched slots. At most 2 * batch_size old rows need undo data.
        old_slots: list[int] = []
        live: dict[int, int] = {}
        emitted: list[int] = []

        def stage_index(slot: int) -> int:
            if slot not in live:
                live[slot] = count + len(old_slots)
                old_slots.append(slot)
            return live[slot]

        if count:
            for i, slot in enumerate(torch.randint(n, (count,), generator=rng).tolist()):
                emitted.append(stage_index(slot))
                live[slot] = i
        while n and len(emitted) < batch_size:
            # Uniformly remove one row by moving the last live row into its slot.
            slot = int(torch.randint(n, (), generator=rng).item())
            emitted.append(stage_index(slot))
            n -= 1
            if slot != n:
                live[slot] = stage_index(n)
            del live[n]

        old_idx = torch.tensor(old_slots, dtype=torch.long)
        emit_idx = torch.tensor(emitted, dtype=torch.long)
        dst_idx = torch.tensor(list(live), dtype=torch.long)
        src_idx = torch.tensor(list(live.values()), dtype=torch.long)
        backup: dict[str, Tensor] = {}
        if snap["res_len"]:
            snap["shuffle_undo"] = old_idx, backup
        raw: dict[str, Tensor] = {}
        for k, buf in self._bufs.items():
            old = buf.index_select(0, old_idx)
            backup[k] = old
            staged = torch.cat([chunk[k] for chunk in incoming] + [old]) if count else old
            raw[k] = staged.index_select(0, emit_idx)
            if live:
                buf.index_copy_(0, dst_idx, staged.index_select(0, src_idx))
        self.length = n
        self.total_seen += count
        return raw

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_size": self.max_size,
            "length": self.length,
            "total_seen": self.total_seen,
            "buffers": {k: v[: self.length].clone() for k, v in self._bufs.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["max_size"]) != self.max_size:
            raise ValueError(
                f"Reservoir max_size mismatch: {state['max_size']} != {self.max_size}."
            )
        length = int(state["length"])
        self.length = 0
        self.total_seen = int(state["total_seen"])
        if length > 0:
            self._ensure_capacity(length)
            saved_bufs = state["buffers"]
            for k, buf in self._bufs.items():
                # Legacy checkpoints without these targets can resume with
                # auxiliaries disabled. Their recipes never enable dense labels.
                if k not in saved_bufs and k in ("final_rank_weight", "mc_return", "overridden_skip"):
                    buf[:length].zero_()
                    continue
                buf[:length].copy_(saved_bufs[k][:length].to(dtype=buf.dtype))
            self.length = length


class StreamingIQLDataset:
    """Bounded-memory streaming RL dataset with per-pass shuffle or cumulative Algorithm R.

    In ``shuffle`` mode, every owned transition is emitted exactly once per
    complete pass (apart from a dropped partial batch). The default warmup
    fills the buffer before the first draw. A shorter warmup grows the window
    by up to one batch each subsequent step. Full prefill selects the legacy
    reservoir mode even when shuffle was requested.

    Reservoir multi-pass policy:
    - ``_reservoir`` and ``_reservoir.total_seen`` remain cumulative across ``reset_pass()`` calls.
      After ``p`` complete passes over ``N`` owned transitions, each occurrence has marginal
      inclusion probability ``min(1, M / (p*N))``. Retained rows can be sampled repeatedly.
    - ``pass_transitions_seen``, ``pass_target_batches``, and ``pass_batches_emitted`` measure ONLY the
      current source traversal and are reset to ``(0, None, 0)`` in ``reset_pass()`` while
      ``pass_index`` increments by 1.
    - ``_ingest_rng``, ``_sample_rng``, and ``_aug_rng`` advance monotonically across passes so repeated
      passes remain bit-reproducible from checkpoints yet explore distinct sampling/augmentation draws.
    - Full prefill limits pass zero to the retained population, with a short last batch
      when needed. Subsequent passes resume streaming ingestion and the normal budget.
    - Pre-EOF ingestion for each batch advances until the reservoir has reached ``warmup_transitions``
      AND ``pass_transitions_seen >= (pass_batches_emitted + 1) * batch_size`` (or EOF), guaranteeing no
      double-counted warmup transitions and no spurious extra batches on long games (``L > batch_size``).
    """

    def __init__(
        self,
        source: Path | Sequence[Path],
        *,
        batch_size: int = 32,
        reservoir_size: int = 4096,
        warmup_transitions: int | None = None,
        reward_scheme: str = "placement",
        reward_fn: Any | None = None,
        reward_plugin_path: Path | None = None,
        grp: FrozenGRP | Path | None = None,
        score_unit: float = 10000.0,
        round_weight: float = 0.2,
        discount_factor: float = 1.0,
        rewrite_rooms: int | None = None,
        rewrite_grades: int | None = None,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
        suit_augmentation: bool = False,
        aug_seed: int = 1337,
        enable_early_shape_hint: bool = False,
        reward_weights: tuple[float, float, float, float] | None = None,
        max_prefetch: int = 2,
        max_games: int | None = None,
        max_batches: int | None = None,
        schema_version: str | None = None,
        allow_all_terminal_stream: bool = False,
        require_nonempty_uuid: bool = False,
        verify_source_per_rank: bool = False,
        prefill_full_pass: bool = False,
        sampling_mode: str = "shuffle",
        mask_overridden_skips: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(f"Invalid distributed coordinates rank={rank}, world_size={world_size}.")
        if max_prefetch < 0:
            raise ValueError("max_prefetch must be >= 0.")
        if sampling_mode not in ("shuffle", "reservoir"):
            raise ValueError(f"Unknown IQL sampling_mode: {sampling_mode!r}.")

        is_ddp = bool(
            int(world_size) > 1 and dist.is_available() and dist.is_initialized()
        )
        self.source_files, manifest_entries = ddp_sync_local_call(
            lambda: resolve_dataset_source_with_manifest(source, kind="rl", split="train"),
            is_ddp=is_ddp,
            phase="iql_resolve_source",
        )
        self.batch_size = int(batch_size)
        self.reservoir_size = int(reservoir_size)
        self.prefill_full_pass = bool(prefill_full_pass)
        self.sampling_mode = "reservoir" if self.prefill_full_pass else sampling_mode
        self.mask_overridden_skips = bool(mask_overridden_skips)
        self.warmup_transitions = (
            min(self.reservoir_size, max(0, int(warmup_transitions)))
            if warmup_transitions is not None
            else self.reservoir_size
        )
        self.reward_scheme = str(reward_scheme)
        self._custom_placement = (
            reward_weights is not None and reward_fn is None
            and self.reward_scheme in ("placement", "round_and_placement")
        )
        self.score_unit = float(score_unit)
        self.round_weight = float(round_weight)
        self.discount_factor = float(discount_factor)
        self.rewrite_rooms = rewrite_rooms
        self.rewrite_grades = rewrite_grades
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.drop_last = bool(drop_last)
        self.suit_augmentation = bool(suit_augmentation)
        self.aug_seed = int(aug_seed)
        self.enable_early_shape_hint = bool(enable_early_shape_hint)
        self.max_prefetch = int(max_prefetch)
        self.max_games = max_games
        self.max_batches = max_batches
        self.schema_version = str(schema_version or SOURCE_V3_RL_FORMAT_VERSION)
        self.allow_all_terminal_stream = bool(allow_all_terminal_stream)
        self.require_nonempty_uuid = bool(require_nonempty_uuid)

        def _validate_source() -> None:
            if self.prefill_full_pass and self.drop_last and self.reservoir_size < self.batch_size:
                raise ValueError("Full prefill with drop_last requires reservoir_size >= batch_size.")
            _validate_rl_source_prefix(
                self.source_files,
                allow_all_terminal_stream=self.allow_all_terminal_stream,
                require_nonempty_uuid=self.require_nonempty_uuid,
            )

        ddp_sync_local_call(_validate_source, is_ddp=is_ddp, phase="iql_validate_prefix")

        def _bind_reward() -> str | None:
            self.grp: FrozenGRP | None = None
            if reward_fn is not None:
                self.reward_fn = reward_fn
                if isinstance(reward_fn, FrozenGRPPBRSReward):
                    self.grp = reward_fn.frozen_grp
            elif self.reward_scheme == "grp_pbrs":
                grp_obj = load_frozen_grp(Path(grp), require_gate=True) if isinstance(grp, (str, Path)) else grp
                if not isinstance(grp_obj, FrozenGRP):
                    raise ValueError("StreamingIQLDataset reward_scheme='grp_pbrs' requires a verified FrozenGRP or Path.")
                self.grp = grp_obj
                self.reward_fn = FrozenGRPPBRSReward(grp_obj)
            else:
                if grp is not None and isinstance(grp, FrozenGRP):
                    self.grp = grp
                self.reward_fn = configured_reward(
                    self.reward_scheme,
                    score_unit=self.score_unit,
                    round_weight=self.round_weight,
                    grp=self.grp,
                )

            if self.reward_scheme == "grp_pbrs" or isinstance(self.reward_fn, FrozenGRPPBRSReward):
                if not math.isclose(float(self.discount_factor), 1.0, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(
                        "FrozenGRPPBRSReward requires discount_factor=1.0 for exact PBRS telescoping."
                    )

            if reward_weights is not None:
                self.reward_weights: tuple[float, float, float, float] = validate_reward_weights(
                    reward_weights
                )
                if self.grp is not None:
                    grp_rw = validate_reward_weights(self.grp.rank_payoffs)
                    rw_f32 = tuple(float(torch.tensor(x, dtype=torch.float32).item()) for x in self.reward_weights)
                    grp_f32 = tuple(float(torch.tensor(x, dtype=torch.float32).item()) for x in grp_rw)
                    if rw_f32 != grp_f32:
                        raise ValueError(
                            f"Explicit reward_weights={self.reward_weights} disagrees with "
                            f"FrozenGRP rank_payoffs={grp_rw} (Fail-Closed)."
                        )
                    self.reward_weights = grp_f32
            elif self.grp is not None:
                self.reward_weights = tuple(
                    float(torch.tensor(x, dtype=torch.float32).item())
                    for x in validate_reward_weights(self.grp.rank_payoffs)
                )
            else:
                self.reward_weights = DEFAULT_REWARD_WEIGHTS

            return (
                compute_reward_plugin_sha256(reward_fn, reward_plugin_path)
                if (reward_fn is not None or reward_plugin_path is not None)
                else None
            )

        reward_plugin_sha = ddp_sync_local_call(
            _bind_reward, is_ddp=is_ddp, phase="iql_bind_reward"
        )
        self.source_data_sha256, self.source_file_fingerprints = compute_source_data_fingerprint(
            self.source_files,
            source_format=self.schema_version,
            max_items=self.max_games,
            shared_across_ranks=is_ddp,
            verify_source_per_rank=bool(verify_source_per_rank),
            expected_manifest_entries=manifest_entries,
        )
        self.preprocess_recipe_sha256 = compute_iql_preprocess_fingerprint(
            enable_early_shape_hint=self.enable_early_shape_hint,
            rewrite_rooms=self.rewrite_rooms,
            rewrite_grades=self.rewrite_grades,
            reward_scheme=self.reward_scheme,
            reward_plugin_sha256=reward_plugin_sha,
            score_unit=self.score_unit,
            round_weight=self.round_weight,
            discount_factor=self.discount_factor,
            grp=self.grp,
            reservoir_size=self.reservoir_size,
            warmup_transitions=self.warmup_transitions,
            batch_size=self.batch_size,
            drop_last=self.drop_last,
            seed=self.seed,
            suit_augmentation=self.suit_augmentation,
            aug_seed=self.aug_seed,
            schema_version=self.schema_version,
            reward_weights=self.reward_weights,
            prefill_full_pass=self.prefill_full_pass,
            sampling_mode=self.sampling_mode,
            mask_overridden_skips=self.mask_overridden_skips,
        )
        self.data_sha256 = combine_dataset_identity(
            self.source_data_sha256, self.preprocess_recipe_sha256
        )

        self._parser_helper = DataIterator(
            path=self.source_files[0],
            num_skip_samples=0,
            rewrite_rooms=self.rewrite_rooms,
            rewrite_grades=self.rewrite_grades,
            local_rank=0,
        )
        # Close the helper's file handle immediately; we stream files explicitly per rank.
        helper_fp = getattr(self._parser_helper, "_DataIterator__fp", None)
        if helper_fp is not None:
            helper_fp.close()
            setattr(self._parser_helper, "_DataIterator__fp", None)
        self._parse_line = self._parser_helper._DataIterator__parse_line

        self._reservoir = _CompactTransitionReservoir(self.reservoir_size)
        self._pending_game: dict[str, Tensor] | None = None
        self._ingest_rng = torch.Generator(device="cpu").manual_seed(self.seed + self.rank * 1_000_003 + 17)
        self._sample_rng = torch.Generator(device="cpu").manual_seed(self.seed + self.rank * 1_000_003 + 31)
        self._aug_rng = torch.Generator(device="cpu").manual_seed(self.aug_seed + self.rank * 1_000_003)

        self._file_idx: int = 0
        self._line_in_file: int = 0
        self._fp: Any = None
        self._lookahead: str | None = None
        self._game_idx: int = 0
        self._cur_game_uuid: str = ""
        self._cur_game_term_mask: int = 0
        self._cur_game_scores: tuple[int, ...] = ()
        self._eof: bool = False
        self.pass_index: int = 0
        self._file_order = self._pass_file_order()
        self.pass_transitions_seen: int = 0
        self.pass_target_batches: int | None = None
        self.pass_batches_emitted: int = 0
        self.total_batches_emitted: int = 0
        self._perm_cache: tuple[int, tuple[int, ...]] | None = None

        self._lock = threading.Lock()
        self._prefetch_queue: queue.Queue[Any] | None = None
        self._stop_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        self._worker_error: BaseException | None = None
        self._error_raised: bool = False
        self._owned_games_in_pass: int = 0
        self._rank_has_zero_games: bool = False
        self._last_batch: TensorDict | None = None
        self._cached_zero_ghost: TensorDict | None = None

    def _game_owner_rank(self, game_idx: int) -> int:
        if self.world_size == 1:
            return 0
        blk = game_idx // self.world_size
        off = game_idx % self.world_size
        if self._perm_cache is None or self._perm_cache[0] != blk:
            self._perm_cache = (blk, _block_owner_perm(self.seed, blk, self.world_size))
        return self._perm_cache[1][off]

    def _pass_file_order(self) -> list[int]:
        # Rank-independent and separate from the replay and augmentation RNGs.
        order = list(range(len(self.source_files)))
        random.Random(_splitmix64(self.seed + self.pass_index)).shuffle(order)
        return order

    def _open_current_file(self) -> bool:
        while self._file_idx < len(self.source_files):
            if self._fp is None:
                self._fp = _open_rl_text(self.source_files[self._file_order[self._file_idx]])
                for _ in range(self._line_in_file):
                    skipped = self._fp.readline()
                    if not skipped:
                        raise RuntimeError(
                            f"Resume cursor line={self._line_in_file} past EOF of {self.source_files[self._file_order[self._file_idx]]}."
                        )
            return True
        return False

    def _close_fp(self) -> None:
        self._lookahead = None
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def _next_seat_matches(self, uuid: str) -> bool:
        # The cursor counts consumed lines only. On rollback/resume the
        # unread line is re-read from that cursor, including in gzip files.
        while self._open_current_file():
            self._lookahead = self._fp.readline()
            if self._lookahead:
                return self._lookahead.partition("\t")[0] == uuid
            self._close_fp()
            self._file_idx += 1
            self._line_in_file = 0
        return False

    def _read_next_owned_game(self) -> dict[str, Tensor] | None:
        """Shard consecutive seats as one physical game, with separate reward episodes."""
        seats: list[list[tuple[Tensor, ...]]] = []
        histories: dict[tuple[int, int, int], list[int]] = {}
        cur_rows: list[tuple[Tensor, ...]] = []
        non_owned_in_progress = False
        cur_uuid: str | None = None
        cur_seat: int | None = None
        expected_next_raw: tuple[str, str, str, str] | None = None
        prev_round_key: tuple[int, int, int] | None = None
        prev_prog: list[int] | None = None
        prev_left_tiles: int | None = None
        prev_is_own: int | None = None
        prev_was_eor: bool = False
        while not self._eof:
            if self.max_games is not None and self._game_idx >= int(self.max_games):
                self._close_fp()
                self._eof = True
                break
            if not self._open_current_file():
                self._eof = True
                break

            line = self._lookahead if self._lookahead is not None else self._fp.readline()
            self._lookahead = None
            if not line:
                self._close_fp()
                if cur_rows or non_owned_in_progress:
                    raise RuntimeError("Incomplete episode at the end of contiguous RL replay data.")
                self._file_idx += 1
                self._line_in_file = 0
                continue

            self._line_in_file += 1
            loc = f"{self.source_files[self._file_order[self._file_idx]]}:{self._line_in_file}"
            stripped = line.rstrip("\r\n")
            if not stripped:
                raise RuntimeError(f"Blank line at {loc}.")
            cols = stripped.split("\t")
            n_cols = len(cols)
            if n_cols not in (8, 10, 12):
                raise RuntimeError(f"Expected 8, 10, or 12 columns at {loc}, got {n_cols}.")

            row_uuid = cols[0]
            if self.require_nonempty_uuid and not row_uuid.strip():
                raise RuntimeError(f"Empty game UUID at {loc} while require_nonempty_uuid=True.")
            row_seat, round_key, prog_tokens, left_tiles, is_own = _extract_raw_temporal_meta(
                cols, loc=loc
            )

            if cur_uuid is not None:
                if row_uuid != cur_uuid:
                    raise RuntimeError(
                        f"RL trajectory UUID changed mid-episode at {loc}: {row_uuid!r} != {cur_uuid!r}."
                    )
                if row_seat != cur_seat:
                    raise RuntimeError(
                        f"RL trajectory crossed observer seats at {loc}: {row_seat} != {cur_seat}."
                    )
                if expected_next_raw is not None and tuple(cols[1:5]) != expected_next_raw:
                    raise RuntimeError(
                        f"RL transition discontinuity at {loc}: next-state features do not match current state."
                    )
                assert prev_round_key is not None and prev_prog is not None
                assert prev_left_tiles is not None and prev_is_own is not None
                if prev_was_eor:
                    if round_key <= prev_round_key:
                        raise RuntimeError(
                            f"RL round_key did not advance across end-of-round at {loc}: "
                            f"{prev_round_key} -> {round_key}."
                        )
                else:
                    if round_key != prev_round_key:
                        raise RuntimeError(
                            f"RL round_key changed without end-of-round at {loc}: "
                            f"{prev_round_key} -> {round_key}."
                        )
                    if len(prog_tokens) < len(prev_prog) or prog_tokens[: len(prev_prog)] != prev_prog:
                        raise RuntimeError(
                            f"RL intra-round progression is not a valid monotonic prefix at {loc}."
                        )
                    if left_tiles > prev_left_tiles:
                        raise RuntimeError(
                            f"RL intra-round remaining wall tiles increased at {loc} "
                            f"({prev_left_tiles} -> {left_tiles}); reversed RL dataset ordering detected. "
                            "Run tools/repair_rl_ordering.py to fix."
                        )
                    if len(prog_tokens) == len(prev_prog):
                        if left_tiles == prev_left_tiles and is_own <= prev_is_own:
                            raise RuntimeError(
                                f"RL duplicate or reversed decision at identical progression and left_tiles at {loc}."
                            )
            else:
                cur_uuid = row_uuid
                cur_seat = row_seat

            is_eog = n_cols == 8
            if is_eog:
                if row_uuid.strip():
                    previous = (
                        (self._cur_game_term_mask, self._cur_game_scores)
                        if row_uuid == self._cur_game_uuid else None
                    )
                    try:
                        self._cur_game_term_mask, self._cur_game_scores = check_terminal_identity(
                            row_uuid, row_seat, map(int, cols[-1].split(",")[10:14]), previous
                        )
                    except ValueError as exc:
                        raise RuntimeError(f"{exc} at {loc}") from exc
                    self._cur_game_uuid = row_uuid
                expected_next_raw = None
                cur_uuid = None
                cur_seat = None
                prev_round_key = None
                prev_prog = None
                prev_left_tiles = None
                prev_is_own = None
                prev_was_eor = False
            else:
                expected_next_raw = (cols[6], cols[7], cols[8], cols[9])
                prev_round_key = round_key
                prev_prog = prog_tokens
                prev_left_tiles = left_tiles
                prev_is_own = is_own
                prev_was_eor = n_cols == 12

            owned = self._game_owner_rank(self._game_idx) == self.rank

            if owned:
                row = self._parse_line(stripped)
                cur_rows.append(row)
                if len(prog_tokens) > len(histories.get(round_key, ())):
                    histories[round_key] = prog_tokens
                if is_eog:
                    seats.append(cur_rows)
                    cur_rows = []
            else:
                non_owned_in_progress = not is_eog

            if not is_eog:
                continue
            # Anonymous synthetic episodes have no reliable cross-seat key.
            if row_uuid.strip() and self._cur_game_term_mask != 0b1111 and self._next_seat_matches(row_uuid):
                continue
            self._game_idx += 1
            if owned:
                self._owned_games_in_pass += 1
                games = [self._finalize_game(rows, histories=histories) for rows in seats]
                if len(games) == 1:
                    return games[0]
                return {k: torch.cat([g[k] for g in games]) for k in games[0]}

        if cur_rows or non_owned_in_progress:
            raise RuntimeError("Incomplete episode at EOF of RL replay stream.")
        return None

    def _finalize_game(
        self, rows: list[tuple[Tensor, ...]], *,
        histories: dict[tuple[int, int, int], list[int]] | None = None,
    ) -> dict[str, Tensor]:
        n = len(rows)
        sp = torch.stack([r[0] for r in rows], dim=0)
        nu = torch.stack([r[1] for r in rows], dim=0)
        pr = torch.stack([r[2] for r in rows], dim=0)
        ca = torch.stack([r[3] for r in rows], dim=0)
        act = torch.stack([r[4] for r in rows], dim=0)
        nsp = torch.stack([r[5] for r in rows], dim=0)
        nnu = torch.stack([r[6] for r in rows], dim=0)
        npr = torch.stack([r[7] for r in rows], dim=0)
        nca = torch.stack([r[8] for r in rows], dim=0)
        rs = torch.stack([r[9] for r in rows], dim=0)
        res = torch.stack([r[10] for r in rows], dim=0)
        eor = torch.stack([r[11] for r in rows], dim=0)
        eog = torch.stack([r[12] for r in rows], dim=0)

        episode = TensorDict(
            {
                "sparse": sp,
                "numeric": nu,
                "progression": pr,
                "candidates": ca,
                "action": act,
                "next": {
                    "sparse": nsp,
                    "numeric": nnu,
                    "progression": npr,
                    "candidates": nca,
                    "round_summary": rs,
                    "results": res,
                    "end_of_round": eor,
                    "end_of_game": eog,
                    "done": eog.clone(),
                },
            },
            batch_size=[n],
            device=torch.device("cpu"),
        )
        with torch.no_grad():
            self.reward_fn(episode, True)
        reward = episode.get(("next", "reward"), None)
        done = episode["next", "done"]
        discount = episode.get(("next", "discount"), None)
        if discount is None:
            discount = torch.full((n,), self.discount_factor, dtype=torch.float32)
        for name, value in (("reward", reward), ("discount", discount), ("done", done)):
            if not isinstance(value, Tensor) or value.shape != (n,):
                raise RuntimeError(f"Reward plugin must produce next.{name} of shape ({n},).")
            if not torch.isfinite(value.float()).all():
                raise RuntimeError(f"Reward plugin produced non-finite next.{name} in float32.")
        if done.dtype != torch.bool:
            raise RuntimeError("Reward plugin next.done must be boolean.")
        if not ((discount >= 0) & (discount <= 1)).all():
            raise RuntimeError("Reward plugin next.discount must be in [0, 1].")
        if (eog.bool() & ~done).any():
            raise RuntimeError("Reward plugin must mark end_of_game as done.")

        final_scores = res[-1:, 10:14].long()
        own_seat = sp[-1, SEAT_INDEX].long() - SEAT_OFFSET
        ranks = scores_to_ranks(final_scores)
        own_rank = int(ranks[0, own_seat].item())
        final_rank = torch.full((n,), own_rank, dtype=torch.int8)
        if self._custom_placement:
            reward = reward.clone()
            reward[-1] += self.reward_weights[own_rank] - DEFAULT_REWARD_WEIGHTS[own_rank]
        mc_return = _episode_returns(reward, discount, done)
        if not torch.isfinite(mc_return).all():
            raise RuntimeError("Reward plugin produced non-finite mc_return.")

        # State labels above always use the original unbridged trajectory.
        game = {
            "sp": sp.to(torch.int16),
            "nu": nu.to(torch.int32),
            "pr": pr.to(torch.int16),
            "ca": ca.to(torch.int16),
            "act": act.to(torch.uint8),
            "nsp": nsp.to(torch.int16),
            "nnu": nnu.to(torch.int32),
            "npr": npr.to(torch.int16),
            "nca": nca.to(torch.int16),
            "reward": reward.float(),
            "discount": discount.float(),
            "done": done,
            "eog": eog.bool(),
            "final_rank": final_rank,
            "final_rank_weight": torch.full((n,), 1.0 / n, dtype=torch.float32),
            "mc_return": mc_return,
            "overridden_skip": _overridden_skips(
                sp, pr, ca, act, npr, eor, rs, histories=histories, nu=nu,
            ),
        }
        if self.mask_overridden_skips:
            _bridge_overridden_skips(game)
        return game

    def _set_pass_budget(self, budget: int) -> None:
        if self.drop_last:
            self.pass_target_batches = budget // self.batch_size
        else:
            self.pass_target_batches = math.ceil(budget / self.batch_size)
        # Only cache permanent zero-game status for single-file streams; multi-file
        # streams reshuffle file order per pass so cross-file grouping can change.
        self._rank_has_zero_games = (
            self._owned_games_in_pass == 0 and len(self.source_files) == 1
        )

    def _next_reservoir_batch(self, snap: dict[str, Any]) -> dict[str, Tensor] | None:
        needed_pass_transitions = (self.pass_batches_emitted + 1) * self.batch_size
        need_full_prefill = (
            self.prefill_full_pass
            and self.pass_index == 0
            and self.pass_batches_emitted == 0
        )
        while not self._eof and (
            need_full_prefill
            or self._reservoir.length < self.warmup_transitions
            or self.pass_transitions_seen < needed_pass_transitions
        ):
            game = self._read_next_owned_game()
            if game is None:
                break
            n_rows = int(game["act"].shape[0])
            # A rollback to an empty reservoir only needs the old counters.
            # Discard each game's transient log immediately during full prefill.
            undo = self._reservoir.ingest_game(game, self._ingest_rng)
            if snap["res_len"] > 0:
                snap["undos"].append(undo)
            del undo
            self.pass_transitions_seen += n_rows

        prefilled = self.prefill_full_pass and self.pass_index == 0
        if self._eof and self.pass_target_batches is None:
            self._set_pass_budget(self._reservoir.length if prefilled else self.pass_transitions_seen)
        if self._eof and self.pass_target_batches is not None:
            if self.pass_batches_emitted >= self.pass_target_batches or self._reservoir.length == 0:
                return None

        sample_size = self.batch_size
        if prefilled:
            remaining = self._reservoir.length - self.pass_batches_emitted * self.batch_size
            sample_size = min(sample_size, remaining)
        return self._reservoir.sample_batch(sample_size, self._sample_rng)

    def _take_shuffle_rows(self, count: int) -> Iterator[dict[str, Tensor]]:
        """Slice complete, reward-labelled games, retaining at most one immutable suffix."""
        while count > 0:
            game = self._pending_game
            if game is None:
                if self._eof:
                    return
                game = self._read_next_owned_game()
                if game is None:
                    return
                self.pass_transitions_seen += int(game["act"].shape[0])
            n = int(game["act"].shape[0])
            take = min(n, count)
            self._pending_game = {k: v[take:] for k, v in game.items()} if take < n else None
            yield {k: v[:take] for k, v in game.items()}
            count -= take

    def _next_shuffle_batch(self, snap: dict[str, Any]) -> dict[str, Tensor] | None:
        store = self._reservoir
        target = min(
            store.max_size,
            max(1, self.warmup_transitions) + self.pass_batches_emitted * self.batch_size,
        )
        for chunk in self._take_shuffle_rows(target - store.length):
            n = int(chunk["act"].shape[0])
            end = store.length + n
            store._ensure_capacity(end)
            for k, buf in store._bufs.items():
                buf[store.length:end].copy_(chunk[k])
            store.length = end
            store.total_seen += n

        incoming = list(self._take_shuffle_rows(self.batch_size))
        if self._eof and self.pass_target_batches is None:
            self._set_pass_budget(self.pass_transitions_seen)
        if self.pass_target_batches is not None and self.pass_batches_emitted >= self.pass_target_batches:
            # With drop_last, the remaining live and incoming rows are the tail.
            store.total_seen += sum(int(chunk["act"].shape[0]) for chunk in incoming)
            store.length = 0
            return None
        raw = store.shuffle_batch(incoming, self.batch_size, self._sample_rng, snap)
        if self.drop_last and self.pass_batches_emitted + 1 == self.pass_target_batches:
            store.length = 0
        return raw

    def _produce_next_raw_with_rollback(self) -> tuple[dict[str, Tensor] | None, dict[str, Any] | None]:
        """Advance the current pass while recording exact LIFO rollback state."""
        if self.max_batches is not None and self.total_batches_emitted >= int(self.max_batches):
            return None, None
        if self._eof and self.pass_target_batches is not None:
            if self.pass_batches_emitted >= self.pass_target_batches:
                return None, None

        snap: dict[str, Any] = {
            "file_idx": self._file_idx,
            "line_in_file": self._line_in_file,
            "game_idx": self._game_idx,
            "cur_game_uuid": self._cur_game_uuid,
            "cur_game_term_mask": self._cur_game_term_mask,
            "cur_game_scores": self._cur_game_scores,
            "eof": self._eof,
            "pass_index": self.pass_index,
            "pass_transitions_seen": self.pass_transitions_seen,
            "pass_target_batches": self.pass_target_batches,
            "pass_batches_emitted": self.pass_batches_emitted,
            "total_batches_emitted": self.total_batches_emitted,
            "owned_games_in_pass": self._owned_games_in_pass,
            "rank_has_zero_games": self._rank_has_zero_games,
            "res_len": self._reservoir.length,
            "res_seen": self._reservoir.total_seen,
            "pending_game": self._pending_game,
            "ingest_rng": self._ingest_rng.get_state().clone(),
            "sample_rng": self._sample_rng.get_state().clone(),
            "aug_rng": self._aug_rng.get_state().clone(),
            "undos": [],
        }
        if hasattr(self.reward_fn, "state_dict") and hasattr(self.reward_fn, "load_state_dict"):
            snap["reward_fn_state"] = copy.deepcopy(self.reward_fn.state_dict())

        try:
            if self.sampling_mode == "shuffle":
                raw = self._next_shuffle_batch(snap)
            else:
                raw = self._next_reservoir_batch(snap)
            if raw is None:
                return None, snap
            perm_idx = (
                int(torch.randint(0, 6, (1,), generator=self._aug_rng).item())
                if self.suit_augmentation
                else 0
            )
            raw["perm_idx"] = torch.tensor(perm_idx, dtype=torch.int64)
            self.pass_batches_emitted += 1
            self.total_batches_emitted += 1
            return raw, snap
        except BaseException:
            self._rollback_snapshot(snap)
            raise

    def _build_tensordict_batch(self, raw: dict[str, Tensor], *, batch_weight: float = 1.0) -> TensorDict:
        bsz = int(raw["act"].shape[0])
        td = TensorDict(
            {
                "sparse": raw["sp"].to(torch.int32),
                "numeric": raw["nu"].to(torch.int32),
                "progression": raw["pr"].to(torch.int32),
                "candidates": raw["ca"].to(torch.int32),
                "action": raw["act"].to(torch.int64),
                "mc_return": raw["mc_return"],
                "overridden_skip": raw["overridden_skip"],
                "batch_weight": torch.full((bsz,), float(batch_weight), dtype=torch.float32),
                "next": {
                    "sparse": raw["nsp"].to(torch.int32),
                    "numeric": raw["nnu"].to(torch.int32),
                    "progression": raw["npr"].to(torch.int32),
                    "candidates": raw["nca"].to(torch.int32),
                    "reward": raw["reward"].float(),
                    "discount": raw["discount"].float(),
                    "done": raw["done"].bool(),
                    "end_of_game": raw["eog"].bool(),
                    "final_rank": raw["final_rank"].to(torch.int64),
                    "final_rank_weight": raw["final_rank_weight"],
                },
            },
            batch_size=[bsz],
            device=torch.device("cpu"),
        )
        td = attach_structured_v2_transition_features(
            td,
            enable_early_shape_hint=self.enable_early_shape_hint,
            reward_weights=self.reward_weights,
        )
        perm_idx = int(raw["perm_idx"].item()) if "perm_idx" in raw else 0
        if perm_idx != 0:
            td = _apply_suit_perm_transition(td, perm_idx)
        return td

    def _rollback_snapshot(self, snap: dict[str, Any]) -> None:
        self._close_fp()
        self._pending_game = snap["pending_game"]
        if "shuffle_undo" in snap:
            slots, backup = snap["shuffle_undo"]
            for k, rows in backup.items():
                self._reservoir._bufs[k].index_copy_(0, slots, rows)
        for undo, prev_len, prev_seen in reversed(snap["undos"]):
            self._reservoir.rollback_ingest(undo, prev_len, prev_seen)
        self._reservoir.length = int(snap["res_len"])
        self._reservoir.total_seen = int(snap["res_seen"])
        self._file_idx = int(snap["file_idx"])
        self._line_in_file = int(snap["line_in_file"])
        self._game_idx = int(snap["game_idx"])
        self._cur_game_uuid = str(snap.get("cur_game_uuid", ""))
        self._cur_game_term_mask = int(snap.get("cur_game_term_mask", 0))
        self._cur_game_scores = tuple(snap.get("cur_game_scores", ()))
        self._eof = bool(snap["eof"])
        self.pass_index = int(snap["pass_index"])
        self.pass_transitions_seen = int(snap["pass_transitions_seen"])
        self.pass_target_batches = snap["pass_target_batches"]
        self.pass_batches_emitted = int(snap["pass_batches_emitted"])
        self.total_batches_emitted = int(snap["total_batches_emitted"])
        self._owned_games_in_pass = int(snap.get("owned_games_in_pass", 0))
        self._rank_has_zero_games = bool(snap.get("rank_has_zero_games", False))
        self._ingest_rng.set_state(snap["ingest_rng"])
        self._sample_rng.set_state(snap["sample_rng"])
        self._aug_rng.set_state(snap["aug_rng"])
        if "reward_fn_state" in snap and hasattr(self.reward_fn, "load_state_dict"):
            self.reward_fn.load_state_dict(snap["reward_fn_state"])

    def _stop_prefetcher(
        self,
        rollback_queued: bool = False,
        *,
        raise_worker_error: bool = True,
    ) -> None:
        if self._worker is None:
            if raise_worker_error and not self._error_raised:
                with self._lock:
                    err = self._worker_error
                if err is not None:
                    self._error_raised = True
                    raise err
            return
        assert self._stop_event is not None and self._prefetch_queue is not None
        self._stop_event.set()
        drained: list[dict[str, Any] | None] = []
        while True:
            try:
                item = self._prefetch_queue.get_nowait()
            except queue.Empty:
                if not self._worker.is_alive():
                    try:
                        item = self._prefetch_queue.get_nowait()
                    except queue.Empty:
                        break
                else:
                    self._worker.join(timeout=0.02)
                    continue
            if item is _SENTINEL:
                continue
            if isinstance(item, tuple) and item[0] == "err":
                with self._lock:
                    if self._worker_error is None:
                        self._worker_error = item[1]
                continue
            if isinstance(item, tuple) and item[0] == "ok":
                drained.append(item[2])
            elif isinstance(item, tuple) and item[0] == "eof":
                drained.append(item[1])
        self._worker.join()
        if rollback_queued and drained:
            # Undo unconsumed queued batches AND pre-fetched EOF transitions in reverse order.
            with self._lock:
                for snap in reversed(drained):
                    if snap is not None:
                        self._rollback_snapshot(snap)
        self._worker = None
        self._prefetch_queue = None
        self._stop_event = None
        if raise_worker_error and not self._error_raised:
            with self._lock:
                err = self._worker_error
            if err is not None:
                self._error_raised = True
                raise err

    def _ensure_prefetcher_started(self) -> None:
        if self.max_prefetch <= 0 or self._worker is not None:
            return
        q: queue.Queue[Any] = queue.Queue(maxsize=self.max_prefetch)
        stop = threading.Event()
        self._prefetch_queue = q
        self._stop_event = stop

        def _put(obj: Any) -> bool:
            while not stop.is_set():
                try:
                    q.put(obj, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _worker_fn() -> None:
            cur_snap: dict[str, Any] | None = None
            try:
                while not stop.is_set():
                    with self._lock:
                        if stop.is_set():
                            break
                        raw, cur_snap = self._produce_next_raw_with_rollback()
                    if raw is None:
                        if not _put(("eof", cur_snap)):
                            with self._lock:
                                if cur_snap is not None:
                                    self._rollback_snapshot(cur_snap)
                        cur_snap = None
                        return
                    td = self._build_tensordict_batch(raw, batch_weight=1.0)
                    if not _put(("ok", td, cur_snap)):
                        with self._lock:
                            if cur_snap is not None:
                                self._rollback_snapshot(cur_snap)
                        cur_snap = None
                        return
                    cur_snap = None
            except BaseException as exc:  # noqa: BLE001
                with self._lock:
                    if cur_snap is not None:
                        self._rollback_snapshot(cur_snap)
                        cur_snap = None
                    if self._worker_error is None:
                        self._worker_error = exc
                _put(("err", exc))

        t = threading.Thread(target=_worker_fn, name="iql-v2-prefetch", daemon=True)
        self._worker = t
        t.start()

    def next_batch(self) -> TensorDict | None:
        if self.max_prefetch > 0:
            with self._lock:
                err = self._worker_error
            if err is not None and (self._error_raised or self._prefetch_queue is None):
                self._stop_prefetcher(rollback_queued=False, raise_worker_error=False)
                self._error_raised = True
                raise err
            self._ensure_prefetcher_started()
            assert self._prefetch_queue is not None
            while True:
                item = self._prefetch_queue.get()
                if item is _SENTINEL or (isinstance(item, tuple) and item[0] == "eof"):
                    self._stop_prefetcher(rollback_queued=False, raise_worker_error=True)
                    return None
                if item[0] == "err":
                    with self._lock:
                        if self._worker_error is None:
                            self._worker_error = item[1]
                    self._stop_prefetcher(rollback_queued=False, raise_worker_error=False)
                    self._error_raised = True
                    raise item[1]
                td = item[1]
                self._last_batch = td
                return td
        else:
            with self._lock:
                raw, cur_snap = self._produce_next_raw_with_rollback()
            if raw is None:
                return None
            try:
                td = self._build_tensordict_batch(raw, batch_weight=1.0)
            except BaseException:
                if cur_snap is not None:
                    with self._lock:
                        self._rollback_snapshot(cur_snap)
                raise
            self._last_batch = td
            return td

    def _empty_ghost_batch(self) -> TensorDict:
        if self._cached_zero_ghost is not None:
            return self._cached_zero_ghost
        bsz = self.batch_size
        sp_toks = [2, 5, 7, 23, 39, 55, 71, 75, 78, 82 + 69, 152 + 1]
        closed_hand = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
        for t37, cnt in sorted(closed_hand.items()):
            for k in range(cnt):
                sp_toks.append(337 + OFFSETS_136[t37] + k)
        sp_toks.append(473 + 32)
        sp_row = torch.full((MAX_NUM_ACTIVE_SPARSE_FEATURES,), NUM_TYPES_OF_SPARSE_FEATURES, dtype=torch.int32)
        sp_row[: len(sp_toks)] = torch.tensor(sp_toks, dtype=torch.int32)
        sp = sp_row.unsqueeze(0).expand(bsz, -1).clone()
        nu = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32).expand(bsz, -1).clone()
        pr = torch.full((bsz, MAX_LENGTH_OF_PROGRESSION_FEATURES), NUM_TYPES_OF_PROGRESSION_FEATURES, dtype=torch.int32)
        pr[:, 0] = 0
        ca = torch.full((bsz, MAX_NUM_ACTION_CANDIDATES), PAD_ACTION_ID, dtype=torch.int32)
        ca[:, 0] = 4
        ca[:, 1] = 44
        ca[:, 2] = 84
        ca[:, 3] = 130
        raw = {
            "sp": sp.to(torch.int16),
            "nu": nu,
            "pr": pr.to(torch.int16),
            "ca": ca.to(torch.int16),
            "act": torch.zeros((bsz,), dtype=torch.uint8),
            "nsp": sp.to(torch.int16),
            "nnu": nu,
            "npr": pr.to(torch.int16),
            "nca": ca.to(torch.int16),
            "reward": torch.zeros((bsz,), dtype=torch.float32),
            "discount": torch.full((bsz,), self.discount_factor, dtype=torch.float32),
            "done": torch.ones((bsz,), dtype=torch.bool),
            "eog": torch.ones((bsz,), dtype=torch.bool),
            "final_rank": torch.zeros((bsz,), dtype=torch.int8),
            "final_rank_weight": torch.zeros((bsz,), dtype=torch.float32),
            "mc_return": torch.zeros((bsz,), dtype=torch.float32),
            "overridden_skip": torch.zeros(bsz, dtype=torch.bool),
        }
        td = self._build_tensordict_batch(raw, batch_weight=0.0)
        self._cached_zero_ghost = td
        return td

    def ghost_batch(self) -> TensorDict:
        """Return a valid zero-weight batch when another DDP rank still has remaining work."""
        if self._last_batch is not None:
            cloned = self._last_batch.clone(recurse=False)
            bsz = int(cloned.batch_size[0])
            cloned["batch_weight"] = torch.zeros((bsz,), dtype=torch.float32)
            return cloned
        return self._empty_ghost_batch().clone(recurse=False)

    def __iter__(self) -> Iterator[TensorDict]:
        while True:
            b = self.next_batch()
            if b is None:
                return
            yield b

    def state_dict(self) -> dict[str, Any]:
        """Pause background prefetch, roll back unconsumed items cleanly, and return exact stream state."""
        self._stop_prefetcher(rollback_queued=True, raise_worker_error=True)
        with self._lock:
            return {
                "format": "kanachan_iql_stream_v2",
                "file_order": self._file_order.copy(),
                "data_sha256": self.data_sha256,
                "source_data_sha256": self.source_data_sha256,
                "preprocess_recipe_sha256": self.preprocess_recipe_sha256,
                "rank": self.rank,
                "world_size": self.world_size,
                "batch_size": self.batch_size,
                "reservoir_size": self.reservoir_size,
                "sampling_mode": self.sampling_mode,
                "pending_game": (
                    {k: v.clone() for k, v in self._pending_game.items()}
                    if self._pending_game is not None else None
                ),
                "file_idx": self._file_idx,
                "line_in_file": self._line_in_file,
                "game_idx": self._game_idx,
                "cur_game_uuid": self._cur_game_uuid,
                "cur_game_term_mask": self._cur_game_term_mask,
                "cur_game_scores": self._cur_game_scores,
                "eof": self._eof,
                "pass_index": self.pass_index,
                "pass_transitions_seen": self.pass_transitions_seen,
                "pass_target_batches": self.pass_target_batches,
                "pass_batches_emitted": self.pass_batches_emitted,
                "total_batches_emitted": self.total_batches_emitted,
                "owned_games_in_pass": self._owned_games_in_pass,
                "rank_has_zero_games": self._rank_has_zero_games,
                "ingest_rng": self._ingest_rng.get_state().clone(),
                "sample_rng": self._sample_rng.get_state().clone(),
                "aug_rng": self._aug_rng.get_state().clone(),
                "reservoir": self._reservoir.state_dict(),
                "reward_fn_state": (
                    copy.deepcopy(self.reward_fn.state_dict())
                    if hasattr(self.reward_fn, "state_dict") and hasattr(self.reward_fn, "load_state_dict")
                    else None
                ),
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            hasattr(self.reward_fn, "state_dict")
            and hasattr(self.reward_fn, "load_state_dict")
            and state.get("reward_fn_state") is None
        ):
            raise ValueError("Missing reward_fn_state for stateful reward plugin.")
        self._stop_prefetcher(rollback_queued=False, raise_worker_error=False)
        with self._lock:
            self._worker_error = None
            self._error_raised = False
            if state.get("format") != "kanachan_iql_stream_v2":
                raise ValueError("Invalid StreamingIQLDataset checkpoint state format (expected v2).")
            if state.get("sampling_mode", "reservoir") != self.sampling_mode:
                raise ValueError("StreamingIQLDataset checkpoint sampling_mode mismatch.")
            if state.get("source_data_sha256") != self.source_data_sha256:
                raise ValueError(
                    "StreamingIQLDataset checkpoint source_data_sha256 mismatch (Fail-Closed)."
                )
            if state.get("preprocess_recipe_sha256") != self.preprocess_recipe_sha256:
                raise ValueError(
                    "StreamingIQLDataset checkpoint preprocess_recipe_sha256 mismatch (Fail-Closed)."
                )
            if state.get("data_sha256") != self.data_sha256:
                raise ValueError("StreamingIQLDataset checkpoint data_sha256 mismatch (Fail-Closed).")
            if int(state["rank"]) != self.rank or int(state["world_size"]) != self.world_size:
                raise ValueError("StreamingIQLDataset checkpoint rank/world_size mismatch.")
            if int(state["batch_size"]) != self.batch_size or int(state["reservoir_size"]) != self.reservoir_size:
                raise ValueError("StreamingIQLDataset checkpoint batch_size/reservoir_size mismatch.")
            self._close_fp()
            self._file_idx = int(state["file_idx"])
            self._line_in_file = int(state["line_in_file"])
            self._game_idx = int(state["game_idx"])
            self._cur_game_uuid = str(state.get("cur_game_uuid", ""))
            self._cur_game_term_mask = int(state.get("cur_game_term_mask", 0))
            self._cur_game_scores = tuple(state.get("cur_game_scores", ()))
            self._eof = bool(state["eof"])
            self.pass_index = int(state["pass_index"])
            self._file_order = self._pass_file_order()
            if state.get("file_order") != self._file_order:
                raise ValueError("StreamingIQLDataset checkpoint file_order mismatch.")
            self.pass_transitions_seen = int(state["pass_transitions_seen"])
            self.pass_target_batches = state["pass_target_batches"]
            self.pass_batches_emitted = int(state["pass_batches_emitted"])
            self.total_batches_emitted = int(state["total_batches_emitted"])
            self._owned_games_in_pass = int(state.get("owned_games_in_pass", 0))
            self._rank_has_zero_games = bool(state.get("rank_has_zero_games", False))
            self._ingest_rng.set_state(state["ingest_rng"].cpu())
            self._sample_rng.set_state(state["sample_rng"].cpu())
            self._aug_rng.set_state(state["aug_rng"].cpu())
            self._reservoir.load_state_dict(state["reservoir"])
            pending = state.get("pending_game")
            self._pending_game = (
                {k: v.cpu().clone() for k, v in pending.items()} if pending is not None else None
            )
            if state.get("reward_fn_state") is not None and hasattr(self.reward_fn, "load_state_dict"):
                self.reward_fn.load_state_dict(copy.deepcopy(state["reward_fn_state"]))

    def reset_pass(self) -> None:
        """Restart the source, preserving RNGs and only the legacy replay population."""
        self._stop_prefetcher(rollback_queued=False, raise_worker_error=False)
        with self._lock:
            self._worker_error = None
            self._error_raised = False
            self._close_fp()
            self._file_idx = 0
            self._line_in_file = 0
            self._game_idx = 0
            self._cur_game_uuid = ""
            self._cur_game_term_mask = 0
            self._owned_games_in_pass = 0
            self._pending_game = None
            if self.sampling_mode == "shuffle":
                self._reservoir.length = 0
            if self._rank_has_zero_games and len(self.source_files) == 1:
                self._eof = True
                self.pass_target_batches = 0
            else:
                self._rank_has_zero_games = False
                self._eof = False
                self.pass_target_batches = None
            self.pass_index += 1
            self._file_order = self._pass_file_order()
            self._cur_game_scores = ()
            self.pass_transitions_seen = 0
            self.pass_batches_emitted = 0

    def close(self) -> None:
        self._stop_prefetcher(rollback_queued=False, raise_worker_error=False)
        with self._lock:
            self._close_fp()
        if hasattr(self._parser_helper, "_DataIterator__fp"):
            fp = getattr(self._parser_helper, "_DataIterator__fp", None)
            if fp is not None:
                fp.close()

    def __enter__(self) -> StreamingIQLDataset:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["StreamingIQLDataset"]
