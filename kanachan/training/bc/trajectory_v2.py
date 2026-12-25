"""Stage-1 Parallel Round-Trajectory BC, Suit Aug, Auxiliary Heads & 9-Family Eval (§4.2)."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.distributed as dist
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from kanachan.constants import (
    MAX_LENGTH_OF_PROGRESSION_FEATURES,
    MAX_NUM_ACTION_CANDIDATES,
    MAX_NUM_ACTIVE_SPARSE_FEATURES,
    MAX_NUM_ROUND_SUMMARY,
    NUM_NUMERIC_FEATURES,
    NUM_RESULTS,
    NUM_TYPES_OF_PROGRESSION_FEATURES,
    NUM_TYPES_OF_ROUND_SUMMARY,
    NUM_TYPES_OF_SPARSE_FEATURES,
    SEAT_INDEX,
    SEAT_OFFSET,
)
from kanachan.model_loader import dump_model, dump_object, load_model
from kanachan.nn.decode_converter import DecodeConverter
from kanachan.nn.decision_decoder import require_tensor
from kanachan.nn.structured_dual_decoder import (
    ARCHITECTURE_ID,
    NextEventHead,
    StructuredActionHead,
    StructuredDualDecoder,
    StructuredStateHead,
    structured_v2_schema,
)
from kanachan.structured_v2 import (
    ACTION_FAMILY_NAMES,
    action_family_id,
    DEFAULT_REWARD_WEIGHTS,
    KANACHAN_ACTION_MANIFEST,
    KANACHAN_ACTION_MANIFEST_SHA256,
    NUM_TYPES_OF_ACTIONS,
    PAD_ACTION_ID,
    PERM_TILE37,
    derive_structured_v2_batch,
    _apply_structured_permutation,
    resolve_suit_permutation,
    validate_reward_weights,
)
from kanachan.training.core.dataset_fingerprint import (
    SOURCE_V3_BC_FORMAT_VERSION,
    bc_aug_seed_for_cursor,
    compute_source_data_fingerprint,
    ddp_sync_local_call,
)
from kanachan.training.core.features import validate_sparse_prefix
from kanachan.training.core.optimizers import (
    OptimizerCoverageError,
    adamw_parameter_groups,
    consolidate_optimizer_state,
    dummy_ddp_zero_loss,
    finalize_ddp_phase_errors,
    move_optimizer_state,
    sync_ddp_step_status,
    validate_optimizer_parameter_coverage,
)
from kanachan.training.core.public_actions import (
    PON, SKIP, check_call_source, compatible_calls, decode_public_action, override_limit,
)
from kanachan.training.core.ranking import scores_to_ranks
from kanachan.training.online.state import atomic_save, capture_rng, cpu_state, restore_rng


def classify_action_id(global_id: int) -> str:
    gid = int(global_id)
    if not 0 <= gid < NUM_TYPES_OF_ACTIONS:
        raise ValueError(f"Invalid global action ID: {gid}")
    row = KANACHAN_ACTION_MANIFEST[gid]
    atype = int(row[0])
    is_riichi = int(row[8])
    if atype == 0:
        return "DISCARD_RIICHI" if is_riichi else "DISCARD_DAMA"
    if atype == 6:
        return "CHI"
    if atype == 7:
        return "PON"
    if atype in (1, 2, 8):
        return "KAN"
    if atype == 3:
        return "TSUMO"
    if atype == 9:
        return "RON"
    if atype == 5:
        return "SKIP"
    if atype == 4:
        return "KYUSHU"
    raise ValueError(f"Unexpected action type {atype} for global action ID {gid}")


FINAL_RANK_T_REF: float = 10.0


@dataclass
class RoundTrajectory:
    """One complete observer round grouped from decision steps."""

    round_events: Tensor  # [L_r, 10] uint8
    round_event_len: int
    decision_event_len: Tensor  # [T] int32
    v2_tile_feats: Tensor  # [T, 34, 70] float32
    v2_global_feats: Tensor  # [T, 48] float32
    v2_player_feats: Tensor  # [T, 4, 32] float32
    v2_cand_ids: Tensor  # [T, 32] int32
    v2_cand_mask: Tensor  # [T, 32] bool
    v2_cand_mode: Tensor  # [T, 32] uint8
    v2_cand_dyn: Tensor  # [T, 32, 8] float32
    candidates: Tensor  # [T, 32] int32
    action_idx: Tensor  # [T] int64
    final_rank: Tensor | None = None  # [T] int64 (-1 if unlabeled)
    observer_total_steps: int | None = None
    uuid: str = ""
    observer_seat: int = 0
    observer_grade: int = 0
    override_limits: Tensor | None = None  # exclusive call-ID bounds per decision


def _open_tsv(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def _parse_int_csv(raw: str, field_name: str, ctx: str) -> list[int]:
    if not raw or not raw.strip():
        raise ValueError(f"{ctx}: Empty {field_name} field.")
    tokens = raw.split(",")
    try:
        return list(map(int, tokens))
    except ValueError:
        # Retain the original whitespace handling and token-specific diagnostics.
        pass
    out: list[int] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            raise ValueError(f"{ctx}: Empty element in {field_name}.")
        try:
            out.append(int(t))
        except ValueError as exc:
            raise ValueError(f"{ctx}: Non-integer token {tok!r} in {field_name}.") from exc
    return out


_SCORE_BOUND = 10_000_000


def _extract_best_effort_round_ctx(parts: list[str], line_no: int | None) -> str:
    prefix = f"line {line_no}" if line_no is not None else "BC line"
    uuid_s = parts[0].strip() if parts and parts[0].strip() else "<missing>"
    round_s = "<unknown>"
    try:
        if len(parts) >= 3:
            sp_tokens = parts[1].split(",")
            nu_tokens = parts[2].split(",")
            if len(sp_tokens) >= 9 and len(nu_tokens) >= 1:
                chang = int(sp_tokens[7]) - 75
                ju = int(sp_tokens[8]) - 78
                ben = int(nu_tokens[0])
                round_s = f"({chang}, {ju}, {ben})"
    except Exception:
        pass
    return f"{prefix} (uuid={uuid_s}, round={round_s})"


def _parse_bc_line_full(
    line: str,
    *,
    allow_unlabeled: bool = True,
    line_no: int | None = None,
) -> tuple[
    str,
    list[int],
    list[int],
    list[int],
    list[int],
    int,
    tuple[int, int, int, int] | None,
    tuple[int, ...] | None,
    tuple[int, ...] | None,
    int,
]:
    """Parse one source-v3 BC line (8 cols) or 6-col unlabeled row, returning summary metadata."""
    stripped = line.rstrip("\r\n")
    parts = stripped.split("\t")
    ctx = _extract_best_effort_round_ctx(parts, line_no)
    line_prefix = f"line {line_no}" if line_no is not None else "BC line"
    if not stripped:
        raise ValueError(f"{ctx}: Blank line in BC source.")
    if len(parts) not in (6, 8):
        raise ValueError(
            f"{ctx}: Expected 8 columns (source-v3) or 6 columns (unlabeled action-only), got {len(parts)}."
        )
    if len(parts) == 6 and not allow_unlabeled:
        raise ValueError(f"{ctx}: Missing round_summary and results columns (expected 8-column source-v3).")

    uuid = parts[0].strip()
    if not uuid:
        raise ValueError(f"{ctx}: Empty game UUID.")

    sp_raw = _parse_int_csv(parts[1], "sparse", ctx)
    if len(sp_raw) > MAX_NUM_ACTIVE_SPARSE_FEATURES:
        raise ValueError(f"{ctx}: Too many sparse features ({len(sp_raw)}).")
    if any(x < 0 or x >= NUM_TYPES_OF_SPARSE_FEATURES for x in sp_raw):
        raise ValueError(f"{ctx}: Sparse feature out of [0, {NUM_TYPES_OF_SPARSE_FEATURES}).")
    try:
        validate_sparse_prefix(sp_raw, end_of_round=False)
    except RuntimeError as exc:
        raise ValueError(f"{ctx}: {exc}") from exc
    sp = sp_raw + [NUM_TYPES_OF_SPARSE_FEATURES] * (MAX_NUM_ACTIVE_SPARSE_FEATURES - len(sp_raw))

    nu = _parse_int_csv(parts[2], "numeric", ctx)
    if len(nu) != NUM_NUMERIC_FEATURES:
        raise ValueError(f"{ctx}: Expected {NUM_NUMERIC_FEATURES} numeric features, got {len(nu)}.")
    if nu[0] < 0 or nu[1] < 0 or any(abs(x) > _SCORE_BOUND for x in nu):
        raise ValueError(f"{ctx}: Numeric feature out of valid range: {nu}.")

    chang = sp[7] - 75
    ju = sp[8] - 78
    ctx = f"{line_prefix} (uuid={uuid}, round=({chang}, {ju}, {nu[0]}))"

    pr_raw = _parse_int_csv(parts[3], "progression", ctx)
    if len(pr_raw) > MAX_LENGTH_OF_PROGRESSION_FEATURES:
        raise ValueError(f"{ctx}: Too many progression features ({len(pr_raw)}).")
    if pr_raw[0] != 0 or any(x < 0 or x >= NUM_TYPES_OF_PROGRESSION_FEATURES for x in pr_raw):
        raise ValueError(f"{ctx}: Invalid progression features.")
    pr = pr_raw + [NUM_TYPES_OF_PROGRESSION_FEATURES] * (MAX_LENGTH_OF_PROGRESSION_FEATURES - len(pr_raw))

    ca_raw = _parse_int_csv(parts[4], "candidates", ctx)
    if len(ca_raw) > MAX_NUM_ACTION_CANDIDATES:
        raise ValueError(f"{ctx}: Too many candidate actions ({len(ca_raw)}).")
    if any(x < 0 or x >= NUM_TYPES_OF_ACTIONS for x in ca_raw):
        raise ValueError(f"{ctx}: Candidate action ID out of [0, {NUM_TYPES_OF_ACTIONS}).")
    if any(ca_raw[i] >= ca_raw[i + 1] for i in range(len(ca_raw) - 1)):
        raise ValueError(f"{ctx}: Candidate action IDs must be strictly ascending: {ca_raw}.")
    ca = ca_raw + [PAD_ACTION_ID] * (MAX_NUM_ACTION_CANDIDATES - len(ca_raw))

    act_raw = parts[5].strip()
    try:
        act = int(act_raw)
    except ValueError as exc:
        raise ValueError(f"{ctx}: Non-integer action index {parts[5]!r}.") from exc
    if not 0 <= act < len(ca_raw):
        raise ValueError(f"{ctx}: Action index {act} out of legal range [0, {len(ca_raw)}).")

    if len(parts) == 6:
        return uuid, sp, nu, pr, ca, act, None, None, None, len(pr_raw)

    # Validate 7th column (round_summary) and 8th column (14-int results)
    rs_raw = _parse_int_csv(parts[6], "round_summary", ctx)
    if len(rs_raw) > MAX_NUM_ROUND_SUMMARY:
        raise ValueError(f"{ctx}: Too many round_summary tokens ({len(rs_raw)}).")
    if any(x < 0 or x >= NUM_TYPES_OF_ROUND_SUMMARY for x in rs_raw):
        raise ValueError(f"{ctx}: round_summary token out of [0, {NUM_TYPES_OF_ROUND_SUMMARY}).")

    res_raw = _parse_int_csv(parts[7], "results", ctx)
    if len(res_raw) != NUM_RESULTS:
        raise ValueError(f"{ctx}: Expected {NUM_RESULTS} fields in results, got {len(res_raw)}.")
    # results layout: [round_delta_scores(4), next_benchang(1), next_num_liqibangs(1), post_round_scores(4), final_game_scores(4)]
    if not 0 <= res_raw[4] < 255 or not 0 <= res_raw[5] < 255:
        raise ValueError(f"{ctx}: Invalid benchang/num_liqibangs in results: {res_raw[4:6]}.")
    if any(abs(s) > _SCORE_BOUND for s in res_raw[0:4] + res_raw[6:14]):
        raise ValueError(f"{ctx}: Score out of valid bounds in results: {res_raw}.")

    final_scores = (res_raw[10], res_raw[11], res_raw[12], res_raw[13])
    return uuid, sp, nu, pr, ca, act, final_scores, tuple(rs_raw), tuple(res_raw), len(pr_raw)


def parse_bc_line(
    line: str,
    *,
    allow_unlabeled: bool = True,
    line_no: int | None = None,
) -> tuple[str, list[int], list[int], list[int], list[int], int, tuple[int, int, int, int] | None]:
    """Parse one source-v3 BC line (8 cols with 14-int results) or explicit 6-col unlabeled row."""
    return _parse_bc_line_full(line, allow_unlabeled=allow_unlabeled, line_no=line_no)[:7]


def _format_round_key_ctx(key: Any) -> str:
    if isinstance(key, tuple) and len(key) == 5 and isinstance(key[0], str):
        uuid, sp_seat, sp_chang, sp_ju, ben = key
        return f"uuid={uuid}, round=({int(sp_chang) - 75}, {int(sp_ju) - 78}, {int(ben)}), seat={int(sp_seat) - SEAT_OFFSET}"
    return repr(key)


def _check_public_action(
    token: int, previous: int, actions: set[int], *, dealer: int, opening: bool, ctx: str,
) -> None:
    """Match the public action exactly. Only the dealer opening has ambiguous moqie."""
    kind, actor, expected = decode_public_action(token)
    allowed = {expected}
    if kind == "dahai" and opening and actor == dealer:
        # Annotation::Annotation retries with moqie=1 on the opening hand.
        allowed.add(expected | 2)
    if not actions.intersection(allowed):
        raise ValueError(
            f"{ctx}: Incomplete round (seat {actor} has actions {sorted(actions)}, "
            f"none matching {kind}, expected exact action {sorted(allowed)})."
        )
    try:
        check_call_source(previous, actor, expected)
    except ValueError as exc:
        raise ValueError(f"{ctx}: {exc}") from exc


def _order_and_validate_prefix_steps(
    sp_t: Tensor,
    nu_t: Tensor,
    pr_t: Tensor,
    ca_t: Tensor,
    feats: dict[str, Tensor],
    *,
    ctx: Any,
    check_v2_events: bool = True,
    actions: Tensor | None = None,
) -> list[int]:
    """Order steps chronologically and reject duplicates or divergent/non-prefix histories."""
    ctx_str = ctx if isinstance(ctx, str) else _format_round_key_ctx(ctx)
    n_steps = int(sp_t.shape[0])
    pr_lens_arr = (pr_t != NUM_TYPES_OF_PROGRESSION_FEATURES).sum(dim=-1).tolist()
    left_arr = (sp_t[:, 9] - 82).tolist()
    is_own_arr = (
        ((ca_t < 221) & (ca_t < NUM_TYPES_OF_ACTIONS)).any(dim=-1).to(torch.int64).tolist()
    )
    order = sorted(
        range(n_steps),
        key=lambda u: (int(pr_lens_arr[u]), -int(left_arr[u]), int(is_own_arr[u]), u),
    )

    # Adjacent pairs reuse each length. Avoid two scalar tensor reads per comparison.
    ev_lens = feats["v2_event_len"].tolist() if check_v2_events else []
    v2_events = feats["v2_events"]
    for pos in range(1, len(order)):
        prev_u = order[pos - 1]
        u = order[pos]
        prev_plen = int(pr_lens_arr[prev_u])
        u_plen = int(pr_lens_arr[u])
        prev_pr = pr_t[prev_u, :prev_plen]
        u_pr_prefix = pr_t[u, :prev_plen]

        if (
            prev_plen == u_plen
            and int(left_arr[prev_u]) == int(left_arr[u])
            and int(is_own_arr[prev_u]) == int(is_own_arr[u])
            and torch.equal(prev_pr, pr_t[u, :u_plen])
        ):
            raise ValueError(
                f"Duplicate decision step in {ctx_str} at progression length {u_plen}."
            )

        if u_plen < prev_plen or not torch.equal(prev_pr, u_pr_prefix):
            raise ValueError(
                f"Divergent or non-prefix progression history in {ctx_str} "
                f"(lengths {prev_plen} -> {u_plen})."
            )

        if check_v2_events:
            if actions is not None and u_plen > prev_plen:
                chosen = int(ca_t[prev_u, int(actions[prev_u])])
                if chosen < 219 or 222 <= chosen < 543:
                    token = int(pr_t[u, prev_plen])
                    _, actor, _ = decode_public_action(token)
                    seat = int(sp_t[prev_u, SEAT_INDEX]) - SEAT_OFFSET
                    if seat != actor:
                        raise ValueError(f"{ctx_str}: Expected public action by seat {seat}, got {actor}.")
                    _check_public_action(
                        token, int(prev_pr[-1]), {chosen}, dealer=int(sp_t[prev_u, 8]) - 78,
                        opening=prev_plen == 1, ctx=ctx_str,
                    )
            prev_ev_len = int(ev_lens[prev_u])
            u_ev_len = int(ev_lens[u])
            if u_ev_len < prev_ev_len or not torch.equal(
                v2_events[prev_u, :prev_ev_len], v2_events[u, :prev_ev_len]
            ):
                raise ValueError(f"Divergent v2_events stream in {ctx_str}.")

    return order


def _validate_games_completeness(
    game_meta: dict[str, tuple[int, int]],
    phys_rounds: dict[tuple[str, int, int, int], dict[str, Any]],
) -> None:
    """Enforce complete-game & complete-round Majsoul rules across source-v3 games."""
    rounds_by_uuid: dict[str, list[tuple[int, int, int, dict[str, Any]]]] = {}
    for (uuid, chang, ju, ben), info in phys_rounds.items():
        r_ctx = f"uuid={uuid}, round=({chang}, {ju}, {ben})"
        game_mode = game_meta[uuid][1]
        if game_mode not in (5, 6):
            raise ValueError(f"{r_ctx}: Expected 4-player Tonpuusen (5) or Hanchan (6) mode, got {game_mode}.")
        max_chang = 1 if game_mode == 5 else 2
        if chang > max_chang:
            raise ValueError(
                f"{r_ctx}: Invalid chang={chang} for game_mode={game_mode} (max={max_chang})."
            )

        if not info.get("table_sum_ok", True):
            raise ValueError(
                f"{r_ctx}: Table point sum conservation failed (expected 100000 including riichi sticks)."
            )

        # Verify cross-seat consistency within physical round (same max_pr prefix & round outcome)
        max_pr: tuple[int, ...] = max(info["all_prs"], key=len)
        if not max_pr or max_pr[0] != 0:
            raise ValueError(f"{r_ctx}: Invalid progression start {max_pr[:1]}.")
        for pr_seq in info["all_prs"]:
            if pr_seq != max_pr[: len(pr_seq)]:
                raise ValueError(f"{r_ctx}: Observer seats disagree on progression inside round.")

        # Dealer must open the round at progression == (0,)
        seat_prs: dict[int, set[tuple[int, ...]]] = info["seat_prs"]
        if ju not in seat_prs or (0,) not in seat_prs[ju]:
            raise ValueError(f"{r_ctx}: Truncated round start (missing dealer {ju} opening step).")
        if info.get("init_nu") is None:
            raise ValueError(f"{r_ctx}: Missing initial round state at dealer opening progression=(0,).")

        # Forced post-riichi discards need no annotation. Verify all other actions exactly.
        seat_pr_actions: dict[tuple[int, tuple[int, ...]], set[int]] = info.get("seat_pr_actions", {})
        riichi_active = [False, False, False, False]
        for i in range(1, len(max_pr)):
            try:
                kind, actor, event_action = decode_public_action(max_pr[i])
                is_riichi = kind == "dahai" and bool(event_action & 1)
            except ValueError as exc:
                raise ValueError(f"{r_ctx}: {exc}") from exc
            prefix_i = max_pr[:i]
            chosen_acts = seat_pr_actions.get((actor, prefix_i), set())
            # A riichi player can SKIP an opponent discard at prefix_i (e.g., pass ron)
            # before automatically tsumogiri-discarding their own draw without an own-turn row.
            forced = (
                riichi_active[actor]
                and kind == "dahai"
                and (event_action & 3) == 2
                and (not chosen_acts or chosen_acts == {SKIP})
            )
            if not forced:
                if prefix_i not in seat_prs.get(actor, ()):
                    raise ValueError(
                        f"{r_ctx}: Incomplete round (missing seat {actor} decision at progression length {i} for {kind})."
                    )
                _check_public_action(
                    max_pr[i], max_pr[i - 1], chosen_acts,
                    dealer=ju, opening=i == 1, ctx=f"{r_ctx}, progression length {i}",
                )
            if is_riichi:
                riichi_active[actor] = True

        # Validate trailing decision steps & structural encoding against round_summary
        rs_raw: tuple[int, ...] = info["rs_raw"]
        if not rs_raw:
            raise ValueError(f"{r_ctx}: Empty round_summary.")
        if rs_raw[0] <= 15:
            if len(rs_raw) > 3:
                raise ValueError(f"{r_ctx}: Win round_summary has too many codes: {rs_raw}.")
            ron_winners: set[int] = set()
            for code in rs_raw:
                if code <= 3:
                    if len(rs_raw) != 1:
                        raise ValueError(f"{r_ctx}: Tsumo round_summary cannot combine multiple wins: {rs_raw}.")
                    winner = code
                    expected_acts = {219}
                elif code <= 15:
                    winner = (code - 4) // 3
                    losers = [s for s in range(4) if s != winner]
                    loser = losers[(code - 4) % 3]
                    if winner in ron_winners:
                        raise ValueError(f"{r_ctx}: Duplicate ron winner in round_summary={rs_raw}.")
                    ron_winners.add(winner)
                    if len(max_pr) < 2:
                        raise ValueError(f"{r_ctx}: Missing event triggering ron in round_summary={rs_raw}.")
                    trigger, discarder, _ = decode_public_action(max_pr[-1])
                    if trigger not in {"dahai", "ankan", "kakan"} or loser != discarder:
                        raise ValueError(
                            f"{r_ctx}: Ron loser {loser} disagrees with last event "
                            f"{trigger} by seat {discarder}, round_summary={rs_raw}."
                        )
                    rel_loser = (loser - winner) % 4
                    expected_acts = {543 + rel_loser - 1}
                else:
                    raise ValueError(f"{r_ctx}: Mixed win and non-win round_summary codes: {rs_raw}.")
                # All longest histories equal max_pr after the cross-seat prefix check.
                winning_actions = seat_pr_actions.get((winner, max_pr), set())
                if not (winning_actions & expected_acts):
                    raise ValueError(
                        f"{r_ctx}: Incomplete win round (missing winning decision {sorted(expected_acts)} "
                        f"for seat {winner}, round_summary={rs_raw}, observed={sorted(winning_actions)})."
                    )
        elif 16 <= rs_raw[0] <= 27:
            if not (4 <= len(rs_raw) <= 7) or any(not (16 <= c <= 27) for c in rs_raw):
                raise ValueError(f"{r_ctx}: Invalid exhaustive-draw round_summary={rs_raw}.")
            if info["min_left"] > 4:
                raise ValueError(
                    f"{r_ctx}: Truncated exhaustive-draw round (min left_tiles={info['min_left']} > 4)."
                )
        elif rs_raw[0] == 28:
            if rs_raw != (28,):
                raise ValueError(f"{r_ctx}: Invalid abortive-draw round_summary={rs_raw}.")
        else:
            raise ValueError(f"{r_ctx}: Unknown round_summary code {rs_raw[0]} in {rs_raw}.")

        rounds_by_uuid.setdefault(uuid, []).append((chang, ju, ben, info))

    for uuid, rlist in rounds_by_uuid.items():
        rlist.sort(key=lambda item: (item[0], item[1], item[2]))
        oc, oj, ob, open_info = rlist[0]
        if (oc, oj, ob) != (0, 0, 0):
            raise ValueError(
                f"uuid={uuid}, round=({oc}, {oj}, {ob}): Truncated game; first observed round is not (0, 0, 0)."
            )
        if open_info["init_nu"] != (0, 0, 25000, 25000, 25000, 25000):
            raise ValueError(
                f"uuid={uuid}, round=({oc}, {oj}, {ob}): Expected opening numeric (0, 0, 25000, 25000, 25000, 25000), "
                f"got {open_info['init_nu']}."
            )

        for pos in range(len(rlist)):
            pc, pj, pb, prev_info = rlist[pos]
            p_ctx = f"uuid={uuid}, round=({pc}, {pj}, {pb})"
            prev_rs: tuple[int, ...] = prev_info["rs_raw"]
            prev_res: tuple[int, ...] = prev_info["results"]
            is_last = pos == len(rlist) - 1

            if is_last:
                if prev_rs[0] == 28:
                    raise ValueError(
                        f"{p_ctx}: Game cannot terminate on abortive draw (RecordLiuJu) without subsequent round."
                    )
                post_scores = tuple(int(x) for x in prev_res[6:10])
                final_scores = tuple(int(x) for x in prev_res[10:14])
                if prev_res[4] != 0 or prev_res[5] != 0:
                    if not (prev_res[4] == 0 and prev_rs[0] >= 16 and prev_res[5] > 0 and post_scores != final_scores):
                        raise ValueError(
                            f"{p_ctx}: Final round next_benchang/next_num_liqibangs unexpectedly non-zero: {prev_res[4:6]}."
                        )

                game_mode = game_meta[uuid][1]
                min_end_idx = 3 if game_mode == 5 else 7  # Tonpuusen East-4 (3) vs Hanchan South-4 (7)
                hard_cap_idx = 7 if game_mode == 5 else 11  # Tonpuusen South-4 (7) vs Hanchan West-4 (11)
                if not any(s < 0 for s in post_scores):
                    if (pc * 4 + pj) < min_end_idx:
                        raise ValueError(
                            f"{p_ctx}: Game ended prematurely without tobi; post_scores={post_scores}."
                        )
                    if (pc * 4 + pj) < hard_cap_idx and max(post_scores) < 30000:
                        raise ValueError(
                            f"{p_ctx}: Game ended before hard cap without reaching 30000 threshold; post_scores={post_scores}."
                        )

                if post_scores != final_scores:
                    kyot = int(prev_res[5])
                    top_seat = int(scores_to_ranks(torch.tensor([post_scores], dtype=torch.int64))[0].argmin().item())
                    expected_fin = tuple(
                        post_scores[i] + (1000 * kyot if i == top_seat else 0) for i in range(4)
                    )
                    if not ((prev_rs[0] >= 16 or any(s < 0 for s in post_scores)) and kyot > 0 and final_scores == expected_fin):
                        raise ValueError(
                            f"{p_ctx}: Final round post_scores={post_scores} do not match final_game_scores={final_scores} "
                            f"(kyot={kyot}, top_seat={top_seat})."
                        )
                continue

            cc, cj, cb, curr_info = rlist[pos + 1]
            c_init = curr_info["init_nu"]
            # Legacy C++ annotator Bug #3: on abortive draw (RecordLiuJu), onLiuju() only
            # incremented liqibang on the declaring player while outputting player_states[0],
            # omitting one non-seat-0 final riichi stick from prev_res[5] even though c_init
            # starts the next round with the exact 100,000-conserved scores and riichi sticks.
            legacy_abortive_riichi_bug = (
                prev_rs == (28,)
                and c_init[0] == cb
                and c_init[2:6] == prev_res[6:10]
                and (sum(prev_res[6:10]) + 1000 * c_init[1]) == 100000
                and c_init[1] - prev_res[5] == 1
            )
            if (
                c_init[0] != cb
                or c_init[2:6] != prev_res[6:10]
                or (c_init[1] != prev_res[5] and not legacy_abortive_riichi_bug)
            ):
                raise ValueError(
                    f"{p_ctx}: Score/riichi carryover mismatch into round=({cc}, {cj}, {cb}); "
                    f"prev results={prev_res[4:10]} vs next init={c_init}."
                )

            p_idx = pc * 4 + pj
            c_idx = cc * 4 + cj
            if prev_rs[0] <= 15:
                dealer_won = any(
                    code == pj or (4 <= code <= 15 and (code - 4) // 3 == pj)
                    for code in prev_rs
                )
                if dealer_won:
                    if not (c_idx == p_idx and cb == pb + 1 and prev_res[4] == pb + 1 and prev_res[5] == 0):
                        raise ValueError(
                            f"{p_ctx}: Dealer win transition to round=({cc}, {cj}, {cb}) violates renchan/honba/riichi rules "
                            f"(rs={prev_rs}, res={prev_res[4:6]})."
                        )
                elif not (c_idx == p_idx + 1 and cb == 0 and prev_res[4] == 0 and prev_res[5] == 0):
                    raise ValueError(
                        f"{p_ctx}: Non-dealer win transition to round=({cc}, {cj}, {cb}) violates lunzhuang/honba/riichi rules "
                        f"(rs={prev_rs}, res={prev_res[4:6]})."
                    )
            elif 16 <= prev_rs[0] <= 27:
                if not (cb == pb + 1 and prev_res[4] == pb + 1 and c_idx in (p_idx, p_idx + 1)):
                    raise ValueError(
                        f"{p_ctx}: Exhaustive draw transition to round=({cc}, {cj}, {cb}) violates renchan/lunzhuang/honba rules "
                        f"(rs={prev_rs}, res={prev_res[4:6]})."
                    )
            else:  # prev_rs[0] == 28 (RecordLiuJu)
                if not (c_idx == p_idx and cb == pb + 1 and prev_res[4] == pb + 1):
                    raise ValueError(
                        f"{p_ctx}: Abortive draw transition to round=({cc}, {cj}, {cb}) violates renchan/honba rules "
                        f"(rs={prev_rs}, res={prev_res[4:6]})."
                    )


def _validate_and_stage_bc_lines(
    line_iter: Iterable[tuple[int, str]],
    *,
    allow_unlabeled: bool = False,
    allow_incomplete: bool = False,
    enable_early_shape_hint: bool = False,
    reward_weights: Sequence[float] = DEFAULT_REWARD_WEIGHTS,
    max_rounds: int | None = None,
    derive_full_v2: bool = True,
) -> tuple[list[Any], bool | None, int]:
    """Parse, isolate by UUID, validate completeness, order steps, and build BC round items."""
    # Dict insertion order preserves the first appearance of each observer round.
    raw_groups: dict[
        tuple[Any, ...],
        list[tuple[list[int], list[int], list[int], list[int], int, int]],
    ] = {}
    first_line_by_key: dict[tuple[Any, ...], int] = {}
    scores_by_game: dict[str, tuple[int, int, int, int] | None] = {}
    game_meta: dict[str, tuple[int, int]] = {}
    seen_labeled: bool | None = None

    phys_rounds: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    histories: dict[tuple[str, int, int, int], tuple[int, ...]] = {}

    for line_no, line in line_iter:
        uuid, sp, nu, pr, ca, act, final_scores, rs_raw, res_raw, pr_len = _parse_bc_line_full(
            line, allow_unlabeled=allow_unlabeled, line_no=line_no
        )
        seat = sp[SEAT_INDEX] - SEAT_OFFSET
        chang = sp[7] - 75
        ju = sp[8] - 78
        l_ctx = f"line {line_no} (uuid={uuid}, round=({chang}, {ju}, {nu[0]}))"

        is_labeled = final_scores is not None
        if seen_labeled is None:
            seen_labeled = is_labeled
        elif seen_labeled != is_labeled:
            raise ValueError(
                f"{l_ctx}: Mixed 6-column unlabeled and 8-column labeled rows."
            )

        if not 0 <= seat < 4 or not 0 <= chang < 3 or not 0 <= ju < 4:
            raise ValueError(f"{l_ctx}: Invalid observer seat/chang/ju.")

        meta = (sp[0], sp[1])
        if uuid in game_meta:
            if game_meta[uuid] != meta:
                raise ValueError(
                    f"{l_ctx}: Inconsistent room/mode {game_meta[uuid]} vs {meta}."
                )
        else:
            game_meta[uuid] = meta

        if uuid in scores_by_game:
            if scores_by_game[uuid] != final_scores:
                raise ValueError(
                    f"{l_ctx}: Inconsistent final_game_scores for seat {seat}: "
                    f"{scores_by_game[uuid]} vs {final_scores}."
                )
        else:
            scores_by_game[uuid] = final_scores

        phys_key = (uuid, chang, ju, nu[0])
        pr_tuple = tuple(pr[:pr_len])
        if pr_len > len(histories.get(phys_key, ())):
            histories[phys_key] = pr_tuple
        if rs_raw is not None and res_raw is not None:
            pinfo = phys_rounds.get(phys_key)
            step_table_ok = (nu[2] + nu[3] + nu[4] + nu[5] + 1000 * nu[1]) == 100000
            if pinfo is None:
                pinfo = {
                    "rs_raw": rs_raw,
                    "results": res_raw,
                    "all_prs": [],
                    "seat_prs": {},
                    "seat_pr_actions": {},
                    "min_left": sp[9] - 82,
                    "init_nu": tuple(nu) if pr_len == 1 else None,
                    "table_sum_ok": step_table_ok,
                }
                phys_rounds[phys_key] = pinfo
            else:
                if not step_table_ok:
                    pinfo["table_sum_ok"] = False
                if pr_len == 1:
                    if pinfo["init_nu"] is None:
                        pinfo["init_nu"] = tuple(nu)
                    elif pinfo["init_nu"] != tuple(nu):
                        raise ValueError(
                            f"{l_ctx}: Conflicting initial numeric state at progression=(0,): "
                            f"{pinfo['init_nu']} vs {tuple(nu)}."
                        )
                if (not allow_incomplete) and (
                    pinfo["rs_raw"] != rs_raw or pinfo["results"] != res_raw
                ):
                    raise ValueError(
                        f"{l_ctx}: Conflicting round_summary/results within physical round."
                    )
            pinfo["all_prs"].append(pr_tuple)
            pinfo["seat_prs"].setdefault(seat, set()).add(pr_tuple)
            pinfo["seat_pr_actions"].setdefault((seat, pr_tuple), set()).add(ca[act])
            pinfo["min_left"] = min(int(pinfo["min_left"]), int(sp[9] - 82))

        key = (uuid, sp[SEAT_INDEX], sp[7], sp[8], nu[0])
        steps = raw_groups.get(key)
        if steps is None:
            steps = raw_groups[key] = []
            first_line_by_key[key] = int(line_no)
        steps.append((sp, nu, pr, ca, act, pr_len))

    if not raw_groups:
        return [], seen_labeled, 0
    if not allow_incomplete and seen_labeled is False:
        first_ctx = _format_round_key_ctx(next(iter(raw_groups)))
        raise ValueError(
            f"{first_ctx}: Complete game/round reconstruction requires 8-column source-v3 rows "
            "with round_summary and results."
        )

    if not allow_incomplete:
        _validate_games_completeness(game_meta, phys_rounds)
    # Resolve responses using the longest history across ALL observer seats.
    # A player's own last decision may precede another seat's call or ron.
    summaries = {key: info["rs_raw"] for key, info in phys_rounds.items()}
    phys_rounds.clear()

    # Scores and labeling have already been checked for consistency across all rows.
    ranks_by_game: dict[str, list[int]] = {}
    if seen_labeled:
        scores_t = torch.tensor(list(scores_by_game.values()), dtype=torch.int64)
        ranks_by_game = dict(zip(scores_by_game, scores_to_ranks(scores_t).tolist(), strict=True))

    staged: list[tuple[Any, ...]] = []
    obs_step_totals: dict[tuple[str, int], int] = {}
    weights = validate_reward_weights(reward_weights)
    for key, steps in raw_groups.items():
        sp_t = torch.tensor([s[0] for s in steps], dtype=torch.int32)
        nu_t = torch.tensor([s[1] for s in steps], dtype=torch.int32)
        pr_t = torch.tensor([s[2] for s in steps], dtype=torch.int32)
        ca_t = torch.tensor([s[3] for s in steps], dtype=torch.int32)
        act_t = torch.tensor([s[4] for s in steps], dtype=torch.long)

        feats = derive_structured_v2_batch(
            sp_t, nu_t, pr_t, ca_t,
            enable_early_shape_hint=enable_early_shape_hint,
            reward_weights=weights,
            include_room_level=False,
        )
        # Complete rounds were checked against all seats above. On a partial
        # source we can still verify consecutive observed prefixes per seat.
        order = _order_and_validate_prefix_steps(
            sp_t, nu_t, pr_t, ca_t, feats, ctx=key, actions=act_t if allow_incomplete else None,
        )
        sub_idx = torch.tensor(order, dtype=torch.long)
        ev_lens = feats["v2_event_len"]
        last_i = order[-1]
        l_r = int(ev_lens[last_i].item())
        seat = int(key[1]) - SEAT_OFFSET
        grade = steps[0][0][2 + seat] - 7 - 16 * seat
        if not 0 <= grade < 16:
            raise ValueError(f"{key}: Invalid observer grade {grade}.")
        if any(s[0][2 + seat] != steps[0][0][2 + seat] for s in steps):
            raise ValueError(f"{key}: Observer grade changed within a round.")
        phys_key = (key[0], key[2] - 75, key[3] - 78, key[4])
        history = histories.get(phys_key)
        limits = torch.zeros(len(order), dtype=torch.int16)
        for pos, idx in enumerate(order):
            _, _, pr, ca, act, length = steps[idx]
            if ca[act] != SKIP or history is None or tuple(pr[:length]) != history[:length]:
                continue
            following = history[length] if length < len(history) else None
            limits[pos] = override_limit(seat, pr[length - 1], following, summaries.get(phys_key, ()))
        obs_key = (str(key[0]), int(key[1]))
        final_rank = ranks_by_game[obs_key[0]][obs_key[1] - SEAT_OFFSET] if seen_labeled else None
        obs_step_totals[obs_key] = obs_step_totals.get(obs_key, 0) + int(sub_idx.numel())

        if derive_full_v2:
            r_events = feats["v2_events"][last_i, :l_r].clone()
            rk_t = torch.full((len(order),), final_rank, dtype=torch.long) if final_rank is not None else None
            staged.append(
                (
                    obs_key,
                    RoundTrajectory(
                        round_events=r_events,
                        round_event_len=l_r,
                        decision_event_len=feats["v2_event_len"][sub_idx].to(torch.int32),
                        v2_tile_feats=feats["v2_tile_feats"][sub_idx],
                        v2_global_feats=feats["v2_global_feats"][sub_idx],
                        v2_player_feats=feats["v2_player_feats"][sub_idx],
                        v2_cand_ids=feats["v2_cand_ids"][sub_idx],
                        v2_cand_mask=feats["v2_cand_mask"][sub_idx],
                        v2_cand_mode=feats["v2_cand_mode"][sub_idx],
                        v2_cand_dyn=feats["v2_cand_dyn"][sub_idx],
                        candidates=ca_t[sub_idx],
                        action_idx=act_t[sub_idx],
                        final_rank=rk_t,
                        observer_total_steps=0,
                        uuid=obs_key[0],
                        observer_seat=obs_key[1] - SEAT_OFFSET,
                        observer_grade=grade,
                        override_limits=limits,
                    ),
                )
            )
        else:
            staged.append(
                (
                    obs_key,
                    {
                        "uuid": obs_key[0],
                        "observer_seat": obs_key[1] - SEAT_OFFSET,
                        "observer_grade": grade,
                        "override_limits": limits,
                        "round_event_len": l_r,
                        "num_discards": int((feats["v2_events"][last_i, 1:l_r, 0] == 3).sum()),
                        "sp_t": sp_t[sub_idx],
                        "nu_t": nu_t[sub_idx],
                        "pr_t": pr_t[sub_idx],
                        "ca_t": ca_t[sub_idx],
                        "act_t": act_t[sub_idx],
                        "pr_lens": [steps[i][5] for i in order],
                        "num_steps": int(sub_idx.numel()),
                        "final_rank": final_rank,
                        "observer_total_steps": 0,
                        "first_line_no": int(first_line_by_key[key]),
                    },
                )
            )

    out_items: list[Any] = []
    for obs_key, item in staged:
        if max_rounds is not None and len(out_items) >= max_rounds:
            break
        total_obs = obs_step_totals[obs_key]
        if derive_full_v2:
            item.observer_total_steps = total_obs
        else:
            item["observer_total_steps"] = total_obs
        out_items.append(item)
    return out_items, seen_labeled, len(game_meta)


class InMemoryRoundBCDataSource(list[RoundTrajectory]):
    """List-compatible in-memory RoundTrajectory dataset carrying identity and feature metadata."""

    def __init__(
        self,
        rounds: Iterable[RoundTrajectory],
        *,
        reward_weights: tuple[float, float, float, float] = DEFAULT_REWARD_WEIGHTS,
        source_data_sha256: str = "",
        ordered_sample_sha256: str = "",
        source_files: Sequence[Path] = (),
        source_file_fingerprints: Sequence[dict[str, Any]] = (),
        allow_unlabeled: bool = False,
        allow_incomplete: bool = False,
        enable_early_shape_hint: bool = False,
        max_rounds: int | None = None,
    ) -> None:
        super().__init__(rounds)
        self.reward_weights = validate_reward_weights(reward_weights)
        self.source_data_sha256 = str(source_data_sha256)
        self.source_files = tuple(source_files)
        self.source_file_fingerprints = tuple(source_file_fingerprints)
        self.ordered_sample_sha256 = str(ordered_sample_sha256)
        self.allow_unlabeled = bool(allow_unlabeled)
        self.allow_incomplete = bool(allow_incomplete)
        self.enable_early_shape_hint = bool(enable_early_shape_hint)
        self.max_rounds = max_rounds


def _compute_in_memory_rounds_sha256(rounds: Sequence[RoundTrajectory]) -> str:
    """Compute a deterministic ordered content digest for an in-memory sequence of RoundTrajectory."""
    h = hashlib.sha256()
    h.update(b"kanachan_inmem_bc_rounds_v2:")

    def _add(payload: bytes) -> None:
        h.update(len(payload).to_bytes(8, "little"))
        h.update(payload)

    _add(str(len(rounds)).encode("ascii"))
    schema = fields(RoundTrajectory)
    for r in rounds:
        for field in schema:
            value = getattr(r, field.name)
            _add(field.name.encode("ascii"))
            if isinstance(value, Tensor):
                t = value.detach().cpu().contiguous()
                _add(json.dumps([str(t.dtype), list(t.shape)]).encode("ascii"))
                _add(t.reshape(-1).view(torch.uint8).numpy().tobytes())
            else:
                _add(json.dumps(value, allow_nan=False).encode("utf-8"))
    return h.hexdigest()


def parse_bc_rounds(
    path: Path,
    *,
    max_rounds: int | None = None,
    max_lines: int | None = None,
    enable_early_shape_hint: bool = False,
    reward_weights: Sequence[float] = DEFAULT_REWARD_WEIGHTS,
    allow_unlabeled: bool = False,
    allow_incomplete: bool = False,
) -> InMemoryRoundBCDataSource:
    """Read source-v3 BC TSV/TSV.GZ lines, validate isolation/completeness, and group rounds."""
    rw_valid = validate_reward_weights(reward_weights)
    src_sha, file_fingerprints = compute_source_data_fingerprint(
        [Path(path)],
        source_format=SOURCE_V3_BC_FORMAT_VERSION,
        max_items=max_rounds,
    )
    with _open_tsv(path) as fp:
        def _iter_lines() -> Iterable[tuple[int, str]]:
            for line_no, line in enumerate(fp):
                if max_lines is not None and line_no >= max_lines:
                    break
                yield line_no + 1, line

        rounds, _, _ = _validate_and_stage_bc_lines(
            _iter_lines(),
            allow_unlabeled=allow_unlabeled,
            allow_incomplete=allow_incomplete,
            enable_early_shape_hint=enable_early_shape_hint,
            reward_weights=rw_valid,
            max_rounds=max_rounds,
            derive_full_v2=True,
        )
    return InMemoryRoundBCDataSource(
        rounds,
        reward_weights=rw_valid,
        source_data_sha256=src_sha,
        source_files=(Path(path).resolve(),),
        source_file_fingerprints=file_fingerprints,
        ordered_sample_sha256=_compute_in_memory_rounds_sha256(rounds),
        allow_unlabeled=allow_unlabeled,
        allow_incomplete=allow_incomplete,
        enable_early_shape_hint=enable_early_shape_hint,
        max_rounds=max_rounds,
    )


def build_round_trajectories_from_raw(
    sp: Tensor,
    nu: Tensor,
    pr: Tensor,
    ca: Tensor,
    actions: Tensor,
    round_group_ids: Sequence[Any],
    *,
    final_ranks: Tensor | None = None,
    enable_early_shape_hint: bool = False,
    reward_weights: Sequence[float] = DEFAULT_REWARD_WEIGHTS,
    observer_group_ids: Sequence[Any] | None = None,
) -> list[RoundTrajectory]:
    """Group pre-loaded 4-field tensors into validated single-prefix RoundTrajectory objects."""
    feats = derive_structured_v2_batch(
        sp, nu, pr, ca,
        enable_early_shape_hint=enable_early_shape_hint,
        reward_weights=validate_reward_weights(reward_weights),
        include_room_level=False,
    )
    grouped: dict[Any, list[int]] = {}
    for idx, gid in enumerate(round_group_ids):
        grouped.setdefault(gid, []).append(idx)

    obs_totals: dict[Any, int] = {}
    if observer_group_ids is not None:
        if len(observer_group_ids) != int(sp.shape[0]):
            raise ValueError(
                f"observer_group_ids length {len(observer_group_ids)} != sp.shape[0] {sp.shape[0]}."
            )
        for oid in observer_group_ids:
            obs_totals[oid] = obs_totals.get(oid, 0) + 1

    if final_ranks is not None:
        rk_all = final_ranks.long()
        if not ((rk_all == -1) | ((rk_all >= 0) & (rk_all < 4))).all():
            raise ValueError("final_ranks values must be -1 or in [0, 3].")
        any_lab = bool((rk_all >= 0).any().item())
        all_lab = bool((rk_all >= 0).all().item())
        if any_lab and not all_lab:
            raise ValueError(
                "build_round_trajectories_from_raw: cannot mix labeled and unlabeled final_ranks across rounds."
            )

    rounds: list[RoundTrajectory] = []
    for gid, idxs in grouped.items():
        sub = torch.tensor(idxs, dtype=torch.long)
        sub_sp = sp[sub]
        sub_nu = nu[sub]
        seats_in_group = set(int(x) for x in (sub_sp[:, SEAT_INDEX] - SEAT_OFFSET).tolist())
        if len(seats_in_group) != 1:
            raise ValueError(
                f"build_round_trajectories_from_raw: round group {gid!r} mixes multiple observer seats "
                f"{sorted(seats_in_group)} (each RoundTrajectory must belong to a single observer seat)."
            )
        obs_seat = next(iter(seats_in_group))
        if not 0 <= obs_seat < 4:
            raise ValueError(f"build_round_trajectories_from_raw: invalid observer seat {obs_seat} in {gid!r}.")
        round_keys = {
            (int(sub_sp[j, 7].item()) - 75, int(sub_sp[j, 8].item()) - 78, int(sub_nu[j, 0].item()))
            for j in range(int(sub.shape[0]))
        }
        if len(round_keys) != 1:
            raise ValueError(
                f"build_round_trajectories_from_raw: round group {gid!r} spans multiple physical rounds {sorted(round_keys)}."
            )
        sub_feats = {k: v[sub] for k, v in feats.items()}
        local_order = _order_and_validate_prefix_steps(
            sub_sp, sub_nu, pr[sub], ca[sub], sub_feats, ctx=gid, check_v2_events=True, actions=actions[sub]
        )
        order = sub[torch.tensor(local_order, dtype=torch.long)]
        last_i = int(order[-1].item())
        l_r = int(feats["v2_event_len"][last_i].item())
        rk_round: Tensor | None = None
        if final_ranks is not None:
            rk_vals = final_ranks[order].long()
            if bool((rk_vals >= 0).all().item()):
                rk_round = rk_vals
        t_player: int | None = None
        if observer_group_ids is not None:
            oids = {observer_group_ids[i] for i in idxs}
            if len(oids) != 1:
                raise ValueError(f"Round group {gid!r} spans multiple observer_group_ids: {oids!r}.")
            t_player = obs_totals[next(iter(oids))]
        rounds.append(
            RoundTrajectory(
                round_events=feats["v2_events"][last_i, :l_r].clone(),
                round_event_len=l_r,
                decision_event_len=feats["v2_event_len"][order].to(torch.int32),
                v2_tile_feats=feats["v2_tile_feats"][order],
                v2_global_feats=feats["v2_global_feats"][order],
                v2_player_feats=feats["v2_player_feats"][order],
                v2_cand_ids=feats["v2_cand_ids"][order],
                v2_cand_mask=feats["v2_cand_mask"][order],
                v2_cand_mode=feats["v2_cand_mode"][order],
                v2_cand_dyn=feats["v2_cand_dyn"][order],
                candidates=ca[order],
                action_idx=actions[order].long(),
                final_rank=rk_round,
                observer_total_steps=t_player,
                uuid=str(gid),
                observer_seat=obs_seat,
                observer_grade=int(sub_sp[0, 2 + obs_seat]) - 7 - 16 * obs_seat,
            )
        )
    return InMemoryRoundBCDataSource(
        rounds,
        reward_weights=validate_reward_weights(reward_weights),
        ordered_sample_sha256=_compute_in_memory_rounds_sha256(rounds),
        enable_early_shape_hint=enable_early_shape_hint,
    )


class LengthBucketBatchSampler:
    """Bucketed round sampler minimizing round_events padding with DDP sharding & exact resume."""

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        batch_size: int,
        seed: int = 0,
        bucket_mult: int = 8,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(f"Invalid distributed sampler coordinates rank={rank}, world_size={world_size}.")
        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.bucket_mult = int(bucket_mult)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.cursor = 0
        self.batches: list[list[int]] = []
        self.batch_weights: list[float] = []
        self._build_epoch_batches()

    def _build_epoch_batches(self) -> None:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * 1009)
        n = len(self.lengths)
        if n == 0:
            self.batches = []
            self.batch_weights = []
            self.cursor = 0
            return
        perm = torch.randperm(n, generator=g).tolist()
        if self.drop_last:
            # Truncate the random permutation before sorting the last pool.
            n -= n % self.batch_size
            perm = perm[:n]
        pool_sz = max(self.batch_size, self.batch_size * self.bucket_mult)
        all_batches: list[list[int]] = []
        for s in range(0, n, pool_sz):
            chunk = sorted(perm[s : s + pool_sz], key=lambda i: self.lengths[i])
            for b in range(0, len(chunk), self.batch_size):
                sl = chunk[b : b + self.batch_size]
                if self.drop_last and len(sl) < self.batch_size:
                    continue
                all_batches.append(sl)
        if not all_batches:
            self.batches = []
            self.batch_weights = []
            self.cursor = 0
            return
        batch_perm = torch.randperm(len(all_batches), generator=g).tolist()
        ordered_batches = [all_batches[i] for i in batch_perm]

        if self.world_size == 1:
            self.batches = ordered_batches
            self.batch_weights = [1.0] * len(ordered_batches)
        elif self.drop_last:
            usable = (len(ordered_batches) // self.world_size) * self.world_size
            self.batches = ordered_batches[self.rank : usable : self.world_size]
            self.batch_weights = [1.0] * len(self.batches)
        else:
            per_rank = math.ceil(len(ordered_batches) / self.world_size)
            rank_batches: list[list[int]] = []
            rank_weights: list[float] = []
            for k in range(per_rank):
                g_idx = k * self.world_size + self.rank
                if g_idx < len(ordered_batches):
                    rank_batches.append(ordered_batches[g_idx])
                    rank_weights.append(1.0)
                else:
                    rank_batches.append(ordered_batches[-1])
                    rank_weights.append(0.0)
            self.batches = rank_batches
            self.batch_weights = rank_weights
        self.cursor = 0

    def reset_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._build_epoch_batches()

    def assigned_sample_indices(self) -> list[int]:
        """Return unique dataset indices owned by this rank (excluding zero-weight ghost batches)."""
        out: list[int] = []
        for batch, weight in zip(self.batches, self.batch_weights, strict=True):
            if weight > 0.0:
                out.extend(batch)
        return out

    def pending_indexed_batches(self) -> list[tuple[int, list[int], float]]:
        """Snapshot remaining (cursor_pos, indices, batch_weight) without mutating cursor."""
        return [
            (pos, self.batches[pos], self.batch_weights[pos])
            for pos in range(self.cursor, len(self.batches))
        ]

    def iter_pending_indexed_batches(self) -> Iterator[tuple[int, list[int], float]]:
        """Stream remaining (cursor_pos, indices, batch_weight) lazily."""
        for pos in range(self.cursor, len(self.batches)):
            yield pos, self.batches[pos], self.batch_weights[pos]

    def __len__(self) -> int:
        return len(self.batches)

    def iter_weighted_batches(self) -> Iterator[tuple[list[int], float]]:
        while self.cursor < len(self.batches):
            pos = self.cursor
            batch = self.batches[pos]
            weight = self.batch_weights[pos]
            self.cursor += 1
            yield batch, weight

    def __iter__(self) -> Iterator[list[int]]:
        while self.cursor < len(self.batches):
            batch = self.batches[self.cursor]
            self.cursor += 1
            yield batch

    def state_dict(self) -> dict[str, Any]:
        len_sha = hashlib.sha256(
            ",".join(str(x) for x in self.lengths).encode("utf-8")
        ).hexdigest()
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "bucket_mult": self.bucket_mult,
            "num_items": len(self.lengths),
            "lengths_sha256": len_sha,
            "rank": self.rank,
            "world_size": self.world_size,
            "drop_last": self.drop_last,
        }

    def validate_resume_state(self, state: dict[str, Any]) -> tuple[int, int]:
        """Validate without changing state or entering schedule collectives."""
        cur_len_sha = hashlib.sha256(
            ",".join(str(x) for x in self.lengths).encode("utf-8")
        ).hexdigest()
        saved_len_sha = state.get("lengths_sha256")
        if (
            state["seed"] != self.seed
            or state["batch_size"] != self.batch_size
            or int(state.get("bucket_mult", self.bucket_mult)) != self.bucket_mult
            or state["num_items"] != len(self.lengths)
            or (saved_len_sha is not None and saved_len_sha != cur_len_sha)
            or int(state.get("rank", 0)) != self.rank
            or int(state.get("world_size", 1)) != self.world_size
            or bool(state.get("drop_last", False)) != self.drop_last
        ):
            raise ValueError("LengthBucketBatchSampler config mismatch on resume.")
        epoch, cursor = state["epoch"], state["cursor"]
        if type(epoch) is not int or epoch < 0 or not -(1 << 63) <= self.seed + epoch * 1009 < (1 << 64):
            raise ValueError(f"LengthBucketBatchSampler invalid epoch={epoch!r} on resume.")
        if type(cursor) is not int or not 0 <= cursor <= len(self):
            raise ValueError(f"LengthBucketBatchSampler cursor={cursor!r} out of bounds [0, {len(self)}] on resume.")
        return epoch, cursor

    def apply_resume_cursor(self, target_cursor: int) -> None:
        if not 0 <= target_cursor <= len(self.batches):
            raise ValueError(
                f"LengthBucketBatchSampler cursor={target_cursor} out of bounds [0, {len(self.batches)}] on resume."
            )
        self.cursor = target_cursor

    def load_state_dict(self, state: dict[str, Any]) -> None:
        epoch, cursor = self.validate_resume_state(state)
        self.reset_epoch(epoch)
        self.apply_resume_cursor(cursor)


def _permute_events_only(events: Tensor, perm_idx: int) -> Tensor:
    """Apply suit permutation 0..5 to a [..., 10] events tensor."""
    if perm_idx == 0:
        return events
    ev = events.clone()
    p37 = torch.as_tensor(PERM_TILE37[perm_idx].copy(), dtype=ev.dtype, device=ev.device)
    for col in (3, 4, 5):
        valid = (ev[..., 0] > 0) & (ev[..., col] < 37)
        idx = ev[..., col].clamp(0, 36).long()
        ev[..., col] = torch.where(valid, p37[idx], ev[..., col])
    return ev


def _round_override_limits(r: RoundTrajectory) -> Tensor:
    if r.override_limits is not None:
        return r.override_limits
    # Raw/incomplete trajectories can still expose the next public pon/kan.
    pos = r.decision_event_len.long()
    nxt = r.round_events[pos.clamp_max(r.round_event_len - 1)]
    prev = r.round_events[(pos - 1).clamp_min(0)]
    higher = (
        (pos < r.round_event_len) & (prev[:, 0] == 3) & (nxt[:, 1] != 0)
        & ((nxt[:, 0] == 6) | (nxt[:, 0] == 7))
        & (nxt[:, 2] == prev[:, 1]) & (nxt[:, 3] == prev[:, 3])
    )
    return higher.short() * PON


def _choice_weights(
    batch: Mapping[str, Tensor], mode: str, grade_weights: Tensor | None,
) -> Tensor:
    """Effective per-decision policy weights on the caller's device, before batch weighting."""
    legal = batch["candidates"] < NUM_TYPES_OF_ACTIONS
    choice = batch["decision_mask"].bool() & (legal.sum(-1) >= 2)
    if mode == "mask" and "overridden_skip" in batch:
        choice &= ~batch["overridden_skip"].bool()
    elif mode == "partial_label" and "compat_mask" in batch:
        choice &= (legal & ~batch["compat_mask"].bool()).any(-1)
    weights = choice.float()
    if grade_weights is not None and "observer_grade" in batch:
        weights *= grade_weights[batch["observer_grade"].long()][:, None]
    return weights


def collate_round_batch(
    rounds: Sequence[RoundTrajectory],
    *,
    suit_perm_generator: torch.Generator | None = None,
    batch_weight: float = 1.0,
) -> dict[str, Tensor]:
    """Pad variable-length rounds to [B_r, L_max, ...] and [B_r, T_max, ...]."""
    bsz_r = len(rounds)
    l_max = max(r.round_event_len for r in rounds)
    t_max = max(int(r.decision_event_len.shape[0]) for r in rounds)

    round_events = torch.zeros((bsz_r, l_max, 10), dtype=torch.uint8)
    round_events[:, :, 1:3] = 4
    round_events[:, :, 3:6] = 37
    round_event_len = torch.zeros((bsz_r,), dtype=torch.int32)
    dec_event_len = torch.ones((bsz_r, t_max), dtype=torch.int32)
    dec_mask = torch.zeros((bsz_r, t_max), dtype=torch.bool)

    tile_feats = torch.zeros((bsz_r, t_max, 34, 70), dtype=torch.float32)
    global_feats = torch.zeros((bsz_r, t_max, 48), dtype=torch.float32)
    player_feats = torch.zeros((bsz_r, t_max, 4, 32), dtype=torch.float32)
    cand_ids = torch.full((bsz_r, t_max, 32), PAD_ACTION_ID, dtype=torch.int32)
    cand_mask = torch.zeros((bsz_r, t_max, 32), dtype=torch.bool)
    cand_mode = torch.zeros((bsz_r, t_max, 32), dtype=torch.uint8)
    cand_dyn = torch.zeros((bsz_r, t_max, 32, 8), dtype=torch.float32)
    candidates = torch.full((bsz_r, t_max, 32), PAD_ACTION_ID, dtype=torch.int32)
    action_idx = torch.zeros((bsz_r, t_max), dtype=torch.int64)
    final_rank = torch.full((bsz_r, t_max), -1, dtype=torch.int64)
    final_rank_weight = torch.zeros((bsz_r, t_max), dtype=torch.float32)
    observer_grade = torch.tensor([r.observer_grade for r in rounds], dtype=torch.long)
    limits = torch.zeros((bsz_r, t_max), dtype=torch.int16)
    bw = float(batch_weight)

    for b, r in enumerate(rounds):
        lr = r.round_event_len
        t = int(r.decision_event_len.shape[0])
        perm_idx = (
            int(torch.randint(0, 6, (1,), generator=suit_perm_generator).item())
            if suit_perm_generator is not None
            else 0
        )

        if perm_idx != 0:
            # [1, T, ...] reduces the win risk over this observer's entire round.
            perm_idx = int(resolve_suit_permutation(
                {
                    "v2_tile_feats": r.v2_tile_feats.unsqueeze(0),
                    "v2_cand_ids": r.v2_cand_ids.unsqueeze(0),
                },
                torch.tensor([perm_idx], dtype=torch.long),
            ).item())
        r_ev = _permute_events_only(r.round_events, perm_idx)
        round_events[b, :lr] = r_ev
        round_event_len[b] = lr
        dec_event_len[b, :t] = r.decision_event_len
        dec_mask[b, :t] = True

        if perm_idx != 0:
            step_batch = {
                "v2_tile_feats": r.v2_tile_feats,
                "v2_global_feats": r.v2_global_feats,
                "v2_player_feats": r.v2_player_feats,
                "v2_cand_ids": r.v2_cand_ids,
                "v2_cand_mask": r.v2_cand_mask,
                "v2_cand_mode": r.v2_cand_mode,
                "v2_cand_dyn": r.v2_cand_dyn,
                "action": r.action_idx,
            }
            p_batch = _apply_structured_permutation(step_batch, torch.full((t,), perm_idx, dtype=torch.long))
            tf_s = p_batch["v2_tile_feats"]
            gf_s = p_batch["v2_global_feats"]
            pf_s = p_batch["v2_player_feats"]
            cids_s = p_batch["v2_cand_ids"]
            cmask_s = p_batch["v2_cand_mask"]
            cmode_s = p_batch["v2_cand_mode"]
            cdyn_s = p_batch["v2_cand_dyn"]
            cands_s = cids_s
            act_s = p_batch["action"]
        else:
            tf_s = r.v2_tile_feats
            gf_s = r.v2_global_feats
            pf_s = r.v2_player_feats
            cids_s = r.v2_cand_ids
            cmask_s = r.v2_cand_mask
            cmode_s = r.v2_cand_mode
            cdyn_s = r.v2_cand_dyn
            cands_s = r.candidates
            act_s = r.action_idx

        tile_feats[b, :t] = tf_s
        global_feats[b, :t] = gf_s
        player_feats[b, :t] = pf_s
        cand_ids[b, :t] = cids_s
        cand_mask[b, :t] = cmask_s
        cand_mode[b, :t] = cmode_s
        cand_dyn[b, :t] = cdyn_s
        candidates[b, :t] = cands_s
        action_idx[b, :t] = act_s
        limits[b, :t] = _round_override_limits(r)
        if r.final_rank is not None:
            final_rank[b, :t] = r.final_rank
        t_player = float(r.observer_total_steps if r.observer_total_steps is not None else t)
        if r.observer_total_steps is not None and r.observer_total_steps < t:
            raise ValueError(
                f"Invalid observer_total_steps={r.observer_total_steps} < round decision steps {t}."
            )
        final_rank_weight[b, :t] = (FINAL_RANK_T_REF / max(1.0, t_player)) * bw

    # Rebuild slot masks after suit augmentation, which can sort candidates.
    chosen = candidates.gather(-1, action_idx.unsqueeze(-1)).squeeze(-1)
    lower = compatible_calls(candidates, limits) & (chosen == SKIP).unsqueeze(-1)
    compat = lower.scatter(-1, action_idx.unsqueeze(-1), True)
    return {
        "compat_mask": compat,
        "overridden_skip": lower.any(-1),
        "observer_grade": observer_grade,
        "round_events": round_events,
        "round_event_len": round_event_len,
        "decision_event_len": dec_event_len,
        "decision_mask": dec_mask,
        "v2_tile_feats": tile_feats,
        "v2_global_feats": global_feats,
        "v2_player_feats": player_feats,
        "v2_cand_ids": cand_ids,
        "v2_cand_mask": cand_mask,
        "v2_cand_mode": cand_mode,
        "v2_cand_dyn": cand_dyn,
        "candidates": candidates,
        "action": action_idx,
        "final_rank": final_rank,
        "final_rank_weight": final_rank_weight,
        "batch_weight": torch.tensor(bw, dtype=torch.float32),
    }


def _validation_counts(
    backbone: StructuredDualDecoder, policy_head: StructuredActionHead,
    batches: Iterable[dict[str, Tensor]], device: torch.device,
) -> Tensor:
    # Nine (weight, NLL, hits@1, hits@2) rows plus TP/FP/FN for three binary decisions.
    counts = torch.zeros((12, 4), device=device, dtype=torch.float64)
    families = torch.tensor([action_family_id(i) for i in range(NUM_TYPES_OF_ACTIONS)], device=device)
    for batch in batches:
        b = {k: v.to(device=device) for k, v in batch.items()}
        active = b["decision_mask"].bool()
        weight = b.get("batch_weight", counts.new_ones(())).double()
        if weight.ndim == 1 and weight.numel() == active.shape[0]:
            weight = weight[:, None]
        weight = weight.expand_as(active)[active]
        out = backbone.forward_round_trajectory(
            b["round_events"], b["round_event_len"], b["decision_event_len"], active,
            b["v2_tile_feats"], b["v2_global_feats"], b["v2_player_feats"],
            b["v2_cand_ids"], b["v2_cand_mask"], b["v2_cand_mode"], b["v2_cand_dyn"],
        )
        cands = b["candidates"][active]
        actions = b["action"][active].long()
        logits = policy_head(cands, out["encode"]).float()
        legal = cands < NUM_TYPES_OF_ACTIONS
        keep = (weight > 0) & (legal.sum(-1) >= 2)
        if "overridden_skip" in b:
            keep &= ~b["overridden_skip"][active].bool()
        cands, actions, weight = cands[keep], actions[keep], weight[keep]
        lp = F.log_softmax(logits[keep].masked_fill(~legal[keep], -torch.inf), dim=-1)
        by_id = cands.argsort(dim=-1)
        by_score = lp.gather(1, by_id).argsort(dim=-1, descending=True, stable=True)
        top = by_id.gather(1, by_score[:, :2])
        hits = top == actions[:, None]
        nll = -lp.gather(1, actions[:, None]).squeeze(1)
        target = cands.gather(1, actions[:, None]).squeeze(1)
        pred = cands.gather(1, top[:, :1]).squeeze(1)
        rows = torch.stack((weight, nll * weight, hits[:, 0] * weight, hits.any(-1) * weight), dim=1)
        counts[:9].index_add_(0, families[target.long()], rows)
        for row, indicator in enumerate((
            lambda a: (a < 148) & (a % 2 == 1),
            lambda a: (a >= 222) & (a < 543),
            lambda a: (a == 219) | ((a >= 543) & (a < NUM_TYPES_OF_ACTIONS)),
        ), start=9):
            truth, positive = indicator(target), indicator(pred)
            counts[row, :3] += (
                torch.stack((truth & positive, ~truth & positive, truth & ~positive)) * weight
            ).sum(dim=1)
    return counts


@torch.no_grad()
def evaluate_9_action_families(
    backbone: StructuredDualDecoder,
    policy_head: StructuredActionHead,
    batches: Iterable[dict[str, Tensor]],
    *,
    device: torch.device,
    distributed: bool = False,
) -> dict[str, Any]:
    """Reduce weighted raw counts before computing choice-only metrics on unambiguous rows."""
    modes = backbone.training, policy_head.training
    backbone.eval()
    policy_head.eval()
    try:
        counts = ddp_sync_local_call(
            lambda: _validation_counts(backbone, policy_head, batches, device),
            is_ddp=distributed, phase="bc_validation",
        )
        if distributed and dist.is_initialized():
            if dist.get_backend() == "gloo":
                counts = counts.cpu()
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    finally:
        backbone.train(modes[0])
        policy_head.train(modes[1])
    counts = counts.cpu()
    result: dict[str, Any] = {}
    rows = torch.cat((counts[:9], counts[:9].sum(0, keepdim=True)))
    for family, (n, nll, top1, top2) in zip((*ACTION_FAMILY_NAMES, "overall"), rows.tolist(), strict=True):
        result[family] = {
            "count": n, "nll": nll / n if n else 0.0,
            "top1_acc": top1 / n if n else 0.0, "top2_acc": top2 / n if n else 0.0,
        }
    for label, (tp, fp, fn, _) in zip(("riichi", "call", "win"), counts[9:].tolist(), strict=True):
        result["overall"].update({
            f"{label}_precision": tp / (tp + fp) if tp + fp else 0.0,
            f"{label}_recall": tp / (tp + fn) if tp + fn else 0.0,
            f"{label}_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        })
    return result


class TrajectoryBCModel(nn.Module):
    """Combined module wrapping backbone + policy_head + optional NextEvent & FinalRank heads."""

    def __init__(
        self,
        *,
        preset: str | None = "v2_base",
        dimension: int | None = None,
        num_heads: int | None = None,
        dim_feedforward: int | None = None,
        n_d1_layers: int | None = None,
        n_d2_layers: int | None = None,
        use_rel_bias: bool | None = None,
        cand_self_attn: bool = True,
        normalize_cand_branches: bool = True,
        head_type: str | None = None,
        enable_early_shape_hint: bool = False,
        reward_weights: Sequence[float] = DEFAULT_REWARD_WEIGHTS,
        rope_base: float = 10000.0,
        checkpointing: bool = False,
        use_next_event_head: bool = True,
        next_event_weight: float = 0.20,
        use_final_rank_head: bool = False,
        final_rank_weight: float = 0.10,
        label_smoothing: float = 0.0,
        handle_overridden_skips: str = "partial_label",
        min_observer_grade: int | None = None,
        grade_weights: Sequence[float] | None = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(label_smoothing) < 1.0:
            raise ValueError(f"label_smoothing must be in [0.0, 1.0), got {label_smoothing}.")
        self.label_smoothing = float(label_smoothing)
        self.best_validation_nll = math.inf
        if handle_overridden_skips not in ("partial_label", "mask", "none"):
            raise ValueError("handle_overridden_skips must be partial_label, mask or none.")
        if min_observer_grade is not None and not 0 <= min_observer_grade < 16:
            raise ValueError("min_observer_grade must be in [0, 15].")
        weights = tuple(map(float, grade_weights)) if grade_weights is not None else (1.0,) * 16
        if len(weights) != 16 or not all(math.isfinite(w) and w >= 0.0 for w in weights):
            raise ValueError("grade_weights must contain 16 nonnegative finite weights.")
        self.handle_overridden_skips = handle_overridden_skips
        # Use the same FP32 weights for the host counts and the training loss.
        effective = torch.tensor(
            [0.0 if i < (min_observer_grade or 0) else w for i, w in enumerate(weights)],
            device="cpu", dtype=torch.float32,
        )
        self.grade_weights = tuple(effective.tolist())
        if not all(math.isfinite(w) for w in self.grade_weights):
            raise ValueError("grade_weights must be finite in float32.")
        if not any(self.grade_weights):
            raise ValueError("grade_weights must leave at least one positive weight after min_observer_grade.")
        self.register_buffer(
            "_grade_weights", effective.to(device=device),
            persistent=False,
        )
        self.backbone = StructuredDualDecoder(
            preset=preset,
            dimension=dimension,
            num_heads=num_heads,
            dim_feedforward=dim_feedforward,
            n_d1_layers=n_d1_layers,
            n_d2_layers=n_d2_layers,
            use_rel_bias=use_rel_bias,
            cand_self_attn=cand_self_attn,
            normalize_cand_branches=normalize_cand_branches,
            head_type=head_type,
            enable_early_shape_hint=enable_early_shape_hint,
            reward_weights=reward_weights,
            rope_base=rope_base,
            checkpointing=checkpointing,
            device=device,
            dtype=dtype,
        )
        d = self.backbone.dimension
        self.policy_head = StructuredActionHead(
            input_dimension=d,
            head_type=self.backbone.head_type,
            device=device,
            dtype=dtype,
        )
        self.next_event_head: NextEventHead | None = (
            NextEventHead(d, device=device, dtype=dtype)
            if use_next_event_head
            else None
        )
        self.state_head: StructuredStateHead | None = (
            StructuredStateHead(input_dimension=d, final_rank=True, device=device, dtype=dtype)
            if use_final_rank_head
            else None
        )
        self.next_event_weight = float(next_event_weight)
        self.final_rank_weight = float(final_rank_weight)
        if self.next_event_head is not None and self.next_event_weight <= 0.0:
            self.next_event_head.requires_grad_(False)
        if self.state_head is not None:
            # Train only final_rank when state value isn't supervised in BC.
            for p in self.state_head.parameters():
                p.requires_grad_(False)
            if self.final_rank_weight > 0.0 and self.state_head.final_rank is not None:
                self.state_head.final_rank.requires_grad_(True)
                # FinalRank uses RMSNorm + first linear layers as well!
                self.state_head.norm.requires_grad_(True)
                self.state_head.layers[0].requires_grad_(True)

        self.backbone.freeze_static_inactive_params(
            use_d1_seq=bool(
                self.next_event_head is not None and self.next_event_weight > 0.0
            )
        )

    def static_inactive_param_ids(self) -> set[int]:
        """Return parameter IDs statically bypassed by BC preset flags."""
        return self.backbone.static_inactive_param_ids(
            use_d1_seq=bool(
                self.next_event_head is not None and self.next_event_weight > 0.0
            )
        )

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        denom_overrides: dict[str, float | Tensor] | None = None,
        ddp_world_size: int = 1,
        return_metric_stats: bool = False,
    ) -> dict[str, Tensor]:
        out = self.backbone.forward_round_trajectory(
            batch["round_events"],
            batch["round_event_len"],
            batch["decision_event_len"],
            batch["decision_mask"],
            batch["v2_tile_feats"],
            batch["v2_global_feats"],
            batch["v2_player_feats"],
            batch["v2_cand_ids"],
            batch["v2_cand_mask"],
            batch["v2_cand_mode"],
            batch["v2_cand_dyn"],
            flatten_active=False,
        )
        bsz_r, tmax = batch["decision_mask"].shape[:2]
        ntot = bsz_r * tmax
        dmask = batch["decision_mask"].bool().reshape(ntot)
        cands = batch["candidates"].reshape(ntot, MAX_NUM_ACTION_CANDIDATES)
        actions = batch["action"].reshape(ntot).long()
        encode = out["encode"]
        bw = (
            batch["batch_weight"].float().reshape(())
            if "batch_weight" in batch
            else torch.ones((), device=encode.device, dtype=torch.float32)
        )
        world_mul = float(ddp_world_size) if denom_overrides is not None else 1.0

        with torch.autocast(device_type=encode.device.type, enabled=False):
            logits = self.policy_head(cands, encode).float()
            cand_mask = cands < NUM_TYPES_OF_ACTIONS
            has_f = _choice_weights(batch, self.handle_overridden_skips, self._grade_weights).reshape(ntot) * bw

            # Padded decision steps may have all-False cand_mask; avoid all-(-inf) log_softmax NaN on masked slots.
            safe_cand_mask = torch.where(
                dmask.unsqueeze(-1),
                cand_mask,
                F.one_hot(torch.zeros_like(actions), MAX_NUM_ACTION_CANDIDATES).bool(),
            )
            masked_logits = logits.masked_fill(~safe_cand_mask, -torch.inf)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            log_probs_safe = torch.where(safe_cand_mask, log_probs, torch.zeros_like(log_probs))
            nll_per_step = F.nll_loss(log_probs_safe, actions, reduction="none")
            if self.handle_overridden_skips == "partial_label" and "compat_mask" in batch:
                compat = batch["compat_mask"].reshape_as(cand_mask).bool() & safe_cand_mask
                # Guarantee a finite reduction for padding and singleton labels.
                compat = compat.scatter(1, actions[:, None], True)
                partial = -torch.logsumexp(log_probs.masked_fill(~compat, -torch.inf), dim=-1)
                all_legal = (compat == safe_cand_mask).all(dim=-1)
                nll_per_step = torch.where(
                    compat.sum(-1) > 1, torch.where(all_legal, 0.0, partial), nll_per_step
                )
            if self.label_smoothing > 0.0:
                eps = self.label_smoothing
                k_cnt = safe_cand_mask.float().sum(dim=-1).clamp_min(1.0)
                uniform_nll = -(log_probs_safe.sum(dim=-1) / k_cnt)
                step_policy_loss = (1.0 - eps) * nll_per_step + eps * uniform_nll
                if self.handle_overridden_skips == "partial_label" and "compat_mask" in batch:
                    step_policy_loss = torch.where(compat.sum(-1) > 1, nll_per_step, step_policy_loss)
            else:
                step_policy_loss = nll_per_step
            policy_num = (step_policy_loss * has_f).sum()
            local_pol_den = has_f.sum()
            if denom_overrides is not None:
                pol_override = denom_overrides["policy_den"]
                if isinstance(pol_override, Tensor):
                    pol_den = pol_override.to(device=encode.device, dtype=torch.float32).reshape(())
                    policy_loss = torch.where(
                        pol_den > 0.0, policy_num * world_mul / pol_den.clamp_min(1e-8), policy_num * 0.0
                    )
                else:
                    pol_den_f = float(pol_override)
                    policy_loss = (
                        policy_num * (float(world_mul) / max(1e-8, pol_den_f))
                        if pol_den_f > 0.0
                        else policy_num * 0.0
                    )
            else:
                policy_loss = torch.where(
                    local_pol_den > 0.0, policy_num / local_pol_den.clamp_min(1e-8), policy_num * 0.0
                )

            loss_total = policy_loss
            informative = (has_f > 0).float()
            nll_sum = (nll_per_step.detach() * informative).sum()
            n_choices = informative.sum()
            nll_mean = nll_sum / n_choices.clamp_min(1)
            metrics: dict[str, Tensor] = {
                "loss_policy": nll_mean,
                "nll_policy": nll_mean,
                "loss_policy_opt": policy_loss.detach(),
                "num_choice_steps": n_choices,
                "policy_den": local_pol_den.detach(),
            }
            bw64 = bw.detach().double()
            z64 = torch.zeros((), device=encode.device, dtype=torch.float64)
            nev_k_num = nev_a_num = nev_t_num = local_ev_den = z64
            nev_td_num = local_td_den = z64
            fr_num = local_fr_den_stat = z64

            if self.next_event_head is not None and self.next_event_weight > 0.0:
                nev_res = self.next_event_head(
                    out["h_ev"],
                    batch["round_events"],
                    batch["round_event_len"],
                    ev_denom=(denom_overrides["ev_den"] if denom_overrides is not None else None),
                    td_denom=(denom_overrides["td_den"] if denom_overrides is not None else None),
                    scale=bw * world_mul,
                    return_raw_stats=return_metric_stats,
                )
                if return_metric_stats:
                    nev_loss, nev_parts, raw_nev = nev_res  # type: ignore[misc]
                    k_s, a_s, t_s, ev_c, td_s, td_c = raw_nev
                    nev_k_num = k_s * bw64
                    nev_a_num = a_s * bw64
                    nev_t_num = t_s * bw64
                    local_ev_den = ev_c * bw64
                    nev_td_num = td_s * bw64
                    local_td_den = td_c * bw64
                else:
                    nev_loss, nev_parts = nev_res  # type: ignore[misc]
                loss_total = loss_total + self.next_event_weight * nev_loss
                metrics["loss_next_event"] = nev_loss.detach()
                for k, v in nev_parts.items():
                    metrics[f"next_ev_{k}"] = v

            if self.state_head is not None and self.final_rank_weight > 0.0:
                val_out, rank_logits = self.state_head(encode)
                rk_tgt = batch["final_rank"].reshape(ntot).long()
                require_tensor(
                    (~dmask | ((rk_tgt >= 0) & (rk_tgt < 4))).all(),
                    "Invalid final_rank target; expected [0, 3] when final_rank_weight > 0.0.",
                )
                if "final_rank_weight" in batch:
                    rk_w = batch["final_rank_weight"].reshape(ntot).float() * dmask.float()
                else:
                    rk_w = dmask.float() * bw
                rk_ce = F.cross_entropy(
                    rank_logits.float(), rk_tgt.clamp(0, 3), reduction="none"
                )
                rk_num = (rk_ce * rk_w).sum()
                local_fr_den = rk_w.sum()
                fr_num = rk_num.detach().double()
                local_fr_den_stat = local_fr_den.detach().double()
                if denom_overrides is not None:
                    fr_override = denom_overrides["fr_den"]
                    if isinstance(fr_override, Tensor):
                        fr_den = fr_override.to(device=encode.device, dtype=torch.float32).reshape(())
                        rk_loss = torch.where(
                            fr_den > 0.0, rk_num * world_mul / fr_den.clamp_min(1e-8), rk_num * 0.0
                        )
                    else:
                        fr_den_f = float(fr_override)
                        rk_loss = (
                            rk_num * (float(world_mul) / max(1e-8, fr_den_f))
                            if fr_den_f > 0.0
                            else rk_num * 0.0
                        )
                else:
                    rk_loss = torch.where(
                        local_fr_den > 0.0, rk_num / local_fr_den.clamp_min(1e-8), rk_num * 0.0
                    )
                if val_out.requires_grad:
                    rk_loss = rk_loss + val_out.float().sum() * 0.0
                loss_total = loss_total + self.final_rank_weight * rk_loss
                metrics["loss_final_rank"] = rk_loss.detach()
                metrics["final_rank_den"] = local_fr_den.detach()

        metrics["loss"] = loss_total
        metrics["loss_opt"] = loss_total.detach()
        if return_metric_stats:
            metrics["_metric_stats"] = torch.stack(
                [
                    policy_num.detach().double(),
                    local_pol_den.detach().double(),
                    nev_k_num,
                    nev_a_num,
                    nev_t_num,
                    local_ev_den,
                    nev_td_num,
                    local_td_den,
                    fr_num,
                    local_fr_den_stat,
                    nll_sum.double(),
                    n_choices.double(),
                    policy_loss.detach().double() / world_mul,
                    loss_total.detach().double() / world_mul,
                ]
            )
        return metrics

    def recipe(
        self,
        *,
        data_sha256: str = "",
        source_data_sha256: str = "",
        preprocess_recipe_sha256: str = "",
        ordered_sample_sha256: str = "",
        lr: float = 0.0,
        weight_decay: float = 0.0,
        training_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "format_version": 2,
            "architecture": ARCHITECTURE_ID,
            "manifest_sha256": KANACHAN_ACTION_MANIFEST_SHA256,
            "schema": structured_v2_schema(self.backbone.normalize_cand_branches),
            "backbone": {
                "preset": self.backbone.preset,
                "dimension": self.backbone.dimension,
                "num_heads": self.backbone.num_heads,
                "dim_feedforward": self.backbone.dim_feedforward,
                "n_d1_layers": self.backbone.n_d1_layers,
                "n_d2_layers": self.backbone.n_d2_layers,
                "use_rel_bias": self.backbone.use_rel_bias,
                "cand_self_attn": self.backbone.cand_self_attn,
                "normalize_cand_branches": self.backbone.normalize_cand_branches,
                "head_type": self.backbone.head_type,
                "enable_early_shape_hint": self.backbone.enable_early_shape_hint,
                "reward_weights": list(self.backbone.reward_weights),
                "include_room_level": False,
                "rope_base": self.backbone.rope_base,
            },
            "use_next_event_head": self.next_event_head is not None,
            "next_event_weight": self.next_event_weight,
            "use_final_rank_head": self.state_head is not None,
            "final_rank_weight": self.final_rank_weight,
            "label_smoothing": self.label_smoothing,
            "handle_overridden_skips": self.handle_overridden_skips,
            "grade_weights": list(self.grade_weights),
            "policy_normalization": "dataset_mean_choices_per_round",
            "data_sha256": data_sha256,
            "source_data_sha256": source_data_sha256,
            "preprocess_recipe_sha256": preprocess_recipe_sha256,
            "ordered_sample_sha256": str(ordered_sample_sha256),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
        }
        if training_config is not None:
            rec["training_config"] = dict(training_config)
        return rec

    def dump_actor(self, output_path: Path, *, dtype: torch.dtype | None = None) -> None:
        save_dtype = dtype or next(self.backbone.parameters()).dtype
        enc_tdm = TensorDictModule(
            self.backbone,
            in_keys=["sparse", "numeric", "progression", "candidates"],
            out_keys=["encode"],
        )
        head_tdm = TensorDictModule(
            self.policy_head,
            in_keys=["candidates", "encode"],
            out_keys=["decode"],
        )
        lp_mod = DecodeConverter("log_probs")
        lp_tdm = TensorDictModule(
            lp_mod, in_keys=["candidates", "decode"], out_keys=["log_probs"]
        )
        arg_mod = DecodeConverter("argmax", tie_break_by_action_id=True)
        arg_tdm = TensorDictModule(
            arg_mod, in_keys=["candidates", "log_probs"], out_keys=["action"]
        )
        seq = TensorDictSequential(enc_tdm, head_tdm, lp_tdm, arg_tdm)
        state = dump_model(
            seq,
            [
                dump_object(
                    enc_tdm,
                    [
                        dump_object(
                            self.backbone,
                            [],
                            {
                                "preset": self.backbone.preset,
                                "dimension": self.backbone.dimension,
                                "num_heads": self.backbone.num_heads,
                                "dim_feedforward": self.backbone.dim_feedforward,
                                "n_d1_layers": self.backbone.n_d1_layers,
                                "n_d2_layers": self.backbone.n_d2_layers,
                                "use_rel_bias": self.backbone.use_rel_bias,
                                "cand_self_attn": self.backbone.cand_self_attn,
                                "normalize_cand_branches": self.backbone.normalize_cand_branches,
                                "head_type": self.backbone.head_type,
                                "enable_early_shape_hint": self.backbone.enable_early_shape_hint,
                                "reward_weights": tuple(
                                    float(x) for x in self.backbone.reward_weights
                                ),
                                "include_room_level": False,
                                "rope_base": self.backbone.rope_base,
                                "checkpointing": False,
                                "schema": structured_v2_schema(self.backbone.normalize_cand_branches),
                                "device": torch.device("cpu"),
                                "dtype": save_dtype,
                            },
                        )
                    ],
                    {
                        "in_keys": ["sparse", "numeric", "progression", "candidates"],
                        "out_keys": ["encode"],
                    },
                ),
                dump_object(
                    head_tdm,
                    [
                        dump_object(
                            self.policy_head,
                            [],
                            {
                                "input_dimension": self.policy_head.input_dimension,
                                "hidden_dimension": self.policy_head.hidden_dimension,
                                "head_type": self.policy_head.head_type,
                                "device": torch.device("cpu"),
                                "dtype": save_dtype,
                            },
                        )
                    ],
                    {"in_keys": ["candidates", "encode"], "out_keys": ["decode"]},
                ),
                dump_object(
                    lp_tdm,
                    [dump_object(lp_mod, ["log_probs"], {})],
                    {"in_keys": ["candidates", "decode"], "out_keys": ["log_probs"]},
                ),
                dump_object(
                    arg_tdm,
                    [dump_object(arg_mod, ["argmax"], {"tie_break_by_action_id": True})],
                    {"in_keys": ["candidates", "log_probs"], "out_keys": ["action"]},
                ),
            ],
            {},
        )
        cpu_sd: dict[str, Any] = {}
        for k, v in state["state_dict"].items():
            if isinstance(v, Tensor):
                cpu_sd[k] = (
                    v.detach().to(device="cpu", dtype=save_dtype)
                    if v.is_floating_point()
                    else v.detach().to(device="cpu")
                )
            else:
                cpu_sd[k] = v
        state["state_dict"] = cpu_sd
        atomic_save(Path(output_path), state)


def save_trajectory_bc_checkpoint(
    ckpt_dir: Path,
    model: TrajectoryBCModel,
    optimizer: torch.optim.Optimizer,
    *,
    sampler: LengthBucketBatchSampler,
    step: int,
    recipe: dict[str, Any],
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_scaler: GradScaler | None = None,
    aug_generator: torch.Generator | None = None,
    numerical_stats: dict[str, int] | None = None,
    stream_state: Any | None = None,
    export_actor: bool = True,
) -> Path:
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    assert isinstance(raw, TrajectoryBCModel)
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1

    if is_dist and world_size > 1:
        # Collective across every rank right before rank 0 reads optimizer.state_dict().
        consolidate_optimizer_state(optimizer)

    ckpt_device = next(raw.parameters()).device
    local_rng = capture_rng(include_cuda=(ckpt_device.type == "cuda"))
    local_sampler = sampler.state_dict()
    local_aug = aug_generator.get_state().cpu().clone() if aug_generator is not None else None
    if is_dist:
        rng_by_rank: list[Any] = [None] * world_size
        sampler_by_rank: list[Any] = [None] * world_size
        aug_rng_by_rank: list[Any] = [None] * world_size
        stream_by_rank: list[Any] = [None] * world_size
        dist.all_gather_object(rng_by_rank, local_rng)
        dist.all_gather_object(sampler_by_rank, local_sampler)
        dist.all_gather_object(aug_rng_by_rank, local_aug)
        dist.all_gather_object(stream_by_rank, stream_state)
    else:
        rng_by_rank = [local_rng]
        sampler_by_rank = [local_sampler]
        aug_rng_by_rank = [local_aug]
        stream_by_rank = [stream_state]

    ckpt_path = ckpt_dir / f"traj-bc-{step}.pt"
    actor_path = ckpt_dir / f"model.{step}.kanachan"
    err_holder: list[str | None] = [None]
    if rank == 0:
        try:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            stats_clean = {str(k): int(v) for k, v in (numerical_stats or {}).items()}
            payload = {
                "step": int(step),
                "world_size": int(world_size),
                "recipe": recipe,
                "numerical_stats": stats_clean,
                "best_validation_nll": raw.best_validation_nll,
                "model": cpu_state(raw.state_dict()),
                "optimizer": cpu_state(optimizer.state_dict()),
                "scheduler": cpu_state(scheduler.state_dict()) if scheduler is not None else None,
                "grad_scaler": cpu_state(grad_scaler.state_dict())
                if grad_scaler is not None and grad_scaler.is_enabled()
                else None,
                "sampler": sampler_by_rank[0],
                "sampler_by_rank": sampler_by_rank,
                "rng": rng_by_rank[0],
                "rng_by_rank": rng_by_rank,
                "aug_rng": aug_rng_by_rank[0],
                "aug_rng_by_rank": aug_rng_by_rank,
                "stream_state_by_rank": stream_by_rank if any(s is not None for s in stream_by_rank) else None,
            }
            atomic_save(ckpt_path, payload)
            if export_actor:
                raw.dump_actor(actor_path)
        except BaseException as exc:  # noqa: BLE001
            err_holder[0] = f"{type(exc).__name__}: {exc}"

    if is_dist:
        dist.broadcast_object_list(err_holder, src=0)
    if err_holder[0] is not None:
        raise RuntimeError(f"Rank-0 Trajectory BC checkpoint save failed: {err_holder[0]}")
    return ckpt_path


def load_trajectory_bc_checkpoint(
    ckpt_path: Path,
    model: TrajectoryBCModel,
    optimizer: torch.optim.Optimizer,
    *,
    expected_recipe: dict[str, Any],
    sampler: LengthBucketBatchSampler | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_scaler: GradScaler | None = None,
    aug_generator: torch.Generator | None = None,
    map_location: torch.device | str = "cpu",
    stats_out: dict[str, int] | None = None,
    stream_state_out: list[Any] | None = None,
) -> int:
    del map_location  # Load on CPU first to preserve rank/device isolation and avoid VRAM spikes.
    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    assert isinstance(raw, TrajectoryBCModel)

    def _load_and_validate_local() -> tuple[dict[str, Any], dict[str, Any] | None]:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("Trajectory BC checkpoint payload must be a dictionary.")
        saved_recipe = payload.get("recipe")
        if not isinstance(saved_recipe, dict):
            raise ValueError("Trajectory BC checkpoint missing valid recipe dictionary (Fail-Closed).")
        if saved_recipe.get("source_data_sha256") != expected_recipe.get("source_data_sha256"):
            raise ValueError("Trajectory BC resume source_data_sha256 differs (Fail-Closed).")
        if saved_recipe.get("preprocess_recipe_sha256") != expected_recipe.get("preprocess_recipe_sha256"):
            raise ValueError("Trajectory BC resume preprocess_recipe_sha256 differs (Fail-Closed).")
        if saved_recipe.get("ordered_sample_sha256", "") != expected_recipe.get("ordered_sample_sha256", ""):
            raise ValueError("Trajectory BC resume ordered_sample_sha256 differs (Fail-Closed).")
        if saved_recipe != expected_recipe:
            raise ValueError("Trajectory BC resume recipe/manifest/hyperparameters differ (Fail-Closed).")
        if "world_size" in payload and int(payload["world_size"]) != world_size:
            raise ValueError(
                f"Checkpoint world_size={payload['world_size']} does not match current world_size={world_size}."
            )
        saved_sched = payload.get("scheduler")
        if (scheduler is not None) != (saved_sched is not None):
            raise ValueError(
                "Trajectory BC resume scheduler configuration differs from checkpoint (Fail-Closed)."
            )
        saved_scaler = payload.get("grad_scaler")
        live_scaler_active = bool(grad_scaler is not None and grad_scaler.is_enabled())
        ckpt_scaler_active = bool(saved_scaler)
        if live_scaler_active != ckpt_scaler_active:
            raise ValueError(
                "Trajectory BC resume GradScaler enabled state differs from checkpoint (Fail-Closed)."
            )
        if payload.get("rng_by_rank") is not None:
            if len(payload["rng_by_rank"]) != world_size:
                raise ValueError(
                    f"Checkpoint world_size={len(payload['rng_by_rank'])} does not match current world_size={world_size}."
                )
        elif payload.get("rng") is not None and world_size > 1:
            raise ValueError("Multi-rank DDP resume requires per-rank 'rng_by_rank' state.")
        if aug_generator is not None and payload.get("aug_rng_by_rank") is not None:
            if len(payload["aug_rng_by_rank"]) != world_size:
                raise ValueError(
                    f"Checkpoint world_size={len(payload['aug_rng_by_rank'])} does not match current world_size={world_size}."
                )
        if stream_state_out is not None and payload.get("stream_state_by_rank") is not None:
            if len(payload["stream_state_by_rank"]) != world_size:
                raise ValueError(
                    f"Checkpoint world_size={len(payload['stream_state_by_rank'])} does not match current world_size={world_size}."
                )

        samp_state: dict[str, Any] | None = None
        if sampler is not None:
            if payload.get("sampler_by_rank") is not None:
                samp_list = payload["sampler_by_rank"]
                if len(samp_list) != world_size:
                    raise ValueError(
                        f"Checkpoint world_size={len(samp_list)} does not match current world_size={world_size}."
                    )
                samp_state = samp_list[rank]
            else:
                if world_size > 1:
                    raise ValueError("Multi-rank DDP resume requires per-rank 'sampler_by_rank' state.")
                samp_state = payload["sampler"]
            if not isinstance(samp_state, dict) or int(samp_state.get("epoch", -1)) < 0:
                raise ValueError(f"Invalid sampler state in checkpoint for rank {rank}.")
        return payload, samp_state

    payload, samp_state = ddp_sync_local_call(
        _load_and_validate_local,
        is_ddp=(is_dist and world_size > 1),
        phase="bc_load_checkpoint_validate",
    )

    def _validate_sampler_local() -> tuple[int, int, bool] | None:
        if sampler is None:
            return None
        assert samp_state is not None
        epoch, cursor = sampler.validate_resume_state(samp_state)
        return epoch, cursor, bool(getattr(sampler, "_shared_ddp", False))

    distributed = is_dist and world_size > 1
    target = ddp_sync_local_call(
        _validate_sampler_local, is_ddp=distributed, phase="bc_validate_resume_sampler"
    )
    if distributed:
        targets: list[Any] = [None] * world_size
        dist.all_gather_object(targets, target)
        if any(peer != targets[0] for peer in targets):
            raise ValueError(f"DDP BC checkpoint sampler epochs/cursors or schedule modes disagree: {targets}.")
    if target is not None:
        assert sampler is not None
        epoch, cursor, shared = target
        # Shared disk schedules broadcast internally. Every rank must enter,
        # including ranks whose current epoch already matches the checkpoint.
        if shared:
            sampler.reset_epoch(epoch)
        else:
            ddp_sync_local_call(
                lambda: sampler.reset_epoch(epoch), is_ddp=distributed, phase="bc_build_resume_epoch"
            )
        ddp_sync_local_call(
            lambda: sampler.apply_resume_cursor(cursor), is_ddp=distributed, phase="bc_apply_resume_cursor"
        )

    def _apply_rest_local() -> int:
        raw.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        move_optimizer_state(optimizer)
        raw.best_validation_nll = float(payload.get("best_validation_nll", math.inf))
        saved_sched = payload.get("scheduler")
        if scheduler is not None and saved_sched is not None:
            scheduler.load_state_dict(saved_sched)
        saved_scaler = payload.get("grad_scaler")
        if grad_scaler is not None and grad_scaler.is_enabled() and saved_scaler is not None:
            grad_scaler.load_state_dict(saved_scaler)

        if stats_out is not None:
            stats_out.clear()
            for k, v in (payload.get("numerical_stats") or {}).items():
                stats_out[str(k)] = int(v)

        if payload.get("rng_by_rank") is not None:
            restore_rng(payload["rng_by_rank"][rank])
        elif payload.get("rng") is not None:
            restore_rng(payload["rng"])

        if aug_generator is not None:
            if payload.get("aug_rng_by_rank") is not None:
                aug_list = payload["aug_rng_by_rank"]
                if aug_list[rank] is not None:
                    aug_generator.set_state(aug_list[rank].cpu())
            elif payload.get("aug_rng") is not None:
                aug_generator.set_state(payload["aug_rng"].cpu())

        if stream_state_out is not None and payload.get("stream_state_by_rank") is not None:
            stream_state_out[:] = [payload["stream_state_by_rank"][rank]]
        return int(payload["step"])

    return ddp_sync_local_call(
        _apply_rest_local,
        is_ddp=(is_dist and world_size > 1),
        phase="bc_load_checkpoint_apply_state",
    )


def _compute_bc_grad_norm_and_nonfinite(
    grads: list[Tensor],
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Compute scalar FP32 total L2 gradient norm and non-finite flag with zero host sync."""
    if not grads:
        zero = torch.zeros((), device=device, dtype=torch.float32)
        return zero, torch.zeros((), device=device, dtype=torch.bool)
    per_norms = [torch.linalg.vector_norm(g, ord=2, dtype=torch.float32) for g in grads]
    total_norm = torch.linalg.vector_norm(torch.stack(per_norms), ord=2)
    return total_norm, ~torch.isfinite(total_norm)


def _expected_inactive_bc_param_ids(model: TrajectoryBCModel) -> set[int]:
    """Return parameter IDs statically bypassed by BC preset flags."""
    return model.static_inactive_param_ids()


def _bc_reference_denoms(
    rounds: Any, model: TrajectoryBCModel, global_rounds: int,
) -> dict[str, float]:
    """Scale every head by the dataset mean for one nominal global window."""
    mode = model.handle_overridden_skips
    if hasattr(rounds, "choices_by_grade"):
        counts = list(rounds.choices_by_grade)
        if mode != "none":
            excluded = rounds.ambiguous_by_grade if mode == "mask" else rounds.all_legal_by_grade
            counts = [n - a for n, a in zip(counts, excluded, strict=True)]
        events, discards, rank_mass = rounds.event_count, rounds.discard_count, rounds.rank_mass
    else:
        counts = [0] * 16
        events = discards = 0
        rank_mass = 0.0
        for r in rounds:
            k = (r.candidates < NUM_TYPES_OF_ACTIONS).sum(-1)
            choice = k >= 2
            if mode != "none":
                skip = r.candidates.gather(1, r.action_idx.long()[:, None]).squeeze(1) == SKIP
                lower = compatible_calls(r.candidates, _round_override_limits(r)).sum(-1)
                choice &= ~(skip & ((lower > 0) if mode == "mask" else (lower + 1 == k)))
            counts[r.observer_grade] += int(choice.sum())
            events += r.round_event_len - 1
            discards += int((r.round_events[1:r.round_event_len, 0] == 3).sum())
            t = len(r.action_idx)
            rank_mass += t / max(1, r.observer_total_steps or t)
    total = sum(c * w for c, w in zip(counts, model.grade_weights, strict=True))
    scale = min(len(rounds), global_rounds) / max(1, len(rounds))
    return {
        "policy_den": total * scale, "ev_den": events * scale,
        "td_den": discards * scale, "fr_den": FINAL_RANK_T_REF * rank_mass * scale,
    }


def _policy_reference(rounds: Any, model: TrajectoryBCModel, global_rounds: int) -> float:
    return _bc_reference_denoms(rounds, model, global_rounds)["policy_den"]


def _local_bc_microgroup_denoms(
    micro_batches: Sequence[dict[str, Tensor]],
    model: TrajectoryBCModel | None = None,
) -> tuple[float, float, float, float]:
    mode = model.handle_overridden_skips if model is not None else "partial_label"
    grades = torch.tensor(model.grade_weights, device="cpu", dtype=torch.float32) if model is not None else None
    pol_den = 0.0
    fr_den = 0.0
    ev_den = 0.0
    td_den = 0.0
    for bcpu in micro_batches:
        bw = float(bcpu["batch_weight"].item()) if "batch_weight" in bcpu else 1.0
        dmask = bcpu["decision_mask"].bool()
        pol_den += float(_choice_weights(bcpu, mode, grades).sum().item()) * bw
        if "final_rank_weight" in bcpu:
            fr_den += float((bcpu["final_rank_weight"] * dmask.float()).sum().item())
        else:
            fr_den += float(dmask.sum().item()) * bw
        events = bcpu["round_events"]
        lmax = int(events.shape[1])
        if lmax >= 2:
            pos_next = torch.arange(1, lmax, dtype=torch.long).unsqueeze(0)
            valid = pos_next < bcpu["round_event_len"].long().unsqueeze(1)
            ev_den += float(valid.sum().item()) * bw
            td_den += float((valid & (events[:, 1:, 0] == 3)).sum().item()) * bw
    return pol_den, fr_den, ev_den, td_den


def _compute_microgroup_denoms(
    micro_batches: Sequence[dict[str, Tensor]],
    *,
    is_dist: bool,
    world_size: int,
    device: torch.device,
) -> dict[str, float] | None:
    """Compute exact global BC/NextEvent/FinalRank denominators across microbatches & DDP ranks."""
    if len(micro_batches) <= 1 and not (is_dist and world_size > 1):
        return None
    pol_den, fr_den, ev_den, td_den = _local_bc_microgroup_denoms(micro_batches)
    if is_dist and world_size > 1:
        sync_dev = torch.device("cpu") if dist.get_backend() == "gloo" else device
        vec = torch.tensor([pol_den, fr_den, ev_den, td_den], device=sync_dev, dtype=torch.float64)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        pol_den, fr_den, ev_den, td_den = vec.cpu().tolist()
    return {
        "policy_den": pol_den,
        "fr_den": fr_den,
        "ev_den": ev_den,
        "td_den": td_den,
    }


def _sync_bc_microgroup_pull_and_denoms(
    micro_batches: Sequence[dict[str, Tensor]],
    *,
    model: TrajectoryBCModel | None = None,
    local_pull_fatal: bool,
    local_exhausted: bool = False,
    is_dist: bool,
    world_size: int,
    device: torch.device,
) -> tuple[dict[str, float] | None, bool, int, bool, bool]:
    """Synchronize BC batch-pull exceptions, exhaustion, microgroup length parity, and denominators in one DDP collective."""
    pol_den, fr_den, ev_den, td_den = _local_bc_microgroup_denoms(micro_batches, model)
    n_micro = len(micro_batches)
    has_data = 1 if n_micro > 0 else 0
    if not (is_dist and world_size > 1):
        den = (
            {"policy_den": pol_den, "fr_den": fr_den, "ev_den": ev_den, "td_den": td_den}
            if n_micro > 1
            else None
        )
        return den, bool(local_pull_fatal), has_data, bool(local_exhausted), False
    sync_dev = torch.device("cpu") if dist.get_backend() == "gloo" else device
    vec = torch.tensor(
        [
            pol_den,
            fr_den,
            ev_den,
            td_den,
            1.0 if local_pull_fatal else 0.0,
            float(has_data),
            1.0 if local_exhausted else 0.0,
            float(n_micro),
            float(n_micro * n_micro),
        ],
        device=sync_dev,
        dtype=torch.float64,
    )
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    g_pol, g_fr, g_ev, g_td, fatal_cnt, active_cnt, exhausted_cnt, sum_n, sum_n_sq = (
        vec.cpu().tolist()
    )
    sum_n_i = int(round(sum_n))
    sum_n_sq_i = int(round(sum_n_sq))
    micro_len_mismatch = (sum_n_sq_i * int(world_size)) != (sum_n_i * sum_n_i)
    return (
        {"policy_den": g_pol, "fr_den": g_fr, "ev_den": g_ev, "td_den": g_td},
        (int(round(fatal_cnt)) > 0),
        int(round(active_cnt)),
        (int(round(exhausted_cnt)) >= world_size),
        micro_len_mismatch,
    )


def _metrics_from_bc_step_stats(
    stats_vals: Sequence[float],
    *,
    has_next_event: bool,
    next_event_weight: float,
    has_final_rank: bool,
    final_rank_weight: float,
) -> dict[str, float]:
    """Compute exact global optimizer-step BC metrics across microbatches and DDP ranks."""
    (
        pol_num,
        pol_den,
        nev_k_num,
        nev_a_num,
        nev_t_num,
        ev_den,
        nev_td_num,
        td_den,
        fr_num,
        fr_den,
        nll_sum,
        n_choices,
        policy_opt,
        loss_opt,
    ) = (float(x) for x in stats_vals)
    loss_policy = (pol_num / max(1e-8, pol_den)) if pol_den > 0.0 else 0.0
    loss_total = loss_policy
    metrics: dict[str, float] = {
        "loss_policy": nll_sum / max(1.0, n_choices),
        "nll_policy": nll_sum / max(1.0, n_choices),
        "loss_policy_opt": policy_opt,
        "loss_opt": loss_opt,
        "num_choice_steps": n_choices,
        "policy_den": pol_den,
    }
    if has_next_event:
        k_l = (nev_k_num / max(1e-8, ev_den)) if ev_den > 0.0 else 0.0
        a_l = (nev_a_num / max(1e-8, ev_den)) if ev_den > 0.0 else 0.0
        t_l = (nev_t_num / max(1e-8, ev_den)) if ev_den > 0.0 else 0.0
        td_l = (nev_td_num / max(1e-8, td_den)) if td_den > 0.0 else 0.0
        loss_nev = 1.0 * k_l + 0.5 * a_l + 1.0 * t_l + 0.5 * td_l
        loss_total = loss_total + float(next_event_weight) * loss_nev
        metrics["loss_next_event"] = loss_nev
        metrics["next_ev_kind"] = k_l
        metrics["next_ev_actor"] = a_l
        metrics["next_ev_tile34"] = t_l
        metrics["next_ev_tedashi"] = td_l
    if has_final_rank:
        loss_fr = (fr_num / max(1e-8, fr_den)) if fr_den > 0.0 else 0.0
        loss_total = loss_total + float(final_rank_weight) * loss_fr
        metrics["loss_final_rank"] = loss_fr
        metrics["final_rank_den"] = fr_den
    metrics["loss"] = loss_total
    return metrics


def _check_validation_files(training: Sequence[Path], validation: Sequence[Path]) -> None:
    def identities(files: Sequence[Path]) -> set[tuple[int, int] | Path]:
        result: set[tuple[int, int] | Path] = set()
        for path in files:
            resolved = Path(path).resolve()
            result.add(resolved)
            if resolved.exists():
                stat = resolved.stat()
                if stat.st_ino:
                    result.add((stat.st_dev, stat.st_ino))
        return result

    if identities(training) & identities(validation):
        raise ValueError("BC validation_data overlaps training_data (shared source file).")


def _check_validation_overlap(training: Any, validation: Any) -> None:
    _check_validation_files(getattr(training, "source_files", ()), getattr(validation, "source_files", ()))
    src_sha = getattr(training, "source_data_sha256", "")
    if src_sha and src_sha == getattr(validation, "source_data_sha256", ""):
        raise ValueError("BC validation_data overlaps training_data (same source_data_sha256).")
    # The aggregate digest includes max_rounds. Compare individual file
    # contents as well, even when the two splits have different limits.
    train_hashes = {e["sha256"] for e in getattr(training, "source_file_fingerprints", ())}
    if any(e["sha256"] in train_hashes for e in getattr(validation, "source_file_fingerprints", ())):
        raise ValueError("BC validation_data overlaps training_data (identical file contents).")
    if not hasattr(training, "get_rounds") and not hasattr(validation, "get_rounds"):
        train_ids = {id(r) for r in training}
        train_uuids = {r.uuid.strip() for r in training if r.uuid.strip()}
        if any(id(r) in train_ids or r.uuid.strip() in train_uuids for r in validation):
            raise ValueError("BC validation_data overlaps training_data (shared round or game UUID).")


def train_trajectory_bc_steps(
    model: TrajectoryBCModel,
    rounds: Sequence[RoundTrajectory] | Any,
    optimizer: torch.optim.Optimizer,
    *,
    batch_size: int = 8,
    max_steps: int | None = None,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    suit_augmentation: bool = False,
    aug_seed: int = 1337,
    sampler_seed: int = 42,
    grad_clip: float = 1.0,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_scaler: GradScaler | None = None,
    ckpt_dir: Path | None = None,
    checkpoint_every: int = 0,
    validation_rounds: Any | None = None,
    allow_overlapping_validation: bool = False,
    validation_interval: int = 0,
    resume_from: Path | None = None,
    data_sha256: str = "",
    recipe: dict[str, Any] | None = None,
    sampler: Any | None = None,
    log_interval: int = 50,
    check_finite_interval: int = 50,
    max_nonfinite_steps: int | None = None,
    max_consecutive_nonfinite_steps: int | None = None,
    require_optimizer_progress: bool = False,
    loss_transform: Callable[[Tensor, int], Tensor] | None = None,
    post_backward_hook: Callable[[nn.Module, torch.optim.Optimizer, int], None] | None = None,
    grad_accum_steps: int = 1,
    prefetch_batches: int = 0,
    prefetch_workers: int = 1,
    bucket_mult: int = 8,
    drop_last: bool = False,
    summary_writer: Any | None = None,
    log_prefix: str = "bc_v2",
) -> dict[str, Any]:
    """Deterministic distributed round-trajectory BC training loop with pre-update safety."""
    import contextlib
    from kanachan.training.bc.streaming_v2 import (
        BoundedRoundPrefetcher,
        SpoolingRoundBCDataSource,
    )
    from kanachan.training.core.dataset_fingerprint import (
        bc_aug_seed_for_cursor,
        combine_dataset_identity,
        compute_bc_preprocess_fingerprint,
    )
    from kanachan.training.iql.joint_v2 import (
        _collect_reachable_autograd_param_ids,
        _ensure_grad_scaler_unscaled_for_ddp_fatal,
        _grad_scaler_detect_nonfinite,
        _grad_scaler_inject_step_bad,
        _grad_scaler_reset_optimizer_state,
        _optimizer_step_with_grad_scaler,
    )

    from kanachan.training.core.optimizers import attach_cleanup_error_diagnostic
    import sys

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1

    owns_sampler = sampler is None
    raw = model.module if isinstance(model, DistributedDataParallel) else model

    def _validate_local(recipe: dict[str, Any] | None) -> tuple[dict[str, Any], tuple[Any, ...]]:
        if validation_interval < 0:
            raise ValueError("validation_interval must be non-negative.")
        if validation_rounds is not None and not allow_overlapping_validation:
            _check_validation_overlap(rounds, validation_rounds)
        if grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1.")
        if max_nonfinite_steps is not None and int(max_nonfinite_steps) < 0:
            raise ValueError(f"max_nonfinite_steps must be >= 0, got {max_nonfinite_steps}.")
        if max_consecutive_nonfinite_steps is not None and int(max_consecutive_nonfinite_steps) < 0:
            raise ValueError(
                f"max_consecutive_nonfinite_steps must be >= 0, got {max_consecutive_nonfinite_steps}."
            )

        if isinstance(rounds, SpoolingRoundBCDataSource):
            eff_batch_size = int(sampler.batch_size) if sampler is not None else int(batch_size)
            eff_sampler_seed = int(sampler.seed) if sampler is not None else int(sampler_seed)
            eff_bucket_mult = (
                int(getattr(sampler, "bucket_mult", bucket_mult))
                if sampler is not None
                else int(bucket_mult)
            )
            eff_drop_last = (
                bool(getattr(sampler, "drop_last", drop_last))
                if sampler is not None
                else bool(drop_last)
            )
            rounds.bind_preprocess_config(
                suit_augmentation=bool(suit_augmentation),
                aug_seed=int(aug_seed),
                sampler_seed=eff_sampler_seed,
                batch_size=eff_batch_size,
                bucket_mult=eff_bucket_mult,
                drop_last=eff_drop_last,
            )

        base_lr = float(optimizer.param_groups[0].get("initial_lr", optimizer.param_groups[0]["lr"]))
        base_wd = float(optimizer.param_groups[0].get("weight_decay", 0.0))
        assert isinstance(raw, TrajectoryBCModel)

        src_rw = getattr(rounds, "reward_weights", None)
        if src_rw is not None:
            src_rw_t = validate_reward_weights(src_rw)
            if src_rw_t != raw.backbone.reward_weights:
                raise ValueError(
                    f"BC data source reward_weights={src_rw_t} disagrees with "
                    f"TrajectoryBCModel backbone reward_weights={raw.backbone.reward_weights} (Fail-Closed)."
                )
        in_memory = not hasattr(rounds, "get_rounds")
        if in_memory:
            exp_rw = torch.tensor(raw.backbone.reward_weights, dtype=torch.float32)
            for r_obj in rounds:
                if r_obj.v2_global_feats.ndim != 2 or r_obj.v2_global_feats.shape[1] != 48:
                    raise ValueError("In-memory BC global features must have shape [T, 48].")
                gf_rw = r_obj.v2_global_feats[:, 44:48].detach().cpu().float()
                if not torch.equal(gf_rw, exp_rw.unsqueeze(0).expand_as(gf_rw)):
                    raise ValueError(
                        "In-memory BC RoundTrajectory global_feats[44:48] reward_weights disagrees with "
                        f"TrajectoryBCModel backbone reward_weights={raw.backbone.reward_weights} (Fail-Closed)."
                    )

        src_sha = str(getattr(rounds, "source_data_sha256", "") or "")
        prep_sha = str(getattr(rounds, "preprocess_recipe_sha256", "") or "")
        ord_sha = str(getattr(rounds, "ordered_sample_sha256", "") or "")
        if in_memory:
            # Both the list and its tensors may have changed since construction.
            ord_sha = _compute_in_memory_rounds_sha256(rounds)
        if in_memory or not prep_sha:
            prep_sha = compute_bc_preprocess_fingerprint(
                allow_unlabeled=bool(getattr(rounds, "allow_unlabeled", False)),
                allow_incomplete=bool(getattr(rounds, "allow_incomplete", False)),
                enable_early_shape_hint=bool(getattr(rounds, "enable_early_shape_hint", False)),
                max_rounds=getattr(rounds, "max_rounds", None),
                suit_augmentation=bool(suit_augmentation),
                aug_seed=int(aug_seed),
                sampler_seed=int(getattr(sampler, "seed", sampler_seed)),
                batch_size=int(getattr(sampler, "batch_size", batch_size)),
                bucket_mult=int(getattr(sampler, "bucket_mult", bucket_mult)),
                drop_last=bool(getattr(sampler, "drop_last", drop_last)),
                reward_weights=raw.backbone.reward_weights,
            )
        source_identity = src_sha or ord_sha
        resolved_data_sha = (
            data_sha256
            or (combine_dataset_identity(source_identity, prep_sha) if source_identity and prep_sha else "")
            or str(getattr(rounds, "data_sha256", "") or "")
        )
        if recipe is None:
            recipe = raw.recipe(
                data_sha256=resolved_data_sha,
                source_data_sha256=src_sha,
                preprocess_recipe_sha256=prep_sha,
                ordered_sample_sha256=ord_sha,
                lr=base_lr,
                weight_decay=base_wd,
            )
        else:
            if src_sha and recipe.get("source_data_sha256") and src_sha != recipe.get("source_data_sha256"):
                raise ValueError(
                    "BC data source source_data_sha256 disagrees with training recipe (Fail-Closed)."
                )
            if prep_sha and recipe.get("preprocess_recipe_sha256") and prep_sha != recipe.get("preprocess_recipe_sha256"):
                raise ValueError(
                    "BC data source preprocess_recipe_sha256 disagrees with training recipe (Fail-Closed)."
                )
            if ord_sha and recipe.get("ordered_sample_sha256") and ord_sha != recipe.get("ordered_sample_sha256"):
                raise ValueError(
                    "BC data source ordered_sample_sha256 disagrees with training recipe (Fail-Closed)."
                )

            if in_memory:
                recipe = dict(recipe, ordered_sample_sha256=ord_sha, preprocess_recipe_sha256=prep_sha)
                if src_sha:
                    recipe["source_data_sha256"] = src_sha

        if validation_rounds is not None and validation_interval > 0:
            val_sha = getattr(validation_rounds, "ordered_sample_sha256", "")
            if not hasattr(validation_rounds, "get_rounds"):
                val_sha = _compute_in_memory_rounds_sha256(validation_rounds)
            recipe = dict(recipe, training_config={
                **recipe.get("training_config", {}),
                "validation_sha256": val_sha,
                "validation_interval": validation_interval,
            })
        inactive_ids = _expected_inactive_bc_param_ids(raw)
        validate_optimizer_parameter_coverage(
            raw,
            optimizer,
            inactive_param_ids=inactive_ids,
            context="train_trajectory_bc_steps",
        )
        expected_active_named = tuple(
            (n, p)
            for n, p in raw.named_parameters()
            if p.requires_grad and id(p) not in inactive_ids
        )
        if not expected_active_named:
            raise OptimizerCoverageError(
                "[train_trajectory_bc_steps] No trainable parameters remain active in BC model/optimizer."
            )
        local_bc_id = {
            "recipe": recipe,
            "owns_sampler": owns_sampler,
            "validation_interval": validation_interval if validation_rounds is not None else 0,
            "validation_size": len(validation_rounds) if validation_rounds is not None else 0,
            "disk_source": isinstance(rounds, SpoolingRoundBCDataSource),
            "shared_schedule": bool(
                getattr(rounds, "_persistent_cache", False) if owns_sampler
                else getattr(sampler, "_shared_ddp", False)
            ),
            "source_data_sha256": src_sha,
            "preprocess_recipe_sha256": prep_sha,
            "ordered_sample_sha256": ord_sha,
            "reward_weights": list(raw.backbone.reward_weights),
        }
        return local_bc_id, expected_active_named

    local_bc_id, expected_active_named = ddp_sync_local_call(
        lambda: _validate_local(recipe), is_ddp=is_dist, phase="bc_validate_training_identity"
    )
    recipe = local_bc_id["recipe"]
    ddp_model = isinstance(model, DistributedDataParallel)
    orig_ddp_broadcast_buffers = getattr(model, "broadcast_buffers", None)
    try:
        if is_dist and world_size > 1:
            gathered_bc_ids: list[Any] = [None] * world_size
            dist.all_gather_object(gathered_bc_ids, local_bc_id)
            for peer_r in range(1, world_size):
                if gathered_bc_ids[peer_r] != gathered_bc_ids[0]:
                    raise ValueError(
                        f"DDP Trajectory BC identity/recipe mismatch between rank 0 and rank {peer_r} (Fail-Closed)."
                    )

        if sampler is None:
            if isinstance(rounds, SpoolingRoundBCDataSource):
                sampler = rounds.create_sampler(
                    batch_size=batch_size, seed=sampler_seed, bucket_mult=bucket_mult,
                    rank=rank, world_size=world_size, drop_last=drop_last,
                )
            else:
                sampler = ddp_sync_local_call(
                    lambda: LengthBucketBatchSampler(
                        [r.round_event_len for r in rounds], batch_size=batch_size,
                        seed=sampler_seed, bucket_mult=bucket_mult, rank=rank,
                        world_size=world_size, drop_last=drop_last,
                    ),
                    is_ddp=is_dist, phase="bc_create_memory_sampler",
                )

        denom_overrides = ddp_sync_local_call(
            lambda: _bc_reference_denoms(rounds, raw, sampler.batch_size * world_size * grad_accum_steps),
            is_ddp=is_dist, phase="bc_policy_reference",
        )
        if denom_overrides["policy_den"] <= 0.0:
            raise ValueError(
                "BC has zero effective policy supervision. Check grade_weights, min_observer_grade, "
                "overridden skips and the number of non-forced choices."
            )
        has_next_event = raw.next_event_head is not None and raw.next_event_weight > 0.0
        has_final_rank = raw.state_head is not None and raw.final_rank_weight > 0.0

        def _validation_batches() -> Iterator[dict[str, Tensor]]:
            # Disjoint rank shards, with a single collective after local evaluation.
            for start in range(rank * batch_size, len(validation_rounds), world_size * batch_size):
                ids = range(start, min(start + batch_size, len(validation_rounds)))
                group = (
                    validation_rounds.get_rounds(ids) if hasattr(validation_rounds, "get_rounds")
                    else [validation_rounds[i] for i in ids]
                )
                yield collate_round_batch(group)

        def _validate_and_save_best(step: int, *, allow_export: bool = True) -> None:
            result = evaluate_9_action_families(
                raw.backbone, raw.policy_head, _validation_batches(), device=device, distributed=is_dist,
            )
            metrics = result["overall"]
            if rank == 0:
                logging.info("%s validation step=%d %s", log_prefix, step, result)
                if summary_writer is not None:
                    try:
                        for key, value in metrics.items():
                            summary_writer.add_scalar(f"{log_prefix}/validation/{key}", value, step)
                    except Exception as exc:
                        logging.warning("Cannot write validation summary: %s", exc)
            if not metrics["count"]:
                return
            if not math.isfinite(metrics["nll"]):
                raise RuntimeError("Non-finite validation choice NLL.")
            if metrics["nll"] < raw.best_validation_nll:
                if ckpt_dir is not None:
                    if not allow_export:
                        return
                    ddp_sync_local_call(
                        lambda: raw.dump_actor(ckpt_dir / "model.best.kanachan") if rank == 0 else None,
                        is_ddp=is_dist, phase="bc_save_best",
                    )
                raw.best_validation_nll = metrics["nll"]

        aug_gen: torch.Generator | None = None
        if suit_augmentation:
            aug_gen = torch.Generator(device="cpu")
            aug_gen.manual_seed(
                bc_aug_seed_for_cursor(
                    int(aug_seed), int(rank), int(sampler.epoch), int(sampler.cursor)
                )
            )

        is_amp = amp_dtype is not None and device.type == "cuda" and amp_dtype != torch.float32
        scaler = grad_scaler or GradScaler("cuda", enabled=(is_amp and amp_dtype == torch.float16))

        start_step = 0
        stats_restored: dict[str, int] = {}
        if resume_from is not None:
            start_step = load_trajectory_bc_checkpoint(
                resume_from,
                raw,
                optimizer,
                expected_recipe=recipe,
                sampler=sampler,
                scheduler=scheduler,
                grad_scaler=scaler,
                aug_generator=aug_gen,
                map_location=device,
                stats_out=stats_restored,
            )

        can_gpu_fused_guard = (
            device.type == "cuda"
            and bool(optimizer.param_groups)
            and all(bool(g.get("fused", False)) for g in optimizer.param_groups)
            and bool(getattr(optimizer, "_step_supports_amp_scaling", False))
            and isinstance(optimizer, torch.optim.AdamW)
            and scheduler is None
        )
        one_f32 = torch.ones((), device=device, dtype=torch.float32)
        zero_f32 = torch.zeros((), device=device, dtype=torch.float32)
        zero_i64 = torch.zeros((), device=device, dtype=torch.int64)
        zero_b = torch.zeros((), device=device, dtype=torch.bool)
        one_b = torch.ones((), device=device, dtype=torch.bool)
        clip_f32 = torch.full((), float(grad_clip), device=device, dtype=torch.float32)

        start_optimizer_steps = int(stats_restored.get("optimizer_steps", 0))
        init_consec = int(stats_restored.get("consecutive_nonfinite_steps", 0))
        init_peak_consec = int(
            stats_restored.get("peak_consecutive_nonfinite_steps", init_consec)
        )
        optimizer_steps_t = torch.full(
            (), start_optimizer_steps, device=device, dtype=torch.int64
        )
        skipped_steps_t = torch.full(
            (), int(stats_restored.get("skipped_steps", 0)), device=device, dtype=torch.int64
        )
        nonfinite_loss_steps_t = torch.full(
            (), int(stats_restored.get("nonfinite_loss_steps", 0)), device=device, dtype=torch.int64
        )
        nonfinite_grad_steps_t = torch.full(
            (), int(stats_restored.get("nonfinite_grad_steps", 0)), device=device, dtype=torch.int64
        )
        consecutive_bad_t = torch.full((), init_consec, device=device, dtype=torch.int64)
        peak_consecutive_bad_t = torch.full(
            (), max(init_consec, init_peak_consec), device=device, dtype=torch.int64
        )
        fatal_steps_t = torch.zeros((), device=device, dtype=torch.int64)

        model.train()
        step = start_step
        last_metrics: dict[str, float] = {}
        last_stats: dict[str, int] = {
            "optimizer_steps": start_optimizer_steps,
            "skipped_steps": int(stats_restored.get("skipped_steps", 0)),
            "nonfinite_loss_steps": int(stats_restored.get("nonfinite_loss_steps", 0)),
            "nonfinite_grad_steps": int(stats_restored.get("nonfinite_grad_steps", 0)),
            "consecutive_nonfinite_steps": init_consec,
            "peak_consecutive_nonfinite_steps": max(init_consec, init_peak_consec),
        }
        last_step_stats: Tensor | None = None
        last_flushed_step: int = start_step
        last_saved_ckpt_step: int | None = None
        zero_stats_f64 = torch.zeros((14,), device=device, dtype=torch.float64)
        empty_windows = int(stats_restored.get("empty_windows", 0))
        last_fatal_msg = ""
        last_fatal_exc: BaseException | None = None

        def _flush_metrics(stats_t: Tensor) -> tuple[dict[str, float], dict[str, int]]:
            header_t = torch.stack(
                [
                    optimizer_steps_t.double(),
                    skipped_steps_t.double(),
                    nonfinite_loss_steps_t.double(),
                    nonfinite_grad_steps_t.double(),
                    fatal_steps_t.double(),
                    consecutive_bad_t.double(),
                    peak_consecutive_bad_t.double(),
                ]
            )
            stats_dev = stats_t.detach().to(device=device, dtype=torch.float64)
            if is_dist and world_size > 1:
                if dist.get_backend() == "gloo":
                    agg_cpu = stats_dev.to(device="cpu").clone()
                    dist.all_reduce(agg_cpu, op=dist.ReduceOp.SUM)
                    header_vals = header_t.cpu().tolist()
                    agg_vals = agg_cpu.tolist()
                else:
                    agg_dev = stats_dev.clone()
                    dist.all_reduce(agg_dev, op=dist.ReduceOp.SUM)
                    packed = torch.cat([header_t, agg_dev]).cpu().tolist()
                    header_vals = packed[:7]
                    agg_vals = packed[7:]
            else:
                packed = torch.cat([header_t, stats_dev]).cpu().tolist()
                header_vals = packed[:7]
                agg_vals = packed[7:]
            if int(round(header_vals[4])) > 0:
                msg = (
                    last_fatal_msg
                    or "Fatal BC autograd/disconnected-graph error synchronized across DDP ranks."
                )
                if last_fatal_exc is not None:
                    raise RuntimeError(msg) from last_fatal_exc
                raise RuntimeError(msg)
            stats = {
                "optimizer_steps": int(round(header_vals[0])),
                "empty_windows": empty_windows,
                "skipped_steps": int(round(header_vals[1])),
                "nonfinite_loss_steps": int(round(header_vals[2])),
                "nonfinite_grad_steps": int(round(header_vals[3])),
                "consecutive_nonfinite_steps": int(round(header_vals[5])),
                "peak_consecutive_nonfinite_steps": int(round(header_vals[6])),
            }
            if max_nonfinite_steps is not None and stats["skipped_steps"] > int(max_nonfinite_steps):
                raise RuntimeError(
                    f"Exceeded max_nonfinite_steps={max_nonfinite_steps}: skipped={stats['skipped_steps']} "
                    f"(nonfinite_loss={stats['nonfinite_loss_steps']}, "
                    f"nonfinite_grad={stats['nonfinite_grad_steps']})."
                )
            if (
                max_consecutive_nonfinite_steps is not None
                and stats["peak_consecutive_nonfinite_steps"] > int(max_consecutive_nonfinite_steps)
            ):
                raise RuntimeError(
                    f"Exceeded max_consecutive_nonfinite_steps={max_consecutive_nonfinite_steps}: "
                    f"peak_consecutive={stats['peak_consecutive_nonfinite_steps']}, "
                    f"current_consecutive={stats['consecutive_nonfinite_steps']} "
                    f"(skipped={stats['skipped_steps']})."
                )
            metrics_f = _metrics_from_bc_step_stats(
                agg_vals,
                has_next_event=has_next_event,
                next_event_weight=raw.next_event_weight,
                has_final_rank=has_final_rank,
                final_rank_weight=raw.final_rank_weight,
            )
            return metrics_f, stats

        tb_disabled = False

        def _emit_step_telemetry(
            metrics_f: dict[str, float], stats_d: dict[str, int], cur_step: int
        ) -> None:
            nonlocal tb_disabled
            if rank != 0:
                return
            lr = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else 0.0
            if summary_writer is not None and not tb_disabled:
                try:
                    for k, v in metrics_f.items():
                        if math.isfinite(float(v)):
                            summary_writer.add_scalar(
                                f"{log_prefix}/{k}", float(v), int(cur_step)
                            )
                    summary_writer.add_scalar(f"{log_prefix}/lr", lr, int(cur_step))
                    for k, v in stats_d.items():
                        summary_writer.add_scalar(
                            f"{log_prefix}/{k}", float(v), int(cur_step)
                        )
                except Exception as exc:  # noqa: BLE001
                    tb_disabled = True
                    logging.warning(
                        "%s: Disabling Rank-0 TensorBoard logging after write error at step=%d: %s",
                        log_prefix,
                        int(cur_step),
                        exc,
                    )
            logging.info(
                "%s step=%d loss_opt=%.6f loss_policy_opt=%.6f nll_policy=%.6f policy_den=%.6g "
                "opt_steps=%d empty_windows=%d skipped=%d lr=%.3e",
                log_prefix,
                int(cur_step),
                metrics_f["loss_opt"],
                metrics_f["loss_policy_opt"],
                metrics_f["nll_policy"],
                metrics_f["policy_den"],
                int(stats_d.get("optimizer_steps", 0)),
                stats_d["empty_windows"],
                int(stats_d.get("skipped_steps", 0)),
                lr,
            )

        def _finish_window(step_stats: Tensor, all_exhausted: bool) -> None:
            """Keep telemetry, validation and snapshots on the data cursor, including empty windows."""
            nonlocal step, last_step_stats, last_metrics, last_stats, last_flushed_step, last_saved_ckpt_step
            step += 1
            last_step_stats = step_stats
            at_end = (max_steps is not None and step >= max_steps) or (
                max_steps is None
                and (
                    all_exhausted
                    if (is_dist and world_size > 1)
                    else sampler.cursor >= len(sampler)
                )
            )
            need_ckpt = (
                ckpt_dir is not None and checkpoint_every > 0 and step % checkpoint_every == 0
            )
            need_validation = (
                validation_rounds is not None and validation_interval > 0
                and step % validation_interval == 0
            )
            need_sync = (
                device.type == "cpu"
                or need_validation
                or at_end
                or need_ckpt
                or (check_finite_interval > 0 and step % check_finite_interval == 0)
                or (log_interval > 0 and step % log_interval == 0)
            )
            if need_sync:
                last_metrics, last_stats = _flush_metrics(step_stats)
                last_flushed_step = step
                _emit_step_telemetry(last_metrics, last_stats, step)
            # The scheduled flush already copied the nonfinite streak to the host.
            if need_validation and last_stats["consecutive_nonfinite_steps"] == 0:
                _validate_and_save_best(
                    step,
                    allow_export=(
                        not require_optimizer_progress
                        or last_stats["optimizer_steps"] > 0
                    ),
                )
            if need_ckpt:
                assert ckpt_dir is not None
                if aug_gen is not None:
                    sync_seed = bc_aug_seed_for_cursor(
                        int(aug_seed),
                        int(rank),
                        int(sampler.epoch),
                        int(sampler.cursor),
                    )
                    aug_gen.manual_seed(sync_seed)
                save_trajectory_bc_checkpoint(
                    ckpt_dir,
                    raw,
                    optimizer,
                    sampler=sampler,
                    step=step,
                    recipe=recipe,
                    scheduler=scheduler,
                    grad_scaler=scaler,
                    aug_generator=aug_gen,
                    numerical_stats=last_stats,
                    export_actor=(
                        not require_optimizer_progress
                        or last_stats["optimizer_steps"] > 0
                    ),
                )
                last_saved_ckpt_step = step

        use_batched_fetch = hasattr(rounds, "get_rounds")
        has_bn_buffers = any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in raw.modules())
        if ddp_model and orig_ddp_broadcast_buffers and not has_bn_buffers:
            model.broadcast_buffers = False

        while max_steps is None or step < max_steps:
            if sampler.cursor >= len(sampler):
                if max_steps is None:
                    break
                sampler.reset_epoch(sampler.epoch + 1)
                if len(sampler) == 0:
                    break
                continue

            prefetcher: BoundedRoundPrefetcher | None = None
            epoch_body_exc: BaseException | None = None
            epoch_remote_fatal_msg: str | None = None
            epoch_close_exc: BaseException | None = None

            try:
                pending_iter = sampler.iter_pending_indexed_batches()
                if prefetch_batches > 0:
                    prefetcher = BoundedRoundPrefetcher(
                        rounds,
                        pending_iter,
                        max_prefetch=int(prefetch_batches),
                        suit_perm_seed=(int(aug_seed) if suit_augmentation else None),
                        epoch=sampler.epoch,
                        rank=rank,
                        num_workers=max(1, int(prefetch_workers)),
                        sampler=sampler,
                    )
                    batch_iter: Iterator[tuple[int, dict[str, Tensor]]] = iter(prefetcher)
                else:

                    def _direct_iter() -> Iterator[tuple[int, dict[str, Tensor]]]:
                        for cursor_pos, idxs, bw in pending_iter:
                            batch_rounds = (
                                rounds.get_rounds(idxs)
                                if use_batched_fetch
                                else [rounds[i] for i in idxs]
                            )
                            if aug_gen is not None:
                                seed_i = bc_aug_seed_for_cursor(
                                    int(aug_seed),
                                    int(rank),
                                    int(sampler.epoch),
                                    int(cursor_pos),
                                )
                                aug_gen.manual_seed(seed_i)
                            yield cursor_pos, collate_round_batch(
                                batch_rounds,
                                suit_perm_generator=aug_gen,
                                batch_weight=bw,
                            )

                    batch_iter = _direct_iter()

                while max_steps is None or step < max_steps:
                    micro_group: list[dict[str, Tensor]] = []
                    step_pull_exc: BaseException | None = None
                    for _ in range(int(grad_accum_steps)):
                        try:
                            nxt = next(batch_iter, None)
                        except BaseException as exc:  # noqa: BLE001
                            step_pull_exc = exc
                            break
                        if nxt is None:
                            break
                        sampler.cursor = nxt[0] + 1
                        micro_group.append(nxt[1])
                    if not (is_dist and world_size > 1):
                        if step_pull_exc is not None:
                            raise step_pull_exc
                        if not micro_group:
                            break
                        all_exhausted = bool(max_steps is None and sampler.cursor >= len(sampler))
                        pol, fr, ev, td = _local_bc_microgroup_denoms(micro_group, raw)
                    else:
                        local_exhausted = bool(max_steps is None and sampler.cursor >= len(sampler))
                        (
                            window_counts,
                            any_pull_fatal,
                            active_ranks,
                            all_exhausted,
                            micro_len_mismatch,
                        ) = _sync_bc_microgroup_pull_and_denoms(
                            micro_group,
                            model=raw,
                            local_pull_fatal=(step_pull_exc is not None),
                            local_exhausted=local_exhausted,
                            is_dist=True,
                            world_size=world_size,
                            device=device,
                        )
                        if any_pull_fatal:
                            if step_pull_exc is not None:
                                epoch_body_exc = step_pull_exc
                            else:
                                epoch_remote_fatal_msg = "Peer rank failed while reading BC batch."
                            break
                        if active_ranks == 0:
                            break
                        if active_ranks != world_size or micro_len_mismatch:
                            epoch_body_exc = RuntimeError(
                                f"BC DDP rank batch exhaustion mismatch: active_ranks={active_ranks} != world_size={world_size}, "
                                f"micro_len_mismatch={micro_len_mismatch}."
                            )
                            break

                        assert window_counts is not None
                        pol, fr = window_counts["policy_den"], window_counts["fr_den"]
                        ev, td = window_counts["ev_den"], window_counts["td_den"]

                    # These are CPU counts from the pull collective. Keep the
                    # sampler/checkpoint clock independent of successful updates.
                    empty_window = not (
                        pol > 0 or (has_final_rank and fr > 0) or (has_next_event and (ev > 0 or td > 0))
                    )
                    optimizer.zero_grad(set_to_none=True)
                    if empty_window:
                        empty_windows += 1
                        _finish_window(zero_stats_f64, all_exhausted)
                        continue

                    local_fatal = False
                    skipped_forward = bool(last_fatal_msg)
                    last_forward_armed_reducer = False
                    backward_started_on_last_micro = False
                    local_fatal_msg = last_fatal_msg
                    local_fatal_exc: BaseException | None = None
                    loss_bad = zero_b
                    step_stats = zero_stats_f64

                    if skipped_forward:
                        local_fatal = True
                    else:
                        for m_idx, batch_cpu in enumerate(micro_group):
                            try:
                                batch_dev = {
                                    k: v.to(device=device, non_blocking=True)
                                    for k, v in batch_cpu.items()
                                }
                                is_last_micro = m_idx == len(micro_group) - 1
                                sync_ctx = (
                                    model.no_sync()
                                    if (ddp_model and not is_last_micro)
                                    else contextlib.nullcontext()
                                )
                                with sync_ctx:
                                    with torch.autocast(
                                        device_type=device.type,
                                        dtype=amp_dtype or torch.float32,
                                        enabled=bool(is_amp),
                                        cache_enabled=False,
                                    ):
                                        out = model(
                                            batch_dev,
                                            denom_overrides=denom_overrides,
                                            ddp_world_size=world_size,
                                            return_metric_stats=True,
                                        )
                                    if ddp_model and is_last_micro:
                                        last_forward_armed_reducer = True
                                    mb_stats = out["_metric_stats"]
                                    if m_idx == 0:
                                        step_stats = mb_stats.clone()
                                    else:
                                        step_stats.add_(mb_stats)
                                    loss = out["loss"]
                                    if loss_transform is not None:
                                        loss = loss_transform(loss, step)

                                    if (
                                        not isinstance(loss, Tensor)
                                        or loss.numel() != 1
                                        or not loss.requires_grad
                                        or loss.grad_fn is None
                                    ):
                                        local_fatal = True
                                        local_fatal_msg = (
                                            "BC training loss has no autograd graph (requires_grad=False or grad_fn is None); "
                                            "aborting before backward/optimizer update."
                                        )
                                        break

                                    reachable_ids, has_reentrant_ckpt = _collect_reachable_autograd_param_ids(loss)
                                    opt_reach = any(id(p) in reachable_ids for _, p in expected_active_named)
                                    if not opt_reach:
                                        local_fatal = True
                                        local_fatal_msg = (
                                            "Disconnected BC computation graph detected before backward: trainable parameters "
                                            "not connected to loss (<no optimizer parameters connected to loss>)."
                                        )
                                        break
                                    if not has_reentrant_ckpt:
                                        pre_disc = [
                                            n for n, p in expected_active_named if id(p) not in reachable_ids
                                        ]
                                        if pre_disc:
                                            local_fatal = True
                                            local_fatal_msg = (
                                                "Disconnected BC computation graph detected before backward: trainable parameters "
                                                f"not connected to loss ({pre_disc[:8]}{'...' if len(pre_disc) > 8 else ''})."
                                            )
                                            break

                                    loss_bad = loss_bad | (~torch.isfinite(loss.detach())).reshape(())
                                    if ddp_model and is_last_micro:
                                        backward_started_on_last_micro = True
                                    scaler.scale(loss).backward()
                            except BaseException as exc:  # noqa: BLE001
                                if not (is_dist and world_size > 1) or backward_started_on_last_micro:
                                    raise
                                local_fatal = True
                                local_fatal_exc = exc
                                local_fatal_msg = f"{type(exc).__name__}: {exc}"
                                break

                    if local_fatal:
                        last_fatal_msg = local_fatal_msg
                        if last_fatal_exc is None and local_fatal_exc is not None:
                            last_fatal_exc = local_fatal_exc
                        optimizer.zero_grad(set_to_none=True)
                        if not (is_dist and world_size > 1):
                            _grad_scaler_reset_optimizer_state(scaler, optimizer)
                            if local_fatal_exc is not None:
                                raise RuntimeError(local_fatal_msg) from local_fatal_exc
                            raise RuntimeError(local_fatal_msg)
                        dummy_ddp_zero_loss(
                            model, device, prepare_reducer=(ddp_model and not last_forward_armed_reducer)
                        ).backward()
                        _ensure_grad_scaler_unscaled_for_ddp_fatal(scaler, optimizer, device)
                        loss_bad = zero_b
                        grad_bad = zero_b
                        grad_norm = zero_f32
                        params_with_grad: list[Tensor] = []
                    else:
                        post_disc = [n for n, p in expected_active_named if p.grad is None]
                        if post_disc:
                            local_fatal = True
                            local_fatal_msg = (
                                "Disconnected BC computation graph after backward: trainable parameters received "
                                f"no gradients ({post_disc[:8]}{'...' if len(post_disc) > 8 else ''})."
                            )
                            last_fatal_msg = local_fatal_msg
                            optimizer.zero_grad(set_to_none=True)
                            if not (is_dist and world_size > 1):
                                _grad_scaler_reset_optimizer_state(scaler, optimizer)
                                raise RuntimeError(local_fatal_msg)
                            _ensure_grad_scaler_unscaled_for_ddp_fatal(scaler, optimizer, device)
                            loss_bad = zero_b
                            grad_bad = zero_b
                            grad_norm = zero_f32
                            params_with_grad = []
                        else:
                            if post_backward_hook is not None:
                                try:
                                    post_backward_hook(model, optimizer, step)
                                except BaseException as exc:  # noqa: BLE001
                                    if not (is_dist and world_size > 1):
                                        raise
                                    local_fatal = True
                                    local_fatal_exc = exc
                                    local_fatal_msg = f"{type(exc).__name__}: {exc}"
                                    last_fatal_msg = local_fatal_msg
                                    if last_fatal_exc is None:
                                        last_fatal_exc = exc
                                    optimizer.zero_grad(set_to_none=True)
                                    _ensure_grad_scaler_unscaled_for_ddp_fatal(scaler, optimizer, device)
                                    loss_bad = zero_b
                                    grad_bad = zero_b
                                    grad_norm = zero_f32
                                    params_with_grad = []
                            if not local_fatal:
                                if scaler.is_enabled():
                                    scaler.unscale_(optimizer)

                                params_with_grad = []
                                grads: list[Tensor] = []
                                for group in optimizer.param_groups:
                                    for p in group["params"]:
                                        if p.grad is not None:
                                            params_with_grad.append(p)
                                            grads.append(p.grad)

                                grad_norm, grad_bad = _compute_bc_grad_norm_and_nonfinite(
                                    grads, device=device
                                )
                                if scaler.is_enabled():
                                    scaler_bad = _grad_scaler_detect_nonfinite(
                                        scaler, optimizer, device=device, zero_f32=zero_f32
                                    )
                                    grad_bad = grad_bad | scaler_bad

                    fatal_any, loss_bad, grad_bad = sync_ddp_step_status(
                        one_b if local_fatal else zero_b,
                        loss_bad,
                        grad_bad,
                        is_dist=is_dist,
                        world_size=world_size,
                        device=device,
                    )
                    step_bad = loss_bad | grad_bad | fatal_any

                    if not can_gpu_fused_guard:
                        fatal_host, bad_host = torch.stack([fatal_any, step_bad]).cpu().tolist()
                        if fatal_host:
                            optimizer.zero_grad(set_to_none=True)
                            _grad_scaler_reset_optimizer_state(scaler, optimizer)
                            suffix = (
                                " [propagated across DDP]"
                                if (is_dist and world_size > 1 and not local_fatal)
                                else ""
                            )
                            err_msg = (last_fatal_msg or "Fatal BC autograd/disconnected-graph error") + suffix
                            if last_fatal_exc is not None:
                                raise RuntimeError(err_msg) from last_fatal_exc
                            raise RuntimeError(err_msg)
                        if params_with_grad and grad_clip > 0.0:
                            safe_norm = torch.where(step_bad, clip_f32, grad_norm)
                            torch.nn.utils.clip_grads_with_norm_(
                                params_with_grad, float(grad_clip), safe_norm
                            )
                        if scaler.is_enabled():
                            _grad_scaler_inject_step_bad(scaler, optimizer, step_bad=step_bad, device=device)
                        if not bad_host:
                            if scaler.is_enabled():
                                _optimizer_step_with_grad_scaler(scaler, optimizer, one_f32=one_f32)
                                scaler.update()
                            else:
                                optimizer.step()
                            if scheduler is not None:
                                scheduler.step()
                        elif scaler.is_enabled():
                            scaler.update()
                        count_bad = step_bad
                    else:
                        fatal_steps_t.add_(fatal_any.to(dtype=torch.int64))
                        sticky_bad = step_bad | (fatal_steps_t > 0)
                        if params_with_grad and grad_clip > 0.0:
                            safe_norm = torch.where(sticky_bad, clip_f32, grad_norm)
                            torch.nn.utils.clip_grads_with_norm_(
                                params_with_grad, float(grad_clip), safe_norm
                            )
                        if scaler.is_enabled():
                            _grad_scaler_inject_step_bad(
                                scaler, optimizer, step_bad=sticky_bad, device=device
                            )
                            _optimizer_step_with_grad_scaler(scaler, optimizer, one_f32=one_f32)
                            scaler.update()
                        else:
                            found_inf_f32 = sticky_bad.to(dtype=torch.float32)
                            optimizer.grad_scale = one_f32  # type: ignore[attr-defined]
                            optimizer.found_inf = found_inf_f32  # type: ignore[attr-defined]
                            try:
                                optimizer.step()
                            finally:
                                if hasattr(optimizer, "grad_scale"):
                                    del optimizer.grad_scale  # type: ignore[attr-defined]
                                if hasattr(optimizer, "found_inf"):
                                    del optimizer.found_inf  # type: ignore[attr-defined]
                        count_bad = sticky_bad

                    optimizer.zero_grad(set_to_none=True)

                    step_bad_i = count_bad.to(dtype=torch.int64)
                    skipped_steps_t.add_(step_bad_i)
                    optimizer_steps_t.add_(1 - step_bad_i)
                    nonfinite_loss_steps_t.add_(loss_bad.to(dtype=torch.int64))
                    nonfinite_grad_steps_t.add_(grad_bad.to(dtype=torch.int64))
                    consecutive_bad_t.copy_(
                        torch.where(count_bad, consecutive_bad_t + 1, zero_i64)
                    )
                    peak_consecutive_bad_t.copy_(
                        torch.maximum(peak_consecutive_bad_t, consecutive_bad_t)
                    )

                    _finish_window(step_stats, all_exhausted)
            except BaseException as exc:  # noqa: BLE001
                epoch_body_exc = exc
            finally:
                if prefetcher is not None:
                    try:
                        prefetcher.close(raise_worker_error=True)
                    except BaseException as exc:  # noqa: BLE001
                        epoch_close_exc = exc

            finalize_ddp_phase_errors(
                local_primary_exc=epoch_body_exc,
                local_close_exc=epoch_close_exc,
                remote_fatal_msg=epoch_remote_fatal_msg,
                is_dist=is_dist,
                rank=rank,
                world_size=world_size,
                device=device,
                phase="bc_epoch",
            )

            if max_steps is None:
                break
            if step < max_steps:
                sampler.reset_epoch(sampler.epoch + 1)
                if len(sampler) == 0:
                    break

        if last_step_stats is not None and last_flushed_step != step:
            last_metrics, last_stats = _flush_metrics(last_step_stats)
            last_flushed_step = step
            _emit_step_telemetry(last_metrics, last_stats, step)

        had_training_work = (max_steps is None) or (start_step < int(max_steps))
        if require_optimizer_progress and had_training_work:
            delta_opt_steps = int(last_stats["optimizer_steps"]) - start_optimizer_steps
            if delta_opt_steps <= 0:
                raise RuntimeError(
                    "Trajectory BC completed with zero effective optimizer updates "
                    f"(delta_optimizer_steps=0, step={start_step}->{step}, "
                    f"skipped_steps={last_stats['skipped_steps']}, "
                    f"nonfinite_loss={last_stats['nonfinite_loss_steps']}, "
                    f"nonfinite_grad={last_stats['nonfinite_grad_steps']}). "
                    "Check dataset size, drop_last, and numerical stability."
                )

        return {
            "step": step,
            "last_flushed_step": last_flushed_step,
            "last_saved_ckpt_step": last_saved_ckpt_step,
            "best_validation_nll": raw.best_validation_nll,
            "optimizer_steps": last_stats["optimizer_steps"],
            "empty_windows": empty_windows,
            "skipped_steps": last_stats["skipped_steps"],
            "nonfinite_loss_steps": last_stats["nonfinite_loss_steps"],
            "nonfinite_grad_steps": last_stats["nonfinite_grad_steps"],
            "consecutive_nonfinite_steps": last_stats["consecutive_nonfinite_steps"],
            "peak_consecutive_nonfinite_steps": last_stats["peak_consecutive_nonfinite_steps"],
            "sampler_state": sampler.state_dict(),
            "metrics": last_metrics,
        }
    finally:
        outer_exc = sys.exc_info()[1]
        if ddp_model and orig_ddp_broadcast_buffers is not None:
            model.broadcast_buffers = orig_ddp_broadcast_buffers
        if owns_sampler and hasattr(sampler, "close"):
            try:
                sampler.close()
            except Exception as close_exc:  # noqa: BLE001
                if outer_exc is not None:
                    attach_cleanup_error_diagnostic(
                        outer_exc, close_exc, context="bc_sampler_close"
                    )
                else:
                    raise


__all__ = [
    "ACTION_FAMILY_NAMES",
    "LengthBucketBatchSampler",
    "RoundTrajectory",
    "TrajectoryBCModel",
    "bc_aug_seed_for_cursor",
    "build_round_trajectories_from_raw",
    "classify_action_id",
    "collate_round_batch",
    "evaluate_9_action_families",
    "load_trajectory_bc_checkpoint",
    "parse_bc_line",
    "parse_bc_rounds",
    "save_trajectory_bc_checkpoint",
    "train_trajectory_bc_steps",
]
