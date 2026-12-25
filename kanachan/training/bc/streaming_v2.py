"""Bounded-memory external hash-bucket disk spooling, radix/fixed-fan-in sampler & prefetch (§2)."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
import contextlib
from functools import lru_cache, partial
import gzip
import hashlib
import heapq
import json
import math
import multiprocessing
import operator
import os
import queue
import shutil
import struct
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from kanachan.constants import (
    MAX_LENGTH_OF_PROGRESSION_FEATURES,
    MAX_NUM_ACTION_CANDIDATES,
    MAX_NUM_ACTIVE_SPARSE_FEATURES,
    NUM_NUMERIC_FEATURES,
    NUM_TYPES_OF_PROGRESSION_FEATURES,
    NUM_TYPES_OF_SPARSE_FEATURES,
)
from kanachan.structured_v2 import (
    DEFAULT_REWARD_WEIGHTS,
    PAD_ACTION_ID,
    derive_structured_v2_batch,
    validate_reward_weights,
)
from kanachan.training.core.dataset_fingerprint import (
    SOURCE_V3_BC_FORMAT_VERSION,
    bc_aug_seed_for_cursor,
    combine_dataset_identity,
    compute_bc_preprocess_fingerprint,
    compute_bc_spool_recipe_fingerprint,
    compute_source_data_fingerprint,
    ddp_sync_local_call,
    resolve_dataset_source_files,
    resolve_dataset_source_with_manifest,
    sha256_file_bytes,
)

_INDEX_STRUCT = struct.Struct("<QIIIIbB6x")  # 32 bytes/round
assert _INDEX_STRUCT.size == 32
# A round has at most 108 public responses/discards. Keep the 32-byte stride.
_SUPERVISION_INDEX = struct.Struct("<HBBBB")
_INDEX_DTYPE = np.dtype(
    [
        ("offset", "<u8"),
        ("rec_len", "<u4"),
        ("ev_len", "<u4"),
        ("obs_total", "<u4"),
        ("num_steps", "<u4"),
        ("final_rank", "i1"),
        ("obs_seat", "u1"),
        ("choices", "<u2"),
        ("ambiguous", "u1"),
        ("all_legal", "u1"),
        ("grade", "u1"),
        ("discards", "u1"),
    ]
)
assert _INDEX_DTYPE.itemsize == _INDEX_STRUCT.size


class _SupervisionCounts:
    """Accumulate exactly the indexed prefix, including when max_rounds cuts a game."""

    def __init__(self) -> None:
        self.policy = np.zeros((3, 16), dtype=np.int64)
        self.events = self.discards = 0
        self.rank_mass = 0.0

    def add(self, records: np.ndarray) -> None:
        for row, name in enumerate(("choices", "ambiguous", "all_legal")):
            self.policy[row] += np.bincount(
                records["grade"], weights=records[name], minlength=16
            ).astype(np.int64)
        self.events += int(records["ev_len"].sum()) - len(records)
        self.discards += int(records["discards"].sum())
        self.rank_mass += float((records["num_steps"] / records["obs_total"]).sum())

    def metadata(self) -> dict[str, Any]:
        choices, ambiguous, all_legal = self.policy.tolist()
        return {
            "choices_by_grade": choices,
            "ambiguous_by_grade": ambiguous,
            "all_legal_by_grade": all_legal,
            "event_count": self.events,
            "discard_count": self.discards,
            "rank_mass": self.rank_mass,
        }


_REC_HDR_STRUCT = struct.Struct("<HHHHbB")  # 10 bytes header per round in rounds.bin
assert _REC_HDR_STRUCT.size == 10

_UNSORTED_INDEX_DTYPE = np.dtype(
    [
        ("first_line", "<u8"),
        ("idx_bytes", "V32"),
        ("rec_sha256", "V32"),
    ]
)
assert _UNSORTED_INDEX_DTYPE.itemsize == 72

_PART_REC_DTYPE = np.dtype(
    [
        ("key", "<u8"),
        ("round_id", "<u4"),
        ("ev_len", "<u2"),
        ("pad", "<u2"),
    ]
)
assert _PART_REC_DTYPE.itemsize == 16

_UNSORTED_BATCH_DTYPE = np.dtype(
    [
        ("bkey", "<u8"),
        ("id_offset", "<u8"),
        ("count", "<u4"),
        ("pad", "<u4"),
    ]
)
assert _UNSORTED_BATCH_DTYPE.itemsize == 24

_SCHED_STRUCT = struct.Struct("<QI")  # 12 bytes/batch: (id_offset, count)
assert _SCHED_STRUCT.size == 12
_SCHED_DTYPE = np.dtype([("id_offset", "<u8"), ("count", "<u4")])
assert _SCHED_DTYPE.itemsize == _SCHED_STRUCT.size
_RUN_META_STRUCT = struct.Struct("<QQ")  # 16 bytes/run: (offset_u64, byte_len_u64)
assert _RUN_META_STRUCT.size == 16
_ID_SIZE = 4  # <u4 round index in ids.bin
UINT32_MAX: int = 0xFFFF_FFFF  # 4,294,967,295
MAX_BC_ROUND_ID: int = UINT32_MAX
MAX_BC_ROUNDS: int = UINT32_MAX
_SENTINEL = object()
_SPOOL_MP_MIN_BYTES = 512 * 1024


def _validate_bc_round_capacity(count: Any, *, context: str = "num_rounds") -> int:
    """Enforce strict integer uint32 Round ID limit (0 .. MAX_BC_ROUNDS inclusive) fail-closed."""
    if isinstance(count, (bool, np.bool_)):
        raise ValueError(f"{context} must be an integer, got bool ({count!r}).")
    if isinstance(count, np.ndarray):
        raise ValueError(f"{context} must be an integer scalar, got ndarray ({count!r}).")
    try:
        val = int(operator.index(count))
    except TypeError as exc:
        raise ValueError(
            f"{context} must be an integer, got {type(count).__name__} ({count!r})."
        ) from exc
    if val < 0 or val > MAX_BC_ROUNDS:
        raise ValueError(
            f"{context}={val} exceeds supported uint32 BC dataset capacity [0, {MAX_BC_ROUNDS}]."
        )
    return val


def _checked_u32_round_ids(rids: np.ndarray) -> np.ndarray:
    """Validate integer round IDs fit in uint32 without silent overflow before casting."""
    if rids.dtype.kind not in ("i", "u"):
        raise ValueError(f"Expected integer round_id array, got dtype={rids.dtype}.")
    if rids.size > 0:
        if rids.dtype.kind == "i" and bool((rids < 0).any()):
            raise ValueError("Round ID cannot be negative.")
        if bool((rids > np.uint64(MAX_BC_ROUND_ID)).any()):
            raise ValueError(
                f"Round ID exceeds MAX_BC_ROUND_ID={MAX_BC_ROUND_ID} (uint32 limit)."
            )
    return rids.astype("<u4", copy=False)

_SM_C0 = np.uint64(0x9E3779B97F4A7C15)
_SM_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SM_C2 = np.uint64(0x94D049BB133111EB)
_MASK64 = 0xFFFF_FFFF_FFFF_FFFF


def _splitmix64_scalar(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def _splitmix64_u64_vec(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64, copy=True) + _SM_C0
        z = (z ^ (z >> np.uint64(30))) * _SM_C1
        z = (z ^ (z >> np.uint64(27))) * _SM_C2
        return z ^ (z >> np.uint64(31))


def _open_bc_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def _resolve_bc_source_files(source: Path | Sequence[Path]) -> list[Path]:
    files, _ = resolve_dataset_source_files(source, kind="bc", split="train")
    return files


def _uuid_bucket(uuid: str, num_buckets: int, *, depth: int = 0) -> int:
    key = uuid.encode("utf-8") if depth == 0 else f"{depth}:{uuid}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, "little") % num_buckets


def _flush_bucket_buffers(
    bucket_paths: list[Path], buffers: list[list[str]], buf_bytes: list[int]
) -> None:
    for idx, lines in enumerate(buffers):
        if not lines:
            continue
        with bucket_paths[idx].open("a", encoding="utf-8") as fp:
            fp.writelines(lines)
        lines.clear()
        buf_bytes[idx] = 0


def _spool_lines_to_buckets(
    lines_with_ids: Iterable[tuple[int, str]],
    bucket_dir: Path,
    *,
    num_buckets: int,
    prefix: str,
    depth: int = 0,
    flush_bytes: int = 128 * 1024,
) -> list[Path]:
    bucket_paths = [bucket_dir / f"{prefix}_d{depth}_b{i:04d}.tmp" for i in range(num_buckets)]
    buffers: list[list[str]] = [[] for _ in range(num_buckets)]
    buf_bytes: list[int] = [0] * num_buckets
    # Shuffled rows of a shard repeatedly visit the same small set of UUIDs.
    bucket_for = lru_cache(maxsize=4096)(partial(_uuid_bucket, num_buckets=num_buckets, depth=depth))

    for line_no, raw_line in lines_with_ids:
        stripped = raw_line.rstrip("\r\n")
        if not stripped:
            raise ValueError(f"line {line_no}: Blank line in BC source.")
        tab_pos = stripped.find("\t")
        uuid = stripped[:tab_pos].strip() if tab_pos != -1 else ""
        if not uuid:
            raise ValueError(f"line {line_no}: Missing or empty game UUID before first tab.")
        b_idx = bucket_for(uuid)
        entry = f"{line_no}\t{stripped}\n"
        buffers[b_idx].append(entry)
        buf_bytes[b_idx] += len(entry)
        if buf_bytes[b_idx] >= flush_bytes:
            with bucket_paths[b_idx].open("a", encoding="utf-8") as fp:
                fp.writelines(buffers[b_idx])
            buffers[b_idx].clear()
            buf_bytes[b_idx] = 0

    _flush_bucket_buffers(bucket_paths, buffers, buf_bytes)
    return [p for p in bucket_paths if p.exists() and p.stat().st_size > 0]


def _iter_leaf_buckets(
    initial_buckets: list[Path],
    bucket_dir: Path,
    *,
    max_bucket_bytes: int,
    depth: int = 0,
    max_depth: int = 4,
    sub_fanout: int = 16,
) -> Iterator[Path]:
    for idx, bpath in enumerate(initial_buckets):
        if not bpath.exists():
            continue
        sz = bpath.stat().st_size
        if sz == 0:
            bpath.unlink(missing_ok=True)
            continue
        if sz > max_bucket_bytes and depth < max_depth:
            def _sub_iter(path: Path) -> Iterable[tuple[int, str]]:
                with path.open("r", encoding="utf-8") as fp:
                    for raw in fp:
                        t1 = raw.find("\t")
                        if t1 <= 0:
                            raise ValueError(f"Corrupt spool bucket record in {path}.")
                        yield int(raw[:t1]), raw[t1 + 1 :]

            with contextlib.closing(_sub_iter(bpath)) as sub_it:
                children = _spool_lines_to_buckets(
                    sub_it,
                    bucket_dir,
                    num_buckets=sub_fanout,
                    prefix=f"{bpath.stem}_sub{idx}",
                    depth=depth + 1,
                )
            bpath.unlink(missing_ok=True)
            yield from _iter_leaf_buckets(
                children,
                bucket_dir,
                max_bucket_bytes=max_bucket_bytes,
                depth=depth + 1,
                max_depth=max_depth,
                sub_fanout=sub_fanout,
            )
        else:
            yield bpath


def _pack_round_record(rec: dict[str, Any]) -> bytes:
    """Serialize one validated ordered round into compact variable-length raw bytes."""
    sp_t: Tensor = rec["sp_t"]
    nu_t: Tensor = rec["nu_t"]
    pr_t: Tensor = rec["pr_t"]
    ca_t: Tensor = rec["ca_t"]
    act_t: Tensor = rec["act_t"]
    pr_lens: list[int] = rec["pr_lens"]
    t_steps = int(sp_t.shape[0])
    full_pr_len = int(pr_lens[-1])
    full_pr = pr_t[-1, :full_pr_len].numpy().astype(np.uint16, copy=False)

    # Boolean indexing flattens in row order, including for non-contiguous views.
    sp = sp_t.numpy()
    ca = ca_t.numpy()
    sp_mask = sp != NUM_TYPES_OF_SPARSE_FEATURES
    ca_mask = ca != PAD_ACTION_ID
    uuid_bytes = str(rec["uuid"]).encode("utf-8")

    hdr = _REC_HDR_STRUCT.pack(
        t_steps,
        full_pr_len,
        int(rec["round_event_len"]),
        len(uuid_bytes),
        int(rec["final_rank"]) if rec["final_rank"] is not None else -1,
        int(rec["observer_seat"]),
    )
    parts = [
        hdr,
        sp_mask.sum(axis=1, dtype=np.uint8).tobytes(),
        sp[sp_mask].astype(np.uint16, copy=False).tobytes(),
        nu_t.numpy().astype(np.int32, copy=False).tobytes(),
        np.asarray(pr_lens, dtype=np.uint16).tobytes(),
        full_pr.tobytes(),
        ca_mask.sum(axis=1, dtype=np.uint8).tobytes(),
        ca[ca_mask].astype(np.uint16, copy=False).tobytes(),
        act_t.numpy().astype(np.uint8, copy=False).tobytes(),
        rec["override_limits"].numpy().astype(np.uint16, copy=False).tobytes(),
        uuid_bytes,
    ]
    return b"".join(parts)


_PackedLeaf = tuple[bytearray, bytearray, bool | None, int]


def _init_spool_worker() -> None:
    # Avoid starting a full intra-op thread pool in each spawned process.
    torch.set_num_threads(1)


def _stage_and_pack_leaf_bucket(
    leaf_path: Path,
    *,
    allow_unlabeled: bool,
    allow_incomplete: bool,
    enable_early_shape_hint: bool,
    reward_weights: Sequence[float],
) -> _PackedLeaf:
    """Keep parsed tensors in the worker and encode offsets relative to this leaf."""
    from kanachan.training.bc.trajectory_v2 import _validate_and_stage_bc_lines
    from kanachan.training.core.public_actions import compatible_calls

    with leaf_path.open("r", encoding="utf-8") as fp:
        lines = (line.split("\t", 1) for line in fp)
        records, labeled, games = _validate_and_stage_bc_lines(
            ((int(line_no), raw) for line_no, raw in lines),
            allow_unlabeled=allow_unlabeled,
            allow_incomplete=allow_incomplete,
            enable_early_shape_hint=enable_early_shape_hint,
            reward_weights=reward_weights,
            derive_full_v2=False,
        )

    packed = bytearray()
    index = bytearray()
    for rec in records:
        raw_rec = _pack_round_record(rec)
        index.extend(struct.pack("<Q", int(rec["first_line_no"])))
        index.extend(_INDEX_STRUCT.pack(
            len(packed),
            len(raw_rec),
            int(rec["round_event_len"]),
            int(rec["observer_total_steps"]),
            int(rec["num_steps"]),
            int(rec["final_rank"]) if rec["final_rank"] is not None else -1,
            int(rec["observer_seat"]),
        ))
        choices = int((rec["ca_t"][:, 1] < PAD_ACTION_ID).sum())
        # Only logged skips can have a positive override limit.
        lower = compatible_calls(rec["ca_t"], rec["override_limits"])
        ambiguous = lower.any(-1)
        all_legal = ambiguous & (lower.sum(-1) + 1 == (rec["ca_t"] < PAD_ACTION_ID).sum(-1))
        _SUPERVISION_INDEX.pack_into(
            index, len(index) - _SUPERVISION_INDEX.size, choices, int(ambiguous.sum()),
            int(all_legal.sum()), rec["observer_grade"], rec["num_discards"],
        )
        index.extend(hashlib.sha256(raw_rec).digest())
        packed.extend(raw_rec)
    return packed, index, labeled, games


def _unpack_round_record(
    raw_bytes: bytes, observer_total_steps: int, round_event_len: int
) -> dict[str, Any]:
    """Reconstruct bit-exact 4-field padded tensors for one stored round."""
    buf = memoryview(raw_bytes)
    if len(buf) < _REC_HDR_STRUCT.size:
        raise ValueError(
            f"Truncated round record header: expected >= {_REC_HDR_STRUCT.size} bytes, got {len(buf)}."
        )
    t_steps, full_pr_len, ev_len_hdr, uuid_len, final_rank, obs_seat = _REC_HDR_STRUCT.unpack_from(
        buf, 0
    )
    if ev_len_hdr != round_event_len:
        raise ValueError(
            f"Round record event_len mismatch: header={ev_len_hdr} vs index={round_event_len}."
        )
    pos = _REC_HDR_STRUCT.size

    sp_lens = np.frombuffer(buf, dtype=np.uint8, count=t_steps, offset=pos)
    pos += t_steps
    total_sp = int(sp_lens.sum())
    sp_concat = np.frombuffer(buf, dtype=np.uint16, count=total_sp, offset=pos)
    pos += total_sp * 2

    nu_arr = np.frombuffer(buf, dtype=np.int32, count=t_steps * NUM_NUMERIC_FEATURES, offset=pos).reshape(
        t_steps, NUM_NUMERIC_FEATURES
    )
    pos += t_steps * NUM_NUMERIC_FEATURES * 4

    pr_lens = np.frombuffer(buf, dtype=np.uint16, count=t_steps, offset=pos)
    pos += t_steps * 2
    full_pr = np.frombuffer(buf, dtype=np.uint16, count=full_pr_len, offset=pos)
    pos += full_pr_len * 2

    ca_lens = np.frombuffer(buf, dtype=np.uint8, count=t_steps, offset=pos)
    pos += t_steps
    total_ca = int(ca_lens.sum())
    ca_concat = np.frombuffer(buf, dtype=np.uint16, count=total_ca, offset=pos)
    pos += total_ca * 2

    acts = np.frombuffer(buf, dtype=np.uint8, count=t_steps, offset=pos)
    pos += t_steps
    limits = np.frombuffer(buf, dtype=np.uint16, count=t_steps, offset=pos)
    pos += t_steps * 2
    if pos + uuid_len != len(buf):
        raise ValueError(
            f"Corrupted/truncated round record: expected {pos + uuid_len} bytes, got {len(buf)}."
        )
    uuid_str = bytes(buf[pos : pos + uuid_len]).decode("utf-8")

    sp_t = torch.full(
        (t_steps, MAX_NUM_ACTIVE_SPARSE_FEATURES),
        NUM_TYPES_OF_SPARSE_FEATURES,
        dtype=torch.int32,
    )
    pr_t = torch.full(
        (t_steps, MAX_LENGTH_OF_PROGRESSION_FEATURES),
        NUM_TYPES_OF_PROGRESSION_FEATURES,
        dtype=torch.int32,
    )
    ca_t = torch.full(
        (t_steps, MAX_NUM_ACTION_CANDIDATES),
        PAD_ACTION_ID,
        dtype=torch.int32,
    )

    sp_off = 0
    ca_off = 0
    full_pr_t = torch.from_numpy(full_pr.astype(np.int32, copy=True))
    sp_concat_t = torch.from_numpy(sp_concat.astype(np.int32, copy=True))
    ca_concat_t = torch.from_numpy(ca_concat.astype(np.int32, copy=True))
    for t in range(t_steps):
        sl = int(sp_lens[t])
        if sl > 0:
            sp_t[t, :sl] = sp_concat_t[sp_off : sp_off + sl]
            sp_off += sl
        pl = int(pr_lens[t])
        if pl > 0:
            pr_t[t, :pl] = full_pr_t[:pl]
        cl = int(ca_lens[t])
        if cl > 0:
            ca_t[t, :cl] = ca_concat_t[ca_off : ca_off + cl]
            ca_off += cl

    return {
        "sp_t": sp_t,
        "nu_t": torch.from_numpy(nu_arr.copy()),
        "pr_t": pr_t,
        "ca_t": ca_t,
        "act_t": torch.from_numpy(acts.astype(np.int64, copy=True)),
        "override_limits": torch.from_numpy(limits.astype(np.int16, copy=True)),
        "final_rank": int(final_rank),
        "observer_total_steps": int(observer_total_steps),
        "observer_seat": int(obs_seat),
        "round_event_len": int(round_event_len),
        "uuid": uuid_str,
        "num_steps": int(t_steps),
    }


def _iter_run_slice(
    fp: Any,
    offset: int,
    byte_len: int,
    dtype: np.dtype[Any],
    sort_fields: tuple[str, ...],
    chunk_records: int,
) -> Iterator[tuple[Any, bytes]]:
    rec_size = dtype.itemsize
    if byte_len < 0 or byte_len % rec_size != 0:
        raise RuntimeError(
            f"Corrupt external merge run slice byte_len={byte_len} (rec_size={rec_size})."
        )
    if byte_len == 0:
        return
    fp.seek(offset)
    remaining = int(byte_len)
    chunk_bytes = max(1, int(chunk_records)) * rec_size
    arity = len(sort_fields)
    if arity not in (1, 2):
        raise ValueError(f"Unsupported sort_fields arity {arity}: {sort_fields}.")
    while remaining > 0:
        to_read = min(chunk_bytes, remaining)
        raw = fp.read(to_read)
        if not raw or len(raw) % rec_size != 0:
            raise RuntimeError(
                f"Truncated external merge run slice on disk at offset={offset}: "
                f"expected {to_read} bytes, got {len(raw) if raw else 0}."
            )
        remaining -= len(raw)
        arr = np.frombuffer(raw, dtype=dtype)
        n_recs = len(raw) // rec_size
        if arity == 1:
            keys = arr[sort_fields[0]].tolist()
        else:
            keys = zip(arr[sort_fields[0]].tolist(), arr[sort_fields[1]].tolist(), strict=True)
        for idx, k in enumerate(keys):
            base = idx * rec_size
            yield k, raw[base : base + rec_size]


def _external_merge_sorted_runs(
    unsorted_path: Path,
    work_dir: Path,
    *,
    dtype: np.dtype[Any],
    sort_fields: tuple[str, ...],
    run_records: int,
    max_fan_in: int = 16,
    run_prefix: str = "run",
    emit_fn: Callable[[Iterator[bytes]], None],
) -> None:
    """Strict O(1)-RAM external fixed-fan-in multi-pass merge sort using disk-backed Run manifests."""
    if max_fan_in < 2:
        raise ValueError(f"max_fan_in must be >= 2, got {max_fan_in}.")
    rec_size = dtype.itemsize
    run_chunk_bytes = max(1, int(run_records)) * rec_size
    flush_bytes = 64 * 1024
    emit_records = max(1, flush_bytes // rec_size)
    read_recs = max(16, min(512, (256 * 1024) // max(1, max_fan_in * rec_size)))
    work_dir.mkdir(parents=True, exist_ok=True)
    key_get = operator.itemgetter(0)

    def _cleanup_prefix_files() -> None:
        unsorted_path.unlink(missing_ok=True)
        if not work_dir.is_dir():
            return
        prefix_tag = f"{run_prefix}_"
        with os.scandir(work_dir) as it:
            for entry in it:
                if entry.name.startswith(prefix_tag):
                    try:
                        os.unlink(entry.path)
                    except FileNotFoundError:
                        pass

    cur_dat: Path | None = None
    cur_man: Path | None = None
    try:
        single_chunk_arr: np.ndarray | None = None
        p0_dat = work_dir / f"{run_prefix}_p0.dat"
        p0_man = work_dir / f"{run_prefix}_manifest_p0.bin"
        num_runs = 0
        p0_off = 0
        with unsorted_path.open("rb") as ufp:
            dat_fp: Any = None
            man_fp: Any = None
            try:
                while True:
                    raw = ufp.read(run_chunk_bytes)
                    if not raw:
                        break
                    if len(raw) % rec_size != 0:
                        raise RuntimeError(
                            f"Corrupt unsorted record file {unsorted_path}: size {len(raw)} not divisible by {rec_size}."
                        )
                    rarr = np.frombuffer(raw, dtype=dtype).copy()
                    del raw
                    rarr.sort(order=list(sort_fields), kind="mergesort")
                    run_nbytes = int(rarr.shape[0]) * rec_size
                    if num_runs == 0 and (run_nbytes < run_chunk_bytes or not ufp.peek(1)):
                        single_chunk_arr = rarr
                        break
                    if dat_fp is None:
                        dat_fp = p0_dat.open("wb")
                        man_fp = p0_man.open("wb")
                        cur_dat = p0_dat
                        cur_man = p0_man
                    rarr.tofile(dat_fp)
                    man_fp.write(_RUN_META_STRUCT.pack(p0_off, run_nbytes))
                    del rarr
                    p0_off += run_nbytes
                    num_runs += 1
            finally:
                for fp in (man_fp, dat_fp):
                    if fp is not None:
                        fp.close()

        unsorted_path.unlink(missing_ok=True)

        if single_chunk_arr is not None:
            arr_ref = single_chunk_arr
            single_chunk_arr = None

            def _single_chunk_iter(arr: np.ndarray) -> Iterator[bytes]:
                n_recs = int(arr.shape[0])
                for start in range(0, n_recs, emit_records):
                    yield arr[start : start + emit_records].tobytes()

            gen = _single_chunk_iter(arr_ref)
            del arr_ref
            try:
                emit_fn(gen)
            finally:
                gen.close()
            return

        if num_runs == 0 or cur_dat is None or cur_man is None:
            emit_fn(iter(()))
            return

        pass_idx = 1
        while num_runs > max_fan_in:
            nxt_dat = work_dir / f"{run_prefix}_p{pass_idx}.dat"
            nxt_man = work_dir / f"{run_prefix}_manifest_p{pass_idx}.bin"
            nxt_dat.unlink(missing_ok=True)
            nxt_man.unlink(missing_ok=True)
            out_offset = 0
            next_num_runs = 0
            for g_idx in range(0, num_runs, max_fan_in):
                take = min(max_fan_in, num_runs - g_idx)
                with cur_man.open("rb") as mfp:
                    mfp.seek(g_idx * _RUN_META_STRUCT.size)
                    man_bytes = mfp.read(take * _RUN_META_STRUCT.size)
                if len(man_bytes) != take * _RUN_META_STRUCT.size:
                    raise RuntimeError(f"Truncated external merge manifest {cur_man}.")
                group_slices = list(_RUN_META_STRUCT.iter_unpack(man_bytes))

                written_bytes = 0
                with contextlib.ExitStack() as stack:
                    fps = [stack.enter_context(cur_dat.open("rb")) for _ in range(take)]
                    out_fp = stack.enter_context(nxt_dat.open("ab"))
                    iters = [
                        stack.enter_context(
                            contextlib.closing(
                                _iter_run_slice(fp, off, blen, dtype, sort_fields, read_recs)
                            )
                        )
                        for fp, (off, blen) in zip(fps, group_slices, strict=True)
                    ]
                    out_buf: list[bytes] = []
                    out_buf_bytes = 0
                    for _k, rec_bytes in heapq.merge(*iters, key=key_get):
                        out_buf.append(rec_bytes)
                        out_buf_bytes += rec_size
                        written_bytes += rec_size
                        if out_buf_bytes >= flush_bytes:
                            out_fp.writelines(out_buf)
                            out_buf.clear()
                            out_buf_bytes = 0
                    if out_buf:
                        out_fp.writelines(out_buf)
                        out_buf.clear()

                with nxt_man.open("ab") as nmfp:
                    nmfp.write(_RUN_META_STRUCT.pack(out_offset, written_bytes))
                out_offset += written_bytes
                next_num_runs += 1

            cur_dat.unlink(missing_ok=True)
            cur_man.unlink(missing_ok=True)
            cur_dat = nxt_dat
            cur_man = nxt_man
            num_runs = next_num_runs
            pass_idx += 1

        with cur_man.open("rb") as mfp:
            man_bytes = mfp.read(num_runs * _RUN_META_STRUCT.size)
        if len(man_bytes) != num_runs * _RUN_META_STRUCT.size:
            raise RuntimeError(f"Truncated final external merge manifest {cur_man}.")
        final_slices = list(_RUN_META_STRUCT.iter_unpack(man_bytes))
        cur_man.unlink(missing_ok=True)

        with contextlib.ExitStack() as stack:
            fps = [stack.enter_context(cur_dat.open("rb")) for _ in range(num_runs)]
            iters = [
                stack.enter_context(
                    contextlib.closing(
                        _iter_run_slice(fp, off, blen, dtype, sort_fields, read_recs)
                    )
                )
                for fp, (off, blen) in zip(fps, final_slices, strict=True)
            ]

            def _chunked_merged() -> Iterator[bytes]:
                buf: list[bytes] = []
                for _k, rec_bytes in heapq.merge(*iters, key=key_get):
                    buf.append(rec_bytes)
                    if len(buf) >= emit_records:
                        yield b"".join(buf)
                        buf.clear()
                if buf:
                    yield b"".join(buf)

            gen = _chunked_merged()
            try:
                emit_fn(gen)
            finally:
                gen.close()
    finally:
        _cleanup_prefix_files()


def _close_handle_pair(pair: tuple[Any, Any]) -> None:
    for fp in pair:
        try:
            fp.close()
        except Exception:
            pass


def _cleanup_tracked_handles(
    handles: dict[int, tuple[Any, Any]],
    temp_dir: tempfile.TemporaryDirectory[str] | None,
) -> None:
    for pair in list(handles.values()):
        _close_handle_pair(pair)
    handles.clear()
    if temp_dir is not None:
        temp_dir.cleanup()


def _close_current_thread_pair(
    handles: dict[int, tuple[Any, Any]],
    lock: threading.Lock,
    tls: threading.local,
) -> None:
    pair = getattr(tls, "pair", None)
    if pair is None:
        return
    tls.pair = None
    with lock:
        handles.pop(id(pair), None)
    _close_handle_pair(pair)


def _get_or_open_tls_pair(
    path_a: Path,
    path_b: Path,
    *,
    handles: dict[int, tuple[Any, Any]],
    lock: threading.Lock,
    tls_getter: Callable[[], threading.local],
    is_closed_fn: Callable[[], bool],
    closed_err: str,
) -> tuple[Any, Any]:
    for _attempt in range(2):
        if is_closed_fn():
            raise RuntimeError(closed_err)
        cur_tls = tls_getter()
        pair = getattr(cur_tls, "pair", None)
        if pair is not None:
            with lock:
                is_active = id(pair) in handles and tls_getter() is cur_tls
            if is_active and not pair[0].closed and not pair[1].closed:
                return pair
            _close_current_thread_pair(handles, lock, cur_tls)
            continue

        fa = path_a.open("rb")
        try:
            fb = path_b.open("rb")
        except BaseException:
            try:
                fa.close()
            except Exception:
                pass
            raise
        new_pair = (fa, fb)
        with lock:
            if is_closed_fn():
                _close_handle_pair(new_pair)
                raise RuntimeError(closed_err)
            if tls_getter() is not cur_tls:
                _close_handle_pair(new_pair)
                continue
            handles[id(new_pair)] = new_pair
            cur_tls.pair = new_pair
        return new_pair
    raise RuntimeError("Failed to open thread-local reader pair due to concurrent close_readers().")


class DiskLengthBucketBatchSampler:
    """Bounded-memory, bounded-FD external disk length-bucketed batch sampler (§2).

    Both epoch schedule construction and steady-state rank iteration keep memory
    and file descriptors strictly independent of total dataset size ``N``:
    1. Streams ``index.bin`` in 4,096-record (~128 KB) chunks through recursive
       MSB SplitMix64 radix partitioning (at most ``radix <= max_merge_fan_in <= 16``
       concurrent open files, bounded partition size ``<= window_items``).
    2. Sorts one leaf partition at a time by random key, carries partial-pool tails across
       partitions (at most one partial batch globally when ``drop_last=False``),
       length-buckets each ``batch_size * bucket_mult`` pool, and streams batch round IDs
       to ``epoch_<e>_ids.bin`` + batch descriptors to disk.
    3. External multi-pass fixed fan-in merge sort (at most ``max_merge_fan_in + 1``
       concurrent open FDs and ``<= 320 KB`` merge buffers, ``O(log_{fan_in}(N))`` passes)
       writes fixed-width 12-byte ``epoch_<e>_schedule.bin``.
    4. Iteration and distributed rank seeking stream batches lazily via thread-local
       read handles (2 FDs per active reader thread) without full index arrays in RAM.
    """

    def __init__(
        self,
        index_path: Path,
        num_items: int,
        *,
        batch_size: int,
        seed: int = 0,
        bucket_mult: int = 8,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
        schedule_dir: Path | None = None,
        index_sha256: str = "",
        ordered_sample_sha256: str = "",
        window_items: int = 16384,
        max_merge_fan_in: int = 16,
        merge_run_batches: int | None = None,
        shared_schedule_across_ranks: bool | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if bucket_mult < 1:
            raise ValueError("bucket_mult must be >= 1.")
        if window_items < 1:
            raise ValueError("window_items must be >= 1.")
        if max_merge_fan_in < 2:
            raise ValueError(f"max_merge_fan_in must be >= 2, got {max_merge_fan_in}.")
        if merge_run_batches is not None and merge_run_batches < 1:
            raise ValueError(f"merge_run_batches must be >= 1, got {merge_run_batches}.")
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(f"Invalid distributed sampler coordinates rank={rank}, world_size={world_size}.")

        self.index_path = Path(index_path)
        self.num_items = _validate_bc_round_capacity(
            num_items, context="DiskLengthBucketBatchSampler.num_items"
        )
        self.batch_size = int(batch_size)
        if self.batch_size > MAX_BC_ROUNDS:
            raise ValueError(
                f"batch_size={self.batch_size} exceeds MAX_BC_ROUNDS={MAX_BC_ROUNDS}."
            )
        if not self.index_path.is_file():
            raise FileNotFoundError(f"BC index file does not exist: {self.index_path}")
        idx_size = int(self.index_path.stat().st_size)
        if idx_size % _INDEX_STRUCT.size != 0:
            raise ValueError(
                f"Corrupt BC index file {self.index_path}: byte size {idx_size} "
                f"is not divisible by {_INDEX_STRUCT.size}."
            )
        idx_records = _validate_bc_round_capacity(
            idx_size // _INDEX_STRUCT.size,
            context="DiskLengthBucketBatchSampler index record count",
        )
        if idx_records != self.num_items:
            raise ValueError(
                f"BC index record count ({idx_records}) != num_items ({self.num_items}) "
                f"for {self.index_path}."
            )
        self.seed = int(seed)
        self.bucket_mult = int(bucket_mult)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.drop_last = bool(drop_last)
        self.window_items = int(window_items)
        self.max_merge_fan_in = int(max_merge_fan_in)
        self.merge_run_batches = int(merge_run_batches) if merge_run_batches is not None else None
        self.index_sha256 = index_sha256 or sha256_file_bytes(self.index_path)[1]
        if ordered_sample_sha256:
            self.ordered_sample_sha256 = str(ordered_sample_sha256)
        else:
            meta_sib = self.index_path.parent / "meta.json"
            resolved_ord = ""
            if meta_sib.is_file():
                try:
                    m_obj = json.loads(meta_sib.read_text(encoding="utf-8"))
                    if m_obj.get("index_sha256") == self.index_sha256 and m_obj.get("ordered_sample_sha256"):
                        resolved_ord = str(m_obj["ordered_sample_sha256"])
                except Exception:
                    pass
            self.ordered_sample_sha256 = resolved_ord

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if schedule_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="kanachan_bc_sched_")
            self.schedule_dir = Path(self._temp_dir.name)
            self._shared_ddp = False
        else:
            self.schedule_dir = Path(schedule_dir)
            self.schedule_dir.mkdir(parents=True, exist_ok=True)
            if shared_schedule_across_ranks is None:
                self._shared_ddp = bool(
                    self.world_size > 1 and dist.is_available() and dist.is_initialized()
                )
            else:
                self._shared_ddp = bool(shared_schedule_across_ranks)

        self._tls = threading.local()
        self._handles_lock = threading.Lock()
        self._all_handles: dict[int, tuple[Any, Any]] = {}
        self._closed: bool = False
        self._finalizer = weakref.finalize(
            self, _cleanup_tracked_handles, self._all_handles, self._temp_dir
        )

        self.epoch: int = 0
        self.cursor: int = 0
        self.total_batches: int = 0
        self.num_rank_batches: int = 0
        self._sched_path: Path | None = None
        self._ids_path: Path | None = None
        self._meta_path: Path | None = None

        self._ensure_epoch_schedule(self.epoch)

    @staticmethod
    def _cleanup_resources(
        handles: dict[int, tuple[Any, Any]],
        temp_dir: tempfile.TemporaryDirectory[str] | None,
    ) -> None:
        _cleanup_tracked_handles(handles, temp_dir)

    def close_thread_readers(self) -> None:
        """Close and unregister only the calling thread's schedule/id file handles."""
        _close_current_thread_pair(self._all_handles, self._handles_lock, self._tls)

    def close_readers(self) -> None:
        with self._handles_lock:
            for pair in list(self._all_handles.values()):
                _close_handle_pair(pair)
            self._all_handles.clear()
            self._tls = threading.local()

    def close(self) -> None:
        self._closed = True
        self.close_readers()
        self._finalizer()

    def __enter__(self) -> DiskLengthBucketBatchSampler:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _epoch_paths(self, epoch: int) -> tuple[Path, Path, Path]:
        ds_tag = (self.ordered_sample_sha256 or self.index_sha256 or "noid")[:16]
        tag = f"{ds_tag}_s{self.seed}_b{self.batch_size}_m{self.bucket_mult}_d{int(self.drop_last)}_e{epoch}"
        return (
            self.schedule_dir / f"{tag}_schedule.bin",
            self.schedule_dir / f"{tag}_ids.bin",
            self.schedule_dir / f"{tag}_meta.json",
        )

    def _expected_schedule_meta(self, epoch: int) -> dict[str, Any]:
        return {
            "format": "kanachan_bc_disk_schedule_v3",
            "index_sha256": self.index_sha256,
            "ordered_sample_sha256": self.ordered_sample_sha256,
            "num_items": self.num_items,
            "batch_size": self.batch_size,
            "bucket_mult": self.bucket_mult,
            "drop_last": self.drop_last,
            "seed": self.seed,
            "epoch": int(epoch),
        }

    def _try_load_epoch_meta(self, epoch: int) -> bool:
        sched_p, ids_p, meta_p = self._epoch_paths(epoch)
        if not (meta_p.is_file() and sched_p.is_file() and ids_p.is_file()):
            return False
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(meta, dict):
            return False
        exp = self._expected_schedule_meta(epoch)
        for k, v in exp.items():
            if type(meta.get(k)) is not type(v) or meta.get(k) != v:
                return False
        tot_batches = meta.get("total_batches")
        tot_ids = meta.get("total_scheduled_ids")
        if (
            type(tot_batches) is not int
            or tot_batches < 0
            or type(tot_ids) is not int
            or tot_ids < 0
        ):
            return False
        try:
            if sched_p.stat().st_size != tot_batches * _SCHED_STRUCT.size:
                return False
            if ids_p.stat().st_size != tot_ids * _ID_SIZE:
                return False
            exp_sched_sha = meta.get("schedule_sha256")
            exp_ids_sha = meta.get("ids_sha256")
            if not isinstance(exp_sched_sha, str) or not isinstance(exp_ids_sha, str):
                return False
            _, act_sched_sha = sha256_file_bytes(sched_p)
            _, act_ids_sha = sha256_file_bytes(ids_p)
            if act_sched_sha != exp_sched_sha or act_ids_sha != exp_ids_sha:
                return False
        except OSError:
            return False
        self._set_active_epoch_files(sched_p, ids_p, meta_p, tot_batches)
        return True

    def _set_active_epoch_files(
        self, sched_p: Path, ids_p: Path, meta_p: Path, total_batches: int
    ) -> None:
        self.close_readers()
        self._sched_path = sched_p
        self._ids_path = ids_p
        self._meta_path = meta_p
        self.total_batches = int(total_batches)
        if self.total_batches == 0:
            self.num_rank_batches = 0
        elif self.world_size == 1:
            self.num_rank_batches = self.total_batches
        elif self.drop_last:
            self.num_rank_batches = self.total_batches // self.world_size
        else:
            self.num_rank_batches = math.ceil(self.total_batches / self.world_size)

    def _build_epoch_schedule_disk(self, epoch: int) -> None:
        sched_p, ids_p, meta_p = self._epoch_paths(epoch)
        pid = os.getpid()
        tid = threading.get_ident()
        work_dir = self.schedule_dir / f".build_e{epoch}_p{pid}_t{tid}"
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        tmp_sched = self.schedule_dir / f"{sched_p.name}.p{pid}.t{tid}.tmp"
        tmp_ids = self.schedule_dir / f"{ids_p.name}.p{pid}.t{tid}.tmp"
        tmp_meta = self.schedule_dir / f"{meta_p.name}.p{pid}.t{tid}.tmp"
        for p in (tmp_sched, tmp_ids, tmp_meta):
            p.unlink(missing_ok=True)

        try:
            if self.num_items == 0:
                tmp_sched.write_bytes(b"")
                tmp_ids.write_bytes(b"")
                _, sched_sha = sha256_file_bytes(tmp_sched)
                _, ids_sha = sha256_file_bytes(tmp_ids)
                meta_obj = {
                    **self._expected_schedule_meta(epoch),
                    "total_batches": 0,
                    "total_scheduled_ids": 0,
                    "schedule_sha256": sched_sha,
                    "ids_sha256": ids_sha,
                }
                tmp_meta.write_text(json.dumps(meta_obj, sort_keys=True), encoding="utf-8")
                self.close_readers()
                tmp_ids.replace(ids_p)
                tmp_sched.replace(sched_p)
                tmp_meta.replace(meta_p)
                self._set_active_epoch_files(sched_p, ids_p, meta_p, 0)
                return

            pool_sz = max(self.batch_size, self.batch_size * self.bucket_mult)
            part_target = max(self.window_items, 1)
            seed_mix = _splitmix64_scalar(self.seed + int(epoch) * 1009)
            radix_shift = max(1, min(4, self.max_merge_fan_in.bit_length() - 1))
            radix_fanout = 1 << radix_shift
            max_radix_depth = 64 // radix_shift
            node_counter = 0

            def _scatter_index_depth0() -> list[tuple[Path, int]]:
                read_chunk = 4096 * _INDEX_DTYPE.itemsize
                part_paths = [work_dir / f"radix_d0_b{b:02d}.bin" for b in range(radix_fanout)]
                part_bufs: list[list[bytes]] = [[] for _ in range(radix_fanout)]
                part_bytes = [0] * radix_fanout
                part_counts = [0] * radix_fanout
                pending_bytes = 0
                max_pending = 256 * 1024
                r_cursor = 0
                with contextlib.ExitStack() as stack:
                    open_fps: dict[int, Any] = {}

                    def _flush_b(bid: int) -> None:
                        nonlocal pending_bytes
                        chunks = part_bufs[bid]
                        if not chunks:
                            return
                        fp = open_fps.get(bid)
                        if fp is None:
                            fp = stack.enter_context(part_paths[bid].open("wb"))
                            open_fps[bid] = fp
                        fp.writelines(chunks)
                        chunks.clear()
                        pending_bytes -= part_bytes[bid]
                        part_bytes[bid] = 0

                    with self.index_path.open("rb") as idx_fp:
                        while True:
                            raw = idx_fp.read(read_chunk)
                            if not raw:
                                break
                            arr = np.frombuffer(raw, dtype=_INDEX_DTYPE)
                            cnt = int(arr.shape[0])
                            rids = np.arange(r_cursor, r_cursor + cnt, dtype=np.uint64)
                            r_cursor += cnt
                            keys = _splitmix64_u64_vec(np.uint64(seed_mix) ^ rids)
                            ev_lens = np.minimum(arr["ev_len"], np.uint32(65535)).astype(
                                np.uint16, copy=False
                            )
                            rec_arr = np.empty((cnt,), dtype=_PART_REC_DTYPE)
                            rec_arr["key"] = keys
                            rec_arr["round_id"] = _checked_u32_round_ids(rids)
                            rec_arr["ev_len"] = ev_lens
                            rec_arr["pad"] = np.uint16(0)

                            pids = (keys >> np.uint64(64 - radix_shift)) & np.uint64(radix_fanout - 1)
                            order = np.argsort(pids, kind="mergesort")
                            pids_s = pids[order]
                            rec_s = rec_arr[order]
                            uniq_pids, starts, counts = np.unique(
                                pids_s, return_index=True, return_counts=True
                            )
                            for p_val, st, ln in zip(
                                uniq_pids.tolist(), starts.tolist(), counts.tolist(), strict=True
                            ):
                                blob = rec_s[st : st + ln].tobytes()
                                part_bufs[p_val].append(blob)
                                part_bytes[p_val] += len(blob)
                                part_counts[p_val] += int(ln)
                                pending_bytes += len(blob)
                            if pending_bytes >= max_pending:
                                for bid in range(radix_fanout):
                                    _flush_b(bid)
                    for bid in range(radix_fanout):
                        _flush_b(bid)

                if r_cursor != self.num_items:
                    raise RuntimeError(
                        f"Index item count mismatch during schedule build: {r_cursor} != {self.num_items}."
                    )
                return [(part_paths[b], part_counts[b]) for b in range(radix_fanout) if part_counts[b] > 0]

            def _iter_sorted_partitions_dfs(bpath: Path, cnt: int, depth: int) -> Iterator[Path]:
                nonlocal node_counter
                if cnt <= part_target or depth >= max_radix_depth:
                    yield bpath
                    return
                nid = node_counter
                node_counter += 1
                sub_paths = [work_dir / f"radix_d{depth}_{nid}_b{b:02d}.bin" for b in range(radix_fanout)]
                sub_bufs: list[list[bytes]] = [[] for _ in range(radix_fanout)]
                sub_bytes = [0] * radix_fanout
                sub_counts = [0] * radix_fanout
                pending_bytes = 0
                max_pending = 256 * 1024
                shift_amt = np.uint64(64 - (depth + 1) * radix_shift)
                mask_u64 = np.uint64(radix_fanout - 1)
                read_chunk = 4096 * _PART_REC_DTYPE.itemsize
                with contextlib.ExitStack() as stack:
                    open_fps: dict[int, Any] = {}

                    def _flush_sub(bid: int) -> None:
                        nonlocal pending_bytes
                        chunks = sub_bufs[bid]
                        if not chunks:
                            return
                        fp = open_fps.get(bid)
                        if fp is None:
                            fp = stack.enter_context(sub_paths[bid].open("wb"))
                            open_fps[bid] = fp
                        fp.writelines(chunks)
                        chunks.clear()
                        pending_bytes -= sub_bytes[bid]
                        sub_bytes[bid] = 0

                    with bpath.open("rb") as bfp:
                        while True:
                            raw = bfp.read(read_chunk)
                            if not raw:
                                break
                            rarr = np.frombuffer(raw, dtype=_PART_REC_DTYPE)
                            pids = (rarr["key"] >> shift_amt) & mask_u64
                            order = np.argsort(pids, kind="mergesort")
                            pids_s = pids[order]
                            rec_s = rarr[order]
                            uniq_pids, starts, counts = np.unique(
                                pids_s, return_index=True, return_counts=True
                            )
                            for p_val, st, ln in zip(
                                uniq_pids.tolist(), starts.tolist(), counts.tolist(), strict=True
                            ):
                                blob = rec_s[st : st + ln].tobytes()
                                sub_bufs[p_val].append(blob)
                                sub_bytes[p_val] += len(blob)
                                sub_counts[p_val] += int(ln)
                                pending_bytes += len(blob)
                            if pending_bytes >= max_pending:
                                for bid in range(radix_fanout):
                                    _flush_sub(bid)
                    for bid in range(radix_fanout):
                        _flush_sub(bid)
                bpath.unlink(missing_ok=True)
                for bid in range(radix_fanout):
                    if sub_counts[bid] > 0:
                        yield from _iter_sorted_partitions_dfs(sub_paths[bid], sub_counts[bid], depth + 1)

            def _iter_leaf_partitions() -> Iterator[Path]:
                for top_path, top_cnt in _scatter_index_depth0():
                    yield from _iter_sorted_partitions_dfs(top_path, top_cnt, 1)

            # 2. Sort each bounded leaf partition by random key, length-bucket in pool_sz windows,
            #    and emit batch ID slices + unsorted batch descriptors on disk.
            unsorted_batches_p = work_dir / "unsorted_batches.bin"
            batch_seed = _splitmix64_scalar(seed_mix ^ 0xA5A5_5A5A_F0F0_0F0F)
            carry = np.empty((0,), dtype=_PART_REC_DTYPE)
            id_offset = 0
            total_batches = 0
            ids_buf: list[bytes] = []
            ids_buf_bytes = 0
            ub_buf: list[bytes] = []

            def _emit_batch_slice(sl: np.ndarray, ids_fp: Any, ub_fp: Any) -> None:
                nonlocal id_offset, total_batches, ids_buf_bytes
                cnt_b = int(sl.shape[0])
                id_bytes = _checked_u32_round_ids(sl["round_id"]).tobytes()
                ids_buf.append(id_bytes)
                ids_buf_bytes += len(id_bytes)
                if ids_buf_bytes >= 262144:
                    ids_fp.writelines(ids_buf)
                    ids_buf.clear()
                    ids_buf_bytes = 0
                bkey = _splitmix64_scalar(batch_seed ^ total_batches)
                ub_buf.append(struct.pack("<QQII", bkey, id_offset, cnt_b, 0))
                if len(ub_buf) >= 4096:
                    ub_fp.writelines(ub_buf)
                    ub_buf.clear()
                id_offset += cnt_b
                total_batches += 1

            with tmp_ids.open("wb") as ids_fp, unsorted_batches_p.open("wb") as ub_fp:
                with contextlib.closing(_iter_leaf_partitions()) as part_iter:
                    for ppath in part_iter:
                        if not ppath.is_file() or ppath.stat().st_size == 0:
                            ppath.unlink(missing_ok=True)
                            continue
                        part_arr = np.fromfile(ppath, dtype=_PART_REC_DTYPE)
                        ppath.unlink(missing_ok=True)
                        part_arr.sort(order=["key", "round_id"])
                        if carry.shape[0] > 0:
                            work = np.concatenate([carry, part_arr])
                        else:
                            work = part_arr

                        full_n = (int(work.shape[0]) // pool_sz) * pool_sz
                        for s in range(0, full_n, pool_sz):
                            pool = work[s : s + pool_sz].copy()
                            pool.sort(order=["ev_len", "key", "round_id"])
                            for b in range(0, pool_sz, self.batch_size):
                                _emit_batch_slice(pool[b : b + self.batch_size], ids_fp, ub_fp)
                        carry = work[full_n:].copy()

                if carry.shape[0] > 0:
                    if self.drop_last:
                        # Still in permutation order. Drop before sorting by length.
                        carry = carry[: (len(carry) // self.batch_size) * self.batch_size]
                    carry.sort(order=["ev_len", "key", "round_id"])
                    for b in range(0, int(carry.shape[0]), self.batch_size):
                        sl = carry[b : b + self.batch_size]
                        if self.drop_last and int(sl.shape[0]) < self.batch_size:
                            continue
                        _emit_batch_slice(sl, ids_fp, ub_fp)

                if ids_buf:
                    ids_fp.writelines(ids_buf)
                    ids_buf.clear()
                if ub_buf:
                    ub_fp.writelines(ub_buf)
                    ub_buf.clear()

            # 3. External multi-pass fixed-fan-in merge sort into fixed-record schedule.bin.
            run_batches = self.merge_run_batches or max(256, part_target // 2)
            if total_batches == 0:
                unsorted_batches_p.unlink(missing_ok=True)
                tmp_sched.write_bytes(b"")
            else:
                def _write_sched_chunks(chunks: Iterator[bytes]) -> None:
                    with tmp_sched.open("wb") as sfp:
                        for chunk in chunks:
                            if not chunk:
                                continue
                            arr = np.frombuffer(chunk, dtype=_UNSORTED_BATCH_DTYPE)
                            out_arr = np.empty((int(arr.shape[0]),), dtype=_SCHED_DTYPE)
                            out_arr["id_offset"] = arr["id_offset"]
                            out_arr["count"] = arr["count"]
                            sfp.write(out_arr.tobytes())

                _external_merge_sorted_runs(
                    unsorted_batches_p,
                    work_dir,
                    dtype=_UNSORTED_BATCH_DTYPE,
                    sort_fields=("bkey", "id_offset"),
                    run_records=run_batches,
                    max_fan_in=self.max_merge_fan_in,
                    run_prefix="batch_run",
                    emit_fn=_write_sched_chunks,
                )

            _, sched_sha = sha256_file_bytes(tmp_sched)
            _, ids_sha = sha256_file_bytes(tmp_ids)
            meta_obj = {
                **self._expected_schedule_meta(epoch),
                "total_batches": int(total_batches),
                "total_scheduled_ids": int(id_offset),
                "schedule_sha256": str(sched_sha),
                "ids_sha256": str(ids_sha),
            }
            tmp_meta.write_text(json.dumps(meta_obj, sort_keys=True), encoding="utf-8")
            self.close_readers()
            tmp_ids.replace(ids_p)
            tmp_sched.replace(sched_p)
            tmp_meta.replace(meta_p)
            self._set_active_epoch_files(sched_p, ids_p, meta_p, total_batches)
        finally:
            if work_dir.exists():
                shutil.rmtree(work_dir, ignore_errors=True)
            for p in (tmp_sched, tmp_ids, tmp_meta):
                p.unlink(missing_ok=True)

    def _ensure_epoch_schedule(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.cursor = 0
        if (
            self._shared_ddp
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            rank = dist.get_rank()
            sync_box: list[Any] = [None]
            if rank == 0:
                try:
                    if not self._try_load_epoch_meta(self.epoch):
                        self._build_epoch_schedule_disk(self.epoch)
                    sync_box[0] = {"ok": True, "total_batches": self.total_batches}
                except BaseException as exc:  # noqa: BLE001
                    sync_box[0] = {"ok": False, "err": f"{type(exc).__name__}: {exc}"}
            dist.broadcast_object_list(sync_box, src=0)
            msg = sync_box[0]
            if not isinstance(msg, dict) or not msg.get("ok"):
                err_txt = msg.get("err") if isinstance(msg, dict) else "unknown error"
                raise RuntimeError(f"Rank-0 DiskLengthBucketBatchSampler build failed: {err_txt}")
            def _verify_peer_schedule() -> None:
                if rank == 0:
                    return
                if not self._try_load_epoch_meta(self.epoch):
                    raise RuntimeError(
                        f"Shared disk batch schedule unavailable on rank {rank}: {self.schedule_dir}"
                    )
                if self.total_batches != int(msg["total_batches"]):
                    raise RuntimeError(
                        f"Shared disk batch schedule on rank {rank} disagrees with rank 0 batch count."
                    )

            ddp_sync_local_call(_verify_peer_schedule, is_ddp=True, phase="bc_verify_peer_schedule")
            return
        if self._try_load_epoch_meta(self.epoch):
            return
        self._build_epoch_schedule_disk(self.epoch)

    def _get_thread_handles(self) -> tuple[Any, Any]:
        assert self._sched_path is not None and self._ids_path is not None
        return _get_or_open_tls_pair(
            self._sched_path,
            self._ids_path,
            handles=self._all_handles,
            lock=self._handles_lock,
            tls_getter=lambda: self._tls,
            is_closed_fn=lambda: self._closed,
            closed_err="DiskLengthBucketBatchSampler is closed.",
        )

    def get_rank_batch(self, pos: int) -> tuple[list[int], float]:
        """Seek a single batch by local rank cursor position in O(1) RAM."""
        if not 0 <= pos < self.num_rank_batches:
            raise IndexError(f"Rank batch pos={pos} out of range [0, {self.num_rank_batches}).")
        g_idx = pos * self.world_size + self.rank
        if g_idx < self.total_batches:
            sched_idx = g_idx
            weight = 1.0
        else:
            sched_idx = self.total_batches - 1
            weight = 0.0
        sfp, ifp = self._get_thread_handles()
        sfp.seek(sched_idx * _SCHED_STRUCT.size)
        sched_raw = sfp.read(_SCHED_STRUCT.size)
        if len(sched_raw) != _SCHED_STRUCT.size:
            raise EOFError(
                f"Short read on epoch schedule descriptor at sched_idx={sched_idx}: "
                f"expected {_SCHED_STRUCT.size} bytes, got {len(sched_raw)}."
            )
        id_off, count = _SCHED_STRUCT.unpack(sched_raw)
        ifp.seek(id_off * _ID_SIZE)
        ids_raw = ifp.read(count * _ID_SIZE)
        if len(ids_raw) != count * _ID_SIZE:
            raise EOFError(
                f"Short read on epoch schedule IDs at sched_idx={sched_idx}: "
                f"expected {count * _ID_SIZE} bytes, got {len(ids_raw)}."
            )
        idxs = list(np.frombuffer(ids_raw, dtype="<u4").tolist())
        return idxs, weight

    def reset_epoch(self, epoch: int) -> None:
        self._ensure_epoch_schedule(int(epoch))

    def iter_pending_indexed_batches(self) -> Iterator[tuple[int, list[int], float]]:
        """Lazily stream ``(cursor_pos, round_indices, batch_weight)`` in O(1) RAM."""
        for pos in range(self.cursor, self.num_rank_batches):
            idxs, w = self.get_rank_batch(pos)
            yield pos, idxs, w

    def assigned_sample_indices(self) -> list[int]:
        """Return unique dataset indices assigned to this rank (for diagnostics/unit tests)."""
        out: list[int] = []
        for pos in range(self.num_rank_batches):
            idxs, w = self.get_rank_batch(pos)
            if w > 0.0:
                out.extend(idxs)
        return out

    def __len__(self) -> int:
        return self.num_rank_batches

    def iter_weighted_batches(self) -> Iterator[tuple[list[int], float]]:
        while self.cursor < self.num_rank_batches:
            idxs, weight = self.get_rank_batch(self.cursor)
            self.cursor += 1
            yield idxs, weight

    def __iter__(self) -> Iterator[list[int]]:
        while self.cursor < self.num_rank_batches:
            idxs, _ = self.get_rank_batch(self.cursor)
            self.cursor += 1
            yield idxs

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": "kanachan_disk_sampler_v2",
            "index_sha256": self.index_sha256,
            "ordered_sample_sha256": self.ordered_sample_sha256,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "bucket_mult": self.bucket_mult,
            "num_items": self.num_items,
            "rank": self.rank,
            "world_size": self.world_size,
            "drop_last": self.drop_last,
        }

    def validate_resume_state(self, state: dict[str, Any]) -> tuple[int, int]:
        """Validate without changing state or entering schedule collectives."""
        if state.get("format") != "kanachan_disk_sampler_v2":
            raise ValueError(
                f"Incompatible DiskLengthBucketBatchSampler state format: {state.get('format')!r}."
            )
        saved_ord = state.get("ordered_sample_sha256") or ""
        if self.ordered_sample_sha256 or saved_ord:
            if not self.ordered_sample_sha256 or saved_ord != self.ordered_sample_sha256:
                raise ValueError("DiskLengthBucketBatchSampler ordered_sample_sha256 mismatch on resume.")
        else:
            saved_sha = state.get("index_sha256")
            if saved_sha is not None and saved_sha != self.index_sha256:
                raise ValueError("DiskLengthBucketBatchSampler index_sha256 mismatch on resume.")
        if (
            int(state["seed"]) != self.seed
            or int(state["batch_size"]) != self.batch_size
            or int(state.get("bucket_mult", self.bucket_mult)) != self.bucket_mult
            or int(state["num_items"]) != self.num_items
            or int(state.get("rank", 0)) != self.rank
            or int(state.get("world_size", 1)) != self.world_size
            or bool(state.get("drop_last", False)) != self.drop_last
        ):
            raise ValueError("DiskLengthBucketBatchSampler config mismatch on resume.")
        epoch, cursor = state["epoch"], state["cursor"]
        if type(epoch) is not int or epoch < 0 or not -(1 << 63) <= self.seed + epoch * 1009 < (1 << 64):
            raise ValueError(f"DiskLengthBucketBatchSampler invalid epoch={epoch!r} on resume.")
        if type(cursor) is not int or not 0 <= cursor <= len(self):
            raise ValueError(f"DiskLengthBucketBatchSampler cursor={cursor!r} out of bounds [0, {len(self)}] on resume.")
        return epoch, cursor

    def apply_resume_cursor(self, target_cursor: int) -> None:
        if not 0 <= target_cursor <= len(self):
            raise ValueError(
                f"DiskLengthBucketBatchSampler cursor={target_cursor} out of bounds [0, {len(self)}] on resume."
            )
        self.cursor = target_cursor

    def load_state_dict(self, state: dict[str, Any]) -> None:
        epoch, cursor = self.validate_resume_state(state)
        self.reset_epoch(epoch)
        self.apply_resume_cursor(cursor)


class SpoolingRoundBCDataSource:
    """Out-of-core canonical-order hash-bucketed & disk-indexed round BC source (§2)."""

    def __init__(
        self,
        source: Path | Sequence[Path],
        *,
        cache_dir: Path | None = None,
        num_hash_buckets: int = 64,
        max_bucket_bytes: int = 64 * 1024 * 1024,
        max_rounds: int | None = None,
        allow_unlabeled: bool = False,
        allow_incomplete: bool = False,
        enable_early_shape_hint: bool = False,
        reward_weights: Sequence[float] = DEFAULT_REWARD_WEIGHTS,
        reuse_cache: bool = True,
        suit_augmentation: bool = False,
        aug_seed: int = 1337,
        sampler_seed: int = 42,
        batch_size: int | None = None,
        bucket_mult: int = 8,
        drop_last: bool = False,
        schema_version: str | None = None,
        verify_source_per_rank: bool = False,
        spool_workers: int = 1,
        split: str = "train",
    ) -> None:
        if num_hash_buckets < 1:
            raise ValueError("num_hash_buckets must be >= 1.")
        if max_bucket_bytes < 512:
            raise ValueError("max_bucket_bytes must be >= 512.")
        if int(spool_workers) < 1:
            raise ValueError(f"spool_workers must be >= 1, got {spool_workers}.")
        if max_rounds is not None:
            max_rounds = _validate_bc_round_capacity(max_rounds, context="max_rounds")

        self.spool_workers = int(spool_workers)

        is_ddp = bool(cache_dir is not None and dist.is_available() and dist.is_initialized())
        self.source_files, manifest_entries = ddp_sync_local_call(
            lambda: resolve_dataset_source_with_manifest(source, kind="bc", split=split),
            is_ddp=is_ddp,
            phase="bc_resolve_source",
        )
        self.num_hash_buckets = int(num_hash_buckets)
        self.max_bucket_bytes = int(max_bucket_bytes)
        self.max_rounds = max_rounds
        self.allow_unlabeled = bool(allow_unlabeled)
        self.allow_incomplete = bool(allow_incomplete)
        self.enable_early_shape_hint = bool(enable_early_shape_hint)
        self.reward_weights = ddp_sync_local_call(
            lambda: validate_reward_weights(reward_weights),
            is_ddp=is_ddp, phase="bc_validate_reward_weights",
        )
        self.schema_version = str(schema_version or SOURCE_V3_BC_FORMAT_VERSION)

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.source_data_sha256, self.source_file_fingerprints = compute_source_data_fingerprint(
            self.source_files,
            source_format=self.schema_version,
            max_items=self.max_rounds,
            shared_across_ranks=is_ddp,
            verify_source_per_rank=bool(verify_source_per_rank),
            expected_manifest_entries=manifest_entries,
        )
        self.spool_recipe_sha256 = compute_bc_spool_recipe_fingerprint(
            allow_unlabeled=self.allow_unlabeled,
            allow_incomplete=self.allow_incomplete,
            enable_early_shape_hint=self.enable_early_shape_hint,
            max_rounds=self.max_rounds,
            schema_version=self.schema_version,
            reward_weights=self.reward_weights,
        )
        if cache_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="kanachan_bc_spool_")
            self.cache_root = Path(self._temp_dir.name)
            self._persistent_cache = False
            self._set_cache_dir(self.cache_root)
        else:
            self.cache_root = Path(cache_dir)
            # Physical layout affects file offsets but not the ordered training identity.
            key = hashlib.sha256(
                f"layout-v1:{self.source_data_sha256}:{self.spool_recipe_sha256}:"
                f"{self.num_hash_buckets}:{self.max_bucket_bytes}".encode("ascii")
            ).hexdigest()[:24]
            self._cache_prefix = f"v2_{key}_"
            self._current_path = self.cache_root / f"v2_{key}.current"
            self._persistent_cache = True
        self.preprocess_recipe_sha256 = compute_bc_preprocess_fingerprint(
            allow_unlabeled=self.allow_unlabeled,
            allow_incomplete=self.allow_incomplete,
            enable_early_shape_hint=self.enable_early_shape_hint,
            max_rounds=self.max_rounds,
            suit_augmentation=suit_augmentation,
            aug_seed=aug_seed,
            sampler_seed=sampler_seed,
            batch_size=batch_size,
            bucket_mult=bucket_mult,
            drop_last=drop_last,
            schema_version=self.schema_version,
            reward_weights=self.reward_weights,
        )
        self.data_sha256 = combine_dataset_identity(
            self.source_data_sha256, self.preprocess_recipe_sha256
        )

        self.num_games: int = 0
        self.num_rounds: int = 0
        self.index_sha256: str = ""
        self.rounds_sha256: str = ""
        self.ordered_sample_sha256: str = ""
        self.index_bytes: int = 0
        self.rounds_bytes: int = 0

        self._tls = threading.local()
        self._handles_lock = threading.Lock()
        self._all_handles: dict[int, tuple[Any, Any]] = {}
        self._closed: bool = False
        self._finalizer = weakref.finalize(
            self, _cleanup_tracked_handles, self._all_handles, self._temp_dir
        )

        if is_ddp and dist.get_world_size() > 1:
            rank = dist.get_rank()
            sync_box: list[Any] = [None]
            if rank == 0:
                try:
                    if not (reuse_cache and self._try_load_current()):
                        self._build_disk_cache()
                    sync_box[0] = {
                        "ok": True,
                        "generation": self.cache_dir.name,
                        "num_rounds": self.num_rounds,
                        "index_sha256": self.index_sha256,
                        "rounds_sha256": self.rounds_sha256,
                        "ordered_sample_sha256": self.ordered_sample_sha256,
                    }
                except BaseException as exc:  # noqa: BLE001
                    sync_box[0] = {"ok": False, "err": f"{type(exc).__name__}: {exc}"}
            dist.broadcast_object_list(sync_box, src=0)
            msg = sync_box[0]
            if not isinstance(msg, dict) or not msg.get("ok"):
                err_txt = msg.get("err") if isinstance(msg, dict) else "unknown error"
                raise RuntimeError(f"Rank-0 BC disk spool build failed: {err_txt}")
            def _verify_peer_spool() -> None:
                if rank == 0:
                    return
                # Pin rank zero's generation even if a different job just published.
                if self._persistent_cache:
                    self._pin_cache_generation(msg["generation"])
                if not self._try_load_cached_meta():
                    raise RuntimeError(
                        f"Shared BC spool cache unavailable on rank {rank}: {self.cache_dir}"
                    )
                if (
                    self.num_rounds != int(msg["num_rounds"])
                    or self.index_sha256 != msg["index_sha256"]
                    or self.rounds_sha256 != msg["rounds_sha256"]
                    or self.ordered_sample_sha256 != msg["ordered_sample_sha256"]
                ):
                    raise RuntimeError(
                        f"Shared BC spool cache on rank {rank} disagrees with rank 0 metadata: {self.cache_dir}"
                    )

            ddp_sync_local_call(_verify_peer_spool, is_ddp=True, phase="bc_verify_peer_spool")
        elif not (reuse_cache and self._try_load_current()):
            self._build_disk_cache()

    def _set_cache_dir(self, path: Path) -> None:
        self.cache_dir = path
        self.rounds_path = path / "rounds.bin"
        self.index_path = path / "index.bin"
        self.meta_path = path / "meta.json"

    def _pin_cache_generation(self, name: str) -> None:
        suffix = name.removeprefix(self._cache_prefix)
        if not name.startswith(self._cache_prefix) or len(suffix) != 32 or any(
            c not in "0123456789abcdef" for c in suffix
        ):
            raise ValueError(f"Invalid BC cache generation for this layout: {name!r}.")
        self._set_cache_dir(self.cache_root / name)

    def _try_load_current(self) -> bool:
        if not self._persistent_cache:
            return False
        try:
            name = self._current_path.read_text(encoding="ascii").strip()
            self._pin_cache_generation(name)
        except (OSError, UnicodeDecodeError, ValueError):
            return False
        return self._try_load_cached_meta()

    def bind_preprocess_config(
        self,
        *,
        suit_augmentation: bool,
        aug_seed: int,
        sampler_seed: int,
        batch_size: int | None,
        bucket_mult: int = 8,
        drop_last: bool = False,
        schema_version: str | None = None,
    ) -> None:
        """Bind full deterministic replay/augmentation parameters into preprocess fingerprint."""
        sv = str(schema_version or self.schema_version)
        self.preprocess_recipe_sha256 = compute_bc_preprocess_fingerprint(
            allow_unlabeled=self.allow_unlabeled,
            allow_incomplete=self.allow_incomplete,
            enable_early_shape_hint=self.enable_early_shape_hint,
            max_rounds=self.max_rounds,
            suit_augmentation=suit_augmentation,
            aug_seed=aug_seed,
            sampler_seed=sampler_seed,
            batch_size=batch_size,
            bucket_mult=bucket_mult,
            drop_last=drop_last,
            schema_version=sv,
            reward_weights=self.reward_weights,
        )
        self.data_sha256 = combine_dataset_identity(
            self.source_data_sha256, self.preprocess_recipe_sha256
        )

    @staticmethod
    def _cleanup_resources(
        handles: dict[int, tuple[Any, Any]],
        temp_dir: tempfile.TemporaryDirectory[str] | None,
    ) -> None:
        _cleanup_tracked_handles(handles, temp_dir)

    def _try_load_cached_meta(self) -> bool:
        if not (self.meta_path.is_file() and self.index_path.is_file() and self.rounds_path.is_file()):
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(meta, dict):
            return False
        if meta.get("format") != "kanachan_bc_round_spool_v5":
            return False
        if "num_rounds" not in meta:
            return False
        n_rounds = _validate_bc_round_capacity(
            meta["num_rounds"], context="cached meta num_rounds"
        )
        if meta.get("max_rounds") is not None:
            _validate_bc_round_capacity(
                meta["max_rounds"], context="cached meta max_rounds"
            )
        if not meta.get("ordered_sample_sha256"):
            return False
        if meta.get("source_data_sha256") != self.source_data_sha256:
            return False
        if meta.get("spool_recipe_sha256") != self.spool_recipe_sha256:
            return False
        if meta.get("source_files") != self.source_file_fingerprints:
            return False
        for key, cur_val in (
            ("num_hash_buckets", self.num_hash_buckets),
            ("max_bucket_bytes", self.max_bucket_bytes),
            ("allow_unlabeled", self.allow_unlabeled),
            ("allow_incomplete", self.allow_incomplete),
            ("enable_early_shape_hint", self.enable_early_shape_hint),
            ("max_rounds", self.max_rounds),
            ("schema_version", self.schema_version),
        ):
            if type(meta.get(key)) is not type(cur_val) or meta.get(key) != cur_val:
                return False

        exp_idx_bytes = int(meta["index_bytes"])
        exp_rds_bytes = int(meta["rounds_bytes"])
        if exp_idx_bytes != n_rounds * _INDEX_STRUCT.size:
            return False
        if self.index_path.stat().st_size != exp_idx_bytes or self.rounds_path.stat().st_size != exp_rds_bytes:
            return False
        # Validate the cached normalization counts in the same bounded pass as the index hash.
        counts = _SupervisionCounts()
        digest = hashlib.sha256()
        with self.index_path.open("rb") as fp:
            while chunk := fp.read(_INDEX_STRUCT.size * 32768):
                digest.update(chunk)
                records = np.frombuffer(chunk, dtype=_INDEX_DTYPE)
                if (records["grade"] >= 16).any() or (records["obs_total"] == 0).any():
                    return False
                counts.add(records)
            idx_sz, idx_sha = fp.tell(), digest.hexdigest()
        for key, value in counts.metadata().items():
            if key == "rank_mass":
                # Merge output and cache reads may have different chunk boundaries.
                if not isinstance(meta.get(key), (int, float)) or not math.isclose(meta[key], value, rel_tol=1e-12):
                    return False
            elif meta.get(key) != value:
                return False
        rds_sz, rds_sha = sha256_file_bytes(self.rounds_path)
        if idx_sz != exp_idx_bytes or idx_sha != meta.get("index_sha256"):
            return False
        if rds_sz != exp_rds_bytes or rds_sha != meta.get("rounds_sha256"):
            return False

        for key in counts.metadata():
            setattr(self, key, meta[key])
        self.num_games = int(meta["num_games"])
        self.num_rounds = n_rounds
        self.index_sha256 = idx_sha
        self.rounds_sha256 = rds_sha
        self.ordered_sample_sha256 = str(meta["ordered_sample_sha256"])
        self.index_bytes = idx_sz
        self.rounds_bytes = rds_sz
        return True

    def _build_disk_cache(self) -> None:
        if not self._persistent_cache:
            self._build_disk_cache_files()
            return
        import uuid

        self.cache_root.mkdir(parents=True, exist_ok=True)
        name = self._cache_prefix + uuid.uuid4().hex
        published = self.cache_root / name
        with tempfile.TemporaryDirectory(dir=self.cache_root, prefix=".bc-build-") as tmp:
            staging = Path(tmp) / "spool"
            staging.mkdir()
            self._set_cache_dir(staging)
            self._build_disk_cache_files()
            pointer = Path(tmp) / "current"
            pointer.write_text(name, encoding="ascii")
            staging.rename(published)
            # Only this small pointer is replaced. Readers may still be opening
            # files lazily from an earlier generation, so leave those intact.
            pointer.replace(self._current_path)
            self._set_cache_dir(published)

    def _build_disk_cache_files(self) -> None:
        import uuid as _uuid

        pid = os.getpid()
        tid = threading.get_ident()
        gen = _uuid.uuid4().hex[:12]
        bucket_dir = self.cache_dir / f".buckets_p{pid}_t{tid}_{gen}_tmp"
        if bucket_dir.exists():
            shutil.rmtree(bucket_dir)
        bucket_dir.mkdir(parents=True, exist_ok=True)

        tmp_rounds = self.cache_dir / f"rounds.bin.p{pid}.t{tid}.{gen}.tmp"
        tmp_index = self.cache_dir / f"index.bin.p{pid}.t{tid}.{gen}.tmp"
        tmp_meta = self.cache_dir / f"meta.json.p{pid}.t{tid}.{gen}.tmp"
        tmp_unsorted_idx = self.cache_dir / f"index.unsorted.p{pid}.t{tid}.{gen}.tmp"
        for p in (tmp_rounds, tmp_index, tmp_meta, tmp_unsorted_idx):
            p.unlink(missing_ok=True)

        def _raw_source_iter() -> Iterable[tuple[int, str]]:
            global_line = 0
            for fpath in self.source_files:
                with _open_bc_text(fpath) as fp:
                    for raw in fp:
                        global_line += 1
                        yield global_line, raw

        rds_hasher = hashlib.sha256()
        idx_hasher = hashlib.sha256()
        ord_hasher = hashlib.sha256()
        num_rounds_total = 0
        num_games_total = 0
        seen_labeled_global: bool | None = None
        offset = 0

        try:
            with contextlib.closing(_raw_source_iter()) as raw_src_it:
                top_buckets = _spool_lines_to_buckets(
                    raw_src_it,
                    bucket_dir,
                    num_buckets=self.num_hash_buckets,
                    prefix="root",
                    depth=0,
                )

            stage = partial(
                _stage_and_pack_leaf_bucket,
                allow_unlabeled=self.allow_unlabeled,
                allow_incomplete=self.allow_incomplete,
                enable_early_shape_hint=self.enable_early_shape_hint,
                reward_weights=self.reward_weights,
            )

            def _iter_staged_leaves(leaf_iter: Iterator[Path]) -> Iterator[tuple[Path, _PackedLeaf]]:
                if self.spool_workers == 1 or sum(p.stat().st_size for p in top_buckets) < _SPOOL_MP_MIN_BYTES:
                    for path in leaf_iter:
                        yield path, stage(path)
                    return

                in_flight: deque[tuple[Path, int, Future[_PackedLeaf]]] = deque()
                in_flight_bytes = 0
                # max_bucket_bytes limits one leaf. Allow one normal leaf per worker.
                max_in_flight_bytes = self.spool_workers * self.max_bucket_bytes
                with ProcessPoolExecutor(
                    max_workers=self.spool_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_spool_worker,
                ) as pool:
                    try:
                        for path in leaf_iter:
                            size = path.stat().st_size
                            # A leaf exceeding the entire budget must run alone.
                            while in_flight and (
                                len(in_flight) >= self.spool_workers
                                or in_flight_bytes + size > max_in_flight_bytes
                            ):
                                first, first_size, future = in_flight.popleft()
                                in_flight_bytes -= first_size
                                yield first, future.result()
                                del future
                            in_flight.append((path, size, pool.submit(stage, path)))
                            in_flight_bytes += size
                        while in_flight:
                            first, _, future = in_flight.popleft()
                            yield first, future.result()
                            del future
                    finally:
                        for _, _, future in in_flight:
                            future.cancel()

            with (
                tmp_rounds.open("wb") as r_fp,
                tmp_unsorted_idx.open("wb") as uidx_fp,
                contextlib.closing(
                    _iter_leaf_buckets(
                        top_buckets,
                        bucket_dir,
                        max_bucket_bytes=self.max_bucket_bytes,
                    )
                ) as leaf_iter,
                contextlib.closing(_iter_staged_leaves(leaf_iter)) as leaves,
            ):
                for leaf_path, (packed, index, bucket_labeled, bucket_games) in leaves:
                    leaf_path.unlink(missing_ok=True)
                    if bucket_labeled is not None:
                        if seen_labeled_global is None:
                            seen_labeled_global = bucket_labeled
                        elif seen_labeled_global != bucket_labeled:
                            raise ValueError(
                                "BC source mixes 6-column unlabeled and 8-column labeled games across buckets."
                            )
                    num_games_total += int(bucket_games)

                    # Rebase just the offset field before the existing first-line sort.
                    entries = np.frombuffer(index, dtype=_UNSORTED_INDEX_DTYPE)
                    entries["idx_bytes"].view(_INDEX_DTYPE)["offset"] += offset
                    uidx_fp.write(index)
                    r_fp.write(packed)
                    rds_hasher.update(packed)
                    offset += len(packed)

            # Canonicalize global sample order by source-file appearance (`first_line`) regardless of hash buckets.
            counts = _SupervisionCounts()

            def _write_canonical_index(chunks: Iterator[bytes]) -> None:
                nonlocal num_rounds_total
                limit = int(self.max_rounds) if self.max_rounds is not None else None
                with tmp_index.open("wb") as idx_fp:
                    for chunk in chunks:
                        if not chunk:
                            continue
                        if limit is not None and num_rounds_total >= limit:
                            break
                        arr = np.frombuffer(chunk, dtype=_UNSORTED_INDEX_DTYPE)
                        if limit is not None:
                            arr = arr[:limit - num_rounds_total]
                        counts.add(arr["idx_bytes"].view(_INDEX_DTYPE))
                        for rec in arr:
                            if num_rounds_total >= MAX_BC_ROUNDS:
                                raise ValueError(
                                    f"BC source exceeds MAX_BC_ROUNDS={MAX_BC_ROUNDS} (uint32 round ID limit)."
                                )
                            idx_b = rec["idx_bytes"].tobytes()
                            rec_sha_b = rec["rec_sha256"].tobytes()
                            idx_fp.write(idx_b)
                            idx_hasher.update(idx_b)
                            ord_hasher.update(struct.pack("<Q", num_rounds_total))
                            ord_hasher.update(rec_sha_b)
                            num_rounds_total += 1

            _external_merge_sorted_runs(
                tmp_unsorted_idx,
                bucket_dir,
                dtype=_UNSORTED_INDEX_DTYPE,
                sort_fields=("first_line",),
                run_records=8192,
                max_fan_in=16,
                run_prefix="canon_idx",
                emit_fn=_write_canonical_index,
            )

            self.num_games = num_games_total
            self.num_rounds = num_rounds_total
            self.rounds_bytes = offset
            self.index_bytes = num_rounds_total * _INDEX_STRUCT.size
            self.rounds_sha256 = rds_hasher.hexdigest()
            self.index_sha256 = idx_hasher.hexdigest()
            self.ordered_sample_sha256 = ord_hasher.hexdigest()

            for key, value in counts.metadata().items():
                setattr(self, key, value)
            meta_obj = {
                "format": "kanachan_bc_round_spool_v5",
                **counts.metadata(),
                "source_files": self.source_file_fingerprints,
                "source_data_sha256": self.source_data_sha256,
                "spool_recipe_sha256": self.spool_recipe_sha256,
                "schema_version": self.schema_version,
                "allow_unlabeled": self.allow_unlabeled,
                "allow_incomplete": self.allow_incomplete,
                "enable_early_shape_hint": self.enable_early_shape_hint,
                "max_rounds": self.max_rounds,
                "num_hash_buckets": self.num_hash_buckets,
                "max_bucket_bytes": self.max_bucket_bytes,
                "num_games": self.num_games,
                "num_rounds": self.num_rounds,
                "index_bytes": self.index_bytes,
                "rounds_bytes": self.rounds_bytes,
                "index_sha256": self.index_sha256,
                "rounds_sha256": self.rounds_sha256,
                "ordered_sample_sha256": self.ordered_sample_sha256,
                "data_sha256": self.data_sha256,
            }
            tmp_meta.write_text(json.dumps(meta_obj, indent=2, sort_keys=True), encoding="utf-8")
            self.close_readers()
            tmp_rounds.replace(self.rounds_path)
            tmp_index.replace(self.index_path)
            tmp_meta.replace(self.meta_path)
        finally:
            if bucket_dir.exists():
                shutil.rmtree(bucket_dir, ignore_errors=True)
            for p in (tmp_rounds, tmp_index, tmp_meta, tmp_unsorted_idx):
                p.unlink(missing_ok=True)

    def create_sampler(
        self,
        *,
        batch_size: int,
        seed: int = 0,
        bucket_mult: int = 8,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
        window_items: int = 16384,
        max_merge_fan_in: int = 16,
        merge_run_batches: int | None = None,
        schedule_dir: Path | None = None,
        shared_schedule_across_ranks: bool | None = None,
    ) -> DiskLengthBucketBatchSampler:
        """Create a bounded-memory external disk-backed batch sampler over ``index.bin``."""
        sdir = Path(schedule_dir) if schedule_dir is not None else (self.cache_dir / "schedules")
        shared_sched = (
            bool(shared_schedule_across_ranks)
            if shared_schedule_across_ranks is not None
            else bool(
                (schedule_dir is not None or self._persistent_cache)
                and world_size > 1
                and dist.is_available()
                and dist.is_initialized()
            )
        )
        return DiskLengthBucketBatchSampler(
            self.index_path,
            self.num_rounds,
            batch_size=batch_size,
            seed=seed,
            bucket_mult=bucket_mult,
            rank=rank,
            world_size=world_size,
            drop_last=drop_last,
            schedule_dir=sdir,
            index_sha256=self.index_sha256,
            ordered_sample_sha256=self.ordered_sample_sha256,
            window_items=window_items,
            max_merge_fan_in=max_merge_fan_in,
            merge_run_batches=merge_run_batches,
            shared_schedule_across_ranks=shared_sched,
        )

    def iter_index_lengths(self, chunk_items: int = 4096) -> Iterator[int]:
        """Stream round_event_len ints directly from disk in bounded chunks."""
        chunk_bytes = max(1, int(chunk_items)) * _INDEX_DTYPE.itemsize
        with self.index_path.open("rb") as fp:
            while True:
                raw = fp.read(chunk_bytes)
                if not raw:
                    break
                arr = np.frombuffer(raw, dtype=_INDEX_DTYPE)
                yield from arr["ev_len"].tolist()

    def _get_thread_readers(self) -> tuple[Any, Any]:
        return _get_or_open_tls_pair(
            self.index_path,
            self.rounds_path,
            handles=self._all_handles,
            lock=self._handles_lock,
            tls_getter=lambda: self._tls,
            is_closed_fn=lambda: self._closed,
            closed_err="SpoolingRoundBCDataSource is closed.",
        )

    def close_thread_readers(self) -> None:
        """Close and unregister only the calling thread's index/rounds file handles."""
        _close_current_thread_pair(self._all_handles, self._handles_lock, self._tls)

    def close_readers(self) -> None:
        with self._handles_lock:
            for pair in list(self._all_handles.values()):
                _close_handle_pair(pair)
            self._all_handles.clear()
            self._tls = threading.local()

    def close(self) -> None:
        self._closed = True
        self.close_readers()
        self._finalizer()

    def __enter__(self) -> SpoolingRoundBCDataSource:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return self.num_rounds

    def get_rounds(self, indices: Sequence[int]) -> list[Any]:
        """Thread-safely seek requested rounds on disk and derive v2_* tensors in one batched CPU call."""
        from kanachan.training.bc.trajectory_v2 import RoundTrajectory

        if not indices:
            return []
        idx_fp, rds_fp = self._get_thread_readers()

        # Lookup index records ordered by round index for sequential seek locality.
        enumerated = []
        for pos, raw_idx in enumerate(indices):
            idx = int(raw_idx)
            if not 0 <= idx < self.num_rounds:
                raise IndexError(f"Round index {idx} out of range [0, {self.num_rounds}).")
            enumerated.append((pos, idx))

        metas: list[tuple[int, int, int, int, int]] = []
        for pos, idx in sorted(enumerated, key=lambda x: x[1]):
            idx_fp.seek(idx * _INDEX_STRUCT.size)
            idx_raw = idx_fp.read(_INDEX_STRUCT.size)
            if len(idx_raw) != _INDEX_STRUCT.size:
                raise EOFError(
                    f"Short read on BC round index idx={idx}: "
                    f"expected {_INDEX_STRUCT.size} bytes, got {len(idx_raw)}."
                )
            off, blen, ev_len, obs_total, _, _, _ = _INDEX_STRUCT.unpack(idx_raw)
            metas.append((pos, off, blen, ev_len, obs_total))

        raw_by_pos: list[dict[str, Any] | None] = [None] * len(indices)
        for pos, off, blen, ev_len, obs_total in sorted(metas, key=lambda x: x[1]):
            rds_fp.seek(off)
            payload = rds_fp.read(blen)
            if len(payload) != blen:
                raise EOFError(
                    f"Short read on BC round payload at offset={off}: "
                    f"expected {blen} bytes, got {len(payload)}."
                )
            raw_by_pos[pos] = _unpack_round_record(payload, obs_total, ev_len)
        raw_recs: list[dict[str, Any]] = [r for r in raw_by_pos if r is not None]

        sp_cat = torch.cat([r["sp_t"] for r in raw_recs], dim=0)
        nu_cat = torch.cat([r["nu_t"] for r in raw_recs], dim=0)
        pr_cat = torch.cat([r["pr_t"] for r in raw_recs], dim=0)
        ca_cat = torch.cat([r["ca_t"] for r in raw_recs], dim=0)
        feats = derive_structured_v2_batch(
            sp_cat,
            nu_cat,
            pr_cat,
            ca_cat,
            enable_early_shape_hint=self.enable_early_shape_hint,
            reward_weights=self.reward_weights,
            include_room_level=False,
        )

        out: list[RoundTrajectory] = []
        step_cursor = 0
        for rec in raw_recs:
            t_steps = rec["num_steps"]
            sl = slice(step_cursor, step_cursor + t_steps)
            step_cursor += t_steps
            ev_len = int(rec["round_event_len"])
            r_events = feats["v2_events"][step_cursor - 1, :ev_len].clone()
            rk_val = int(rec["final_rank"])
            rk_t = (
                torch.full((t_steps,), rk_val, dtype=torch.long) if rk_val >= 0 else None
            )
            out.append(
                RoundTrajectory(
                    round_events=r_events,
                    round_event_len=ev_len,
                    decision_event_len=feats["v2_event_len"][sl].to(torch.int32),
                    v2_tile_feats=feats["v2_tile_feats"][sl],
                    v2_global_feats=feats["v2_global_feats"][sl],
                    v2_player_feats=feats["v2_player_feats"][sl],
                    v2_cand_ids=feats["v2_cand_ids"][sl],
                    v2_cand_mask=feats["v2_cand_mask"][sl],
                    v2_cand_mode=feats["v2_cand_mode"][sl],
                    v2_cand_dyn=feats["v2_cand_dyn"][sl],
                    candidates=rec["ca_t"],
                    action_idx=rec["act_t"],
                    final_rank=rk_t,
                    observer_total_steps=int(rec["observer_total_steps"]),
                    uuid=str(rec["uuid"]),
                    observer_seat=int(rec["observer_seat"]),
                    observer_grade=int(rec["sp_t"][0, 2 + rec["observer_seat"]]) - 7 - 16 * rec["observer_seat"],
                    override_limits=rec["override_limits"],
                )
            )
        return out

    def get_round(self, idx: int) -> Any:
        return self.get_rounds([idx])[0]

    def __getitem__(self, idx: int) -> Any:
        return self.get_round(idx)


class BoundedRoundPrefetcher:
    """Bounded CPU background prefetch/collation queue streaming lazily in strict cursor order."""

    def __init__(
        self,
        source: SpoolingRoundBCDataSource | Sequence[Any],
        indexed_batches: Iterable[tuple[int, list[int], float]],
        *,
        max_prefetch: int = 4,
        suit_perm_seed: int | None = None,
        epoch: int = 0,
        rank: int | None = None,
        num_workers: int = 1,
        sampler: Any | None = None,
    ) -> None:
        from kanachan.training.bc.trajectory_v2 import collate_round_batch

        if max_prefetch < 1:
            raise ValueError("max_prefetch must be >= 1.")
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1.")
        if sampler is None:
            gi_frame = getattr(indexed_batches, "gi_frame", None)
            if gi_frame is not None:
                cand = gi_frame.f_locals.get("self")
                if cand is not None and hasattr(cand, "close_thread_readers"):
                    sampler = cand
        self._source = source
        self._sampler = sampler
        self._indexed_batches = indexed_batches
        self._collate = collate_round_batch
        self._suit_perm_seed = suit_perm_seed
        self._epoch = int(epoch)
        self._rank = (
            int(rank)
            if rank is not None
            else (int(getattr(sampler, "rank", 0)) if sampler is not None else 0)
        )
        self._num_workers = int(num_workers)
        self._max_prefetch = int(max_prefetch)
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self._max_prefetch)
        self._stop = threading.Event()
        self._error_lock = threading.Lock()
        self._worker_error: BaseException | None = None
        self._error_raised: bool = False
        self._exhausted: bool = False
        self._closed: bool = False
        self._thread = threading.Thread(target=self._run, name="bc-v2-prefetch", daemon=True)
        self._thread.start()

    def _record_worker_error(self, exc: BaseException) -> None:
        with self._error_lock:
            if self._worker_error is None:
                self._worker_error = exc

    def _release_current_thread_readers(self) -> None:
        for obj in (self._source, self._sampler):
            if obj is not None and hasattr(obj, "close_thread_readers"):
                try:
                    obj.close_thread_readers()
                except Exception:
                    pass

    def _put_respecting_stop(self, item: Any) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _fetch_and_collate(self, cursor_pos: int, idxs: list[int], weight: float) -> tuple[int, dict[str, Tensor]]:
        use_batched = hasattr(self._source, "get_rounds")
        batch_rounds = (
            self._source.get_rounds(idxs)  # type: ignore[union-attr]
            if use_batched
            else [self._source[i] for i in idxs]
        )
        step_gen: torch.Generator | None = None
        if self._suit_perm_seed is not None:
            seed_i = bc_aug_seed_for_cursor(
                int(self._suit_perm_seed), self._rank, self._epoch, int(cursor_pos)
            )
            step_gen = torch.Generator(device="cpu").manual_seed(seed_i)
        batch_cpu = self._collate(
            batch_rounds,
            suit_perm_generator=step_gen,
            batch_weight=weight,
        )
        return int(cursor_pos), batch_cpu

    def _run(self) -> None:
        it: Any = None
        try:
            it = iter(self._indexed_batches)
            if self._num_workers == 1:
                for cursor_pos, idxs, weight in it:
                    if self._stop.is_set():
                        break
                    pos, batch_cpu = self._fetch_and_collate(cursor_pos, idxs, weight)
                    if not self._put_respecting_stop(("ok", pos, batch_cpu)):
                        break
            else:
                from collections import deque
                from concurrent.futures import CancelledError, ThreadPoolExecutor

                max_in_flight = max(self._num_workers, min(self._max_prefetch, self._num_workers * 2))
                in_flight: deque[Any] = deque()
                with ThreadPoolExecutor(max_workers=self._num_workers, thread_name_prefix="bc-v2-w") as pool:
                    try:
                        exhausted = False
                        while not self._stop.is_set():
                            while not exhausted and not self._stop.is_set() and len(in_flight) < max_in_flight:
                                item = next(it, None)
                                if item is None:
                                    exhausted = True
                                    break
                                in_flight.append(pool.submit(self._fetch_and_collate, *item))
                            if not in_flight or self._stop.is_set():
                                break
                            fut = in_flight.popleft()
                            pos, batch_cpu = fut.result()
                            if not self._put_respecting_stop(("ok", pos, batch_cpu)):
                                break
                    except BaseException as exc:  # noqa: BLE001
                        self._record_worker_error(exc)
                        raise
                    finally:
                        pending_futs = list(in_flight)
                        in_flight.clear()
                        for fut in pending_futs:
                            fut.cancel()
                        for fut in pending_futs:
                            if fut.cancelled():
                                continue
                            try:
                                fut.result()
                            except CancelledError as exc:
                                if not fut.cancelled():
                                    self._record_worker_error(exc)
                            except BaseException as exc:  # noqa: BLE001
                                self._record_worker_error(exc)
                        cleanup_barrier = threading.Barrier(self._num_workers)

                        def _cleanup_worker_tls() -> None:
                            try:
                                cleanup_barrier.wait(timeout=5.0)
                            except threading.BrokenBarrierError:
                                pass
                            finally:
                                self._release_current_thread_readers()

                        cleanup_futs = [pool.submit(_cleanup_worker_tls) for _ in range(self._num_workers)]
                        for cf in cleanup_futs:
                            try:
                                cf.result()
                            except BaseException:
                                pass
            if not self._stop.is_set():
                with self._error_lock:
                    err = self._worker_error
                if err is not None:
                    self._put_respecting_stop(("err", err))
                else:
                    self._put_respecting_stop(_SENTINEL)
        except BaseException as exc:  # noqa: BLE001
            self._record_worker_error(exc)
            if not self._stop.is_set():
                self._put_respecting_stop(("err", exc))
        finally:
            if it is not None and hasattr(it, "close"):
                try:
                    it.close()
                except Exception:
                    pass
            self._release_current_thread_readers()

    def _join_worker(self) -> None:
        while self._thread.is_alive():
            while True:
                try:
                    item = self._queue.get_nowait()
                    if isinstance(item, tuple) and item[0] == "err":
                        with self._error_lock:
                            if self._worker_error is None:
                                self._worker_error = item[1]
                except queue.Empty:
                    break
            if threading.current_thread() is self._thread:
                break
            self._thread.join(timeout=0.02)
        if threading.current_thread() is not self._thread:
            self._thread.join()

    def __iter__(self) -> Iterator[tuple[int, dict[str, Tensor]]]:
        while True:
            if self._closed or self._exhausted:
                return
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._closed or (not self._thread.is_alive() and self._queue.empty()):
                    self._join_worker()
                    self._exhausted = True
                    with self._error_lock:
                        err = self._worker_error
                    if err is not None and not self._error_raised:
                        self._error_raised = True
                        raise err
                    return
                continue
            if item is _SENTINEL:
                self._exhausted = True
                self._join_worker()
                with self._error_lock:
                    err = self._worker_error
                if err is not None and not self._error_raised:
                    self._error_raised = True
                    raise err
                return
            tag = item[0]
            if tag == "err":
                err = item[1]
                with self._error_lock:
                    if self._worker_error is None:
                        self._worker_error = err
                self._exhausted = True
                self._stop.set()
                self._join_worker()
                self._error_raised = True
                raise err
            yield int(item[1]), item[2]

    def close(self, *, raise_worker_error: bool = True) -> None:
        self._stop.set()
        self._join_worker()
        while True:
            try:
                item = self._queue.get_nowait()
                if isinstance(item, tuple) and item[0] == "err":
                    with self._error_lock:
                        if self._worker_error is None:
                            self._worker_error = item[1]
            except queue.Empty:
                break
        self._closed = True
        self._exhausted = True
        if raise_worker_error and not self._error_raised:
            with self._error_lock:
                err = self._worker_error
            if err is not None:
                self._error_raised = True
                raise err

    def __enter__(self) -> BoundedRoundPrefetcher:
        return self

    def __exit__(self, exc_type: Any, *_exc: object) -> None:
        self.close(raise_worker_error=(exc_type is None and not self._error_raised))


__all__ = [
    "BoundedRoundPrefetcher",
    "DiskLengthBucketBatchSampler",
    "MAX_BC_ROUNDS",
    "MAX_BC_ROUND_ID",
    "SpoolingRoundBCDataSource",
    "UINT32_MAX",
]
