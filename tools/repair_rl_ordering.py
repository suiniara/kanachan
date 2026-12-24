#!/usr/bin/env python3
"""Audit and repair intra-round temporal ordering in source-v3 RL replay files.

Prior versions of ``bin/annotation/rl/rl.py`` sorted ``sparse[9] - 82``
(remaining wall tiles, which counts DOWN as tiles are drawn) in ascending order,
reversing pairs where an observer skipped a call response and immediately drew a
tile at the same progression length.

This streaming utility inspects or repairs ``.rl.tsv(.gz)`` files game-by-game
without re-running the C++ annotator:
  1. Strictly validates pre-sort trajectory integrity (non-empty input, valid
     UUID/seat, sparse/numeric/progression/candidate ranges & lengths, original
     ``next_*`` continuity, intra-round 10-col vs EOR 12-col round boundaries,
     no cross-round reversals, valid multi-code CSV ``round_summary`` in
     1..7 x [0, 29), valid 10-int EOR / 14-int terminal results, cross-seat
     final-score consistency per UUID, bounded trajectory length, and no
     duplicate ``(uuid, seat)`` terminal trajectories).
  2. Re-sorts decisions chronologically within each round by
     ``(chang, ju, ben, prog_len, -left_tiles, is_own_turn)``.
  3. Rebuilds 10-col intra-round transitions, 12-col end-of-round transitions,
     and the 8-col terminal row while preserving multi-code round summaries and
     results verbatim, writing via a unique exclusive temp file with explicit
     gzip compression and magic-header verification.

Note: After generating a repaired ``.gz`` file, run ``--check-only`` on the
output file as a full decompression/CRC & schema pass before updating the
dataset manifest.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
from typing import Any

MAX_NUM_ACTIVE_SPARSE_FEATURES = 29
NUM_TYPES_OF_SPARSE_FEATURES = 510
NUM_NUMERIC_FEATURES = 6
MAX_LENGTH_OF_PROGRESSION_FEATURES = 109
NUM_TYPES_OF_PROGRESSION_FEATURES = 2165
MAX_NUM_ACTION_CANDIDATES = 32
NUM_TYPES_OF_ACTIONS = 546
MAX_NUM_ROUND_SUMMARY = 7
NUM_TYPES_OF_ROUND_SUMMARY = 29
MAX_ROWS_PER_TRAJECTORY = 4096
_BATCH_ROWS = 2048
_SPARSE_PREFIX_RANGES = (
    (0, 5),
    (5, 7),
    (7, 23),
    (23, 39),
    (39, 55),
    (55, 71),
    (71, 75),
    (75, 78),
    (78, 82),
    (82, 152),
)


@dataclass(frozen=True)
class _DecisionStep:
    uuid: str
    seat: int
    round_key: tuple[int, int, int]
    prog_tokens: tuple[int, ...]
    left_tiles: int
    is_own_turn: int
    sparse_s: str
    numeric_s: str
    prog_s: str
    cands_s: str
    action_s: str
    orig_index: int


def _open_text_read(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


@contextmanager
def _open_text_write(path: Path | None, *, compress: bool, compresslevel: int):
    if path is None:
        yield None
    elif compress:
        # Exclude the random temporary filename and wall clock from the gzip header.
        with (
            path.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=compresslevel) as gz,
            io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as fp,
        ):
            yield fp
    else:
        with path.open("wt", encoding="utf-8", newline="\n") as fp:
            yield fp


def _parse_int_list(raw: str, *, expected_len: int, label: str, loc: str) -> list[int]:
    if not raw.strip():
        raise ValueError(f"Empty {label} at {loc}.")
    toks = raw.split(",")
    if len(toks) != expected_len:
        raise ValueError(f"Expected {expected_len} ints in {label} at {loc}, got {len(toks)}.")
    return [int(x) for x in toks]


def _validate_round_summary(raw: str, *, loc: str) -> None:
    if not raw.strip():
        raise ValueError(f"Empty round summary at {loc}.")
    toks = raw.split(",")
    if not 1 <= len(toks) <= MAX_NUM_ROUND_SUMMARY:
        raise ValueError(
            f"Invalid round summary length ({len(toks)}, expected 1..{MAX_NUM_ROUND_SUMMARY}) at {loc}: {raw!r}."
        )
    vals = [int(x) for x in toks]
    if any(not 0 <= x < NUM_TYPES_OF_ROUND_SUMMARY for x in vals):
        raise ValueError(
            f"Round summary code out of range [0, {NUM_TYPES_OF_ROUND_SUMMARY}) at {loc}: {raw!r}."
        )


def _parse_step(cols: list[str], *, orig_index: int, loc: str) -> _DecisionStep:
    uuid = cols[0]
    if not uuid.strip():
        raise ValueError(f"Empty UUID at {loc}.")
    sp = list(map(int, cols[1].split(",")))
    nu = list(map(int, cols[2].split(",")))
    pr = tuple(map(int, cols[3].split(",")))
    ca = list(map(int, cols[4].split(",")))
    if not (10 <= len(sp) <= MAX_NUM_ACTIVE_SPARSE_FEATURES):
        raise ValueError(
            f"Invalid sparse length {len(sp)} (expected 10..{MAX_NUM_ACTIVE_SPARSE_FEATURES}) at {loc}."
        )
    if any(not 0 <= x < NUM_TYPES_OF_SPARSE_FEATURES for x in sp):
        raise ValueError(f"Sparse feature token out of range at {loc}.")
    for pos, (lo, hi) in enumerate(_SPARSE_PREFIX_RANGES):
        if not lo <= sp[pos] < hi:
            raise ValueError(
                f"Invalid sparse prefix at position {pos} ({sp[pos]}, expected [{lo}, {hi})) at {loc}."
            )
    if len(nu) != NUM_NUMERIC_FEATURES:
        raise ValueError(f"Expected {NUM_NUMERIC_FEATURES} numeric features at {loc}, got {len(nu)}.")
    if not (1 <= len(pr) <= MAX_LENGTH_OF_PROGRESSION_FEATURES):
        raise ValueError(
            f"Invalid progression length {len(pr)} (expected 1..{MAX_LENGTH_OF_PROGRESSION_FEATURES}) at {loc}."
        )
    if pr[0] != 0:
        raise ValueError(f"Progression missing BOS=0 at {loc}.")
    if any(not 0 <= x < NUM_TYPES_OF_PROGRESSION_FEATURES for x in pr):
        raise ValueError(f"Progression token out of range at {loc}.")
    if not (1 <= len(ca) <= 30):
        raise ValueError(
            f"Invalid candidate count {len(ca)} (expected 1..30) at {loc}."
        )
    if any(not 0 <= x < NUM_TYPES_OF_ACTIONS for x in ca):
        raise ValueError(f"Action candidate out of range at {loc}.")
    if any(ca[i] >= ca[i + 1] for i in range(len(ca) - 1)):
        raise ValueError(f"Action candidates must be strictly ascending and unique at {loc}.")

    seat = sp[6] - 71
    chang = sp[7] - 75
    ju = sp[8] - 78
    left_tiles = sp[9] - 82
    ben = nu[0]
    liq = nu[1]
    if not (
        0 <= seat < 4
        and 0 <= chang < 3
        and 0 <= ju < 4
        and 0 <= left_tiles <= 69
        and 0 <= ben < 255
        and 0 <= liq < 255
    ):
        raise ValueError(
            f"Header out of range at {loc}: seat={seat}, round=({chang},{ju},{ben}), liq={liq}, left={left_tiles}."
        )
    if any(abs(s) > 1_000_000 for s in nu[2:6]):
        raise ValueError(f"Numeric score out of bounds at {loc}: {nu[2:6]}.")
    act = int(cols[5])
    if not 0 <= act < len(ca):
        raise ValueError(f"Illegal action index {act} (len={len(ca)}) at {loc}.")
    is_own_turn = int(ca[0] < 221)  # Already validated as nonnegative and strictly ascending.
    return _DecisionStep(
        uuid=uuid,
        seat=seat,
        round_key=(chang, ju, ben),
        prog_tokens=pr,
        left_tiles=left_tiles,
        is_own_turn=is_own_turn,
        sparse_s=cols[1],
        numeric_s=cols[2],
        prog_s=cols[3],
        cands_s=cols[4],
        action_s=cols[5],
        orig_index=orig_index,
    )


def _sort_key(step: _DecisionStep) -> tuple[int, int, int, int, int, int]:
    return (
        step.round_key[0],
        step.round_key[1],
        step.round_key[2],
        len(step.prog_tokens),
        -step.left_tiles,
        step.is_own_turn,
    )


def _validate_sorted_steps(steps: list[_DecisionStep], *, ctx: str) -> None:
    for idx in range(1, len(steps)):
        prev = steps[idx - 1]
        cur = steps[idx]
        if cur.uuid != prev.uuid or cur.seat != prev.seat:
            raise ValueError(f"{ctx}: Trajectory crossed uuid/seat boundary.")
        if cur.round_key < prev.round_key:
            raise ValueError(f"{ctx}: Round key moved backwards: {prev.round_key} -> {cur.round_key}.")
        if cur.round_key == prev.round_key:
            if len(cur.prog_tokens) < len(prev.prog_tokens) or cur.prog_tokens[: len(prev.prog_tokens)] != prev.prog_tokens:
                raise ValueError(f"{ctx}: Non-prefix progression within round {cur.round_key}.")
            if cur.left_tiles > prev.left_tiles:
                raise ValueError(
                    f"{ctx}: Remaining wall tiles increased ({prev.left_tiles} -> {cur.left_tiles})."
                )
            if len(cur.prog_tokens) == len(prev.prog_tokens):
                if cur.left_tiles == prev.left_tiles and cur.is_own_turn <= prev.is_own_turn:
                    raise ValueError(
                        f"{ctx}: Duplicate/ambiguous decision at identical progression and left_tiles."
                    )


def _repair_rl_game_lines_with_meta(
    raw_lines: list[str],
    *,
    ctx: str = "game",
) -> tuple[list[str], int, str, int, tuple[int, int, int, int]]:
    """Strictly validate and repair one contiguous observer RL trajectory."""
    if not raw_lines:
        raise ValueError(f"{ctx}: Empty RL trajectory.")

    parsed_cols: list[list[str]] = []
    steps: list[_DecisionStep] = []
    round_meta: dict[tuple[int, int, int], tuple[str, str]] = {}
    final_round_summary: str | None = None
    final_game_results: str | None = None
    final_scores: tuple[int, int, int, int] | None = None

    for i, raw in enumerate(raw_lines):
        cols = raw.rstrip("\r\n").split("\t")
        if len(cols) not in (8, 10, 12):
            raise ValueError(f"{ctx}[{i}]: Expected 8, 10, or 12 columns, got {len(cols)}.")
        step = _parse_step(cols, orig_index=i, loc=f"{ctx}[{i}]")
        if steps and (step.uuid != steps[0].uuid or step.seat != steps[0].seat):
            raise ValueError(
                f"{ctx}[{i}]: Trajectory crossed uuid/seat boundary "
                f"({steps[0].uuid!r}, {steps[0].seat}) -> ({step.uuid!r}, {step.seat})."
            )
        parsed_cols.append(cols)
        steps.append(step)

    n = len(steps)
    # Pre-sort strict validation: verify original next_* continuity, round boundaries,
    # absence of cross-round reversals, multi-code round_summary, and EOR/terminal schemas.
    for i in range(n):
        cols = parsed_cols[i]
        st = steps[i]
        if i + 1 < n:
            nxt_cols = parsed_cols[i + 1]
            nxt = steps[i + 1]
            if len(cols) == 8:
                raise ValueError(f"{ctx}[{i}]: Unexpected 8-column terminal row before end of trajectory.")
            if cols[6:10] != nxt_cols[1:5]:
                raise ValueError(
                    f"{ctx}[{i}]: Original next_* state columns do not match row {i + 1} state columns."
                )
            if nxt.round_key < st.round_key:
                raise ValueError(
                    f"{ctx}[{i}]: Cross-round reversal ({st.round_key} -> {nxt.round_key}) "
                    "is outside the scope of intra-round ordering repair."
                )
            if nxt.round_key == st.round_key:
                if len(cols) != 10:
                    raise ValueError(
                        f"{ctx}[{i}]: Unexpected {len(cols)}-column EOR row within unchanged round {st.round_key}."
                    )
            else:
                if len(cols) != 12:
                    raise ValueError(
                        f"{ctx}[{i}]: Round changed ({st.round_key} -> {nxt.round_key}) "
                        f"without a 12-column EOR row (got {len(cols)} columns)."
                    )
                _validate_round_summary(cols[10], loc=f"{ctx}[{i}]")
                rr_vals = _parse_int_list(cols[11], expected_len=10, label="EOR results", loc=f"{ctx}[{i}]")
                if any(abs(s) > 1_000_000 for s in rr_vals[0:4] + rr_vals[6:10]):
                    raise ValueError(f"{ctx}[{i}]: EOR result score out of bounds: {rr_vals}.")
                if st.round_key in round_meta and round_meta[st.round_key] != (cols[10], cols[11]):
                    raise ValueError(f"{ctx}: Conflicting EOR metadata for round {st.round_key}.")
                round_meta[st.round_key] = (cols[10], cols[11])
        else:
            if len(cols) != 8:
                raise ValueError(f"{ctx}[{i}]: Final row must have 8 columns, got {len(cols)}.")
            _validate_round_summary(cols[6], loc=f"{ctx}[{i}]")
            eog_vals = _parse_int_list(cols[7], expected_len=14, label="terminal results", loc=f"{ctx}[{i}]")
            if any(abs(s) > 1_000_000 for s in eog_vals[0:4] + eog_vals[6:14]):
                raise ValueError(f"{ctx}[{i}]: Terminal result score out of bounds: {eog_vals}.")
            final_round_summary = cols[6]
            final_game_results = cols[7]
            final_scores = (eog_vals[10], eog_vals[11], eog_vals[12], eog_vals[13])
            if st.round_key in round_meta:
                raise ValueError(
                    f"{ctx}[{i}]: Final round {st.round_key} already closed by an earlier EOR row."
                )

    assert final_round_summary is not None and final_game_results is not None and final_scores is not None

    reordered_pairs = 0
    for i in range(1, n):
        if _sort_key(steps[i]) < _sort_key(steps[i - 1]):
            reordered_pairs += 1

    sorted_steps = sorted(steps, key=_sort_key)
    _validate_sorted_steps(sorted_steps, ctx=ctx)
    if sorted_steps[-1].round_key != steps[-1].round_key:
        raise AssertionError(
            f"{ctx}: Final round key changed after intra-round sort "
            f"({steps[-1].round_key} -> {sorted_steps[-1].round_key})."
        )

    out_lines: list[str] = []
    for i, st in enumerate(sorted_steps):
        if i + 1 < n:
            nxt = sorted_steps[i + 1]
            if st.round_key != nxt.round_key:
                if st.round_key not in round_meta:
                    raise ValueError(f"{ctx}: Missing EOR summary/result for round {st.round_key}.")
                rs, rr = round_meta[st.round_key]
                out_lines.append(
                    "\t".join(
                        [
                            st.uuid,
                            st.sparse_s,
                            st.numeric_s,
                            st.prog_s,
                            st.cands_s,
                            st.action_s,
                            nxt.sparse_s,
                            nxt.numeric_s,
                            nxt.prog_s,
                            nxt.cands_s,
                            rs,
                            rr,
                        ]
                    )
                    + "\n"
                )
            else:
                out_lines.append(
                    "\t".join(
                        [
                            st.uuid,
                            st.sparse_s,
                            st.numeric_s,
                            st.prog_s,
                            st.cands_s,
                            st.action_s,
                            nxt.sparse_s,
                            nxt.numeric_s,
                            nxt.prog_s,
                            nxt.cands_s,
                        ]
                    )
                    + "\n"
                )
        else:
            out_lines.append(
                "\t".join(
                    [
                        st.uuid,
                        st.sparse_s,
                        st.numeric_s,
                        st.prog_s,
                        st.cands_s,
                        st.action_s,
                        final_round_summary,
                        final_game_results,
                    ]
                )
                + "\n"
            )
    if len(out_lines) != len(raw_lines):
        raise AssertionError(f"{ctx}: Output row count {len(out_lines)} != input {len(raw_lines)}.")
    return out_lines, reordered_pairs, steps[0].uuid, steps[0].seat, final_scores


def repair_rl_game_lines(raw_lines: list[str], *, ctx: str = "game") -> tuple[list[str], int]:
    """Repair one contiguous observer RL trajectory; return ``(repaired_lines, num_reordered_pairs)``."""
    if not raw_lines:
        return [], 0
    out_lines, reordered_pairs, _, _, _ = _repair_rl_game_lines_with_meta(raw_lines, ctx=ctx)
    return out_lines, reordered_pairs


_Trajectory = tuple[str, list[str]]
_Repaired = tuple[str, int, int, str, int, tuple[int, int, int, int]]


def _iter_trajectories(input_path: Path) -> Iterator[_Trajectory]:
    cur_game: list[str] = []
    trajectory_no = 0
    with _open_text_read(input_path) as in_fp:
        for line_no, line in enumerate(in_fp, start=1):
            if line == "\n":
                raise ValueError(f"Blank line at {input_path}:{line_no}.")
            n_tabs = line.count("\t")
            if n_tabs not in (7, 9, 11):
                raise ValueError(
                    f"Expected 8, 10, or 12 columns at {input_path}:{line_no}, got {n_tabs + 1}."
                )
            cur_game.append(line)
            if len(cur_game) > MAX_ROWS_PER_TRAJECTORY:
                raise ValueError(
                    f"Observer trajectory exceeded {MAX_ROWS_PER_TRAJECTORY} rows without an "
                    f"8-column terminal row at {input_path}:{line_no}."
                )
            if n_tabs == 7:
                yield f"{input_path}:traj#{trajectory_no}", cur_game
                trajectory_no += 1
                cur_game = []
    if cur_game:
        raise ValueError(f"Incomplete RL trajectory at EOF of {input_path} ({len(cur_game)} trailing lines).")


def _repair_trajectory(trajectory: _Trajectory, write_output: bool) -> _Repaired:
    ctx, lines = trajectory
    repaired, n_rev, uid, seat, scores = _repair_rl_game_lines_with_meta(lines, ctx=ctx)
    return "".join(repaired) if write_output else "", len(repaired), n_rev, uid, seat, scores


def _repair_batch(batch: list[_Trajectory], write_output: bool) -> list[_Repaired | ValueError]:
    results: list[_Repaired | ValueError] = []
    for trajectory in batch:
        try:
            results.append(_repair_trajectory(trajectory, write_output))
        except ValueError as exc:
            # Let the parent check earlier trajectories for duplicate seats first.
            results.append(exc)
            break
    return results


def _iter_repaired(
    trajectories: Iterator[_Trajectory], *, workers: int, write_output: bool,
) -> Iterator[_Repaired]:
    if workers == 1:
        for trajectory in trajectories:
            yield _repair_trajectory(trajectory, write_output)
        return

    pending: deque[Future[list[_Repaired | ValueError]]] = deque()

    def consume_first() -> Iterator[_Repaired]:
        for result in pending.popleft().result():
            if isinstance(result, ValueError):
                raise result
            yield result

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        try:
            batch: list[_Trajectory] = []
            batch_rows = 0
            read_error = None
            while True:
                try:
                    trajectory = next(trajectories, None)
                except (ValueError, OSError, EOFError) as exc:
                    # Report a read-ahead failure only after validating the preceding rows.
                    read_error = exc
                    break
                if trajectory is None:
                    break
                batch.append(trajectory)
                batch_rows += len(trajectory[1])
                if batch_rows >= _BATCH_ROWS:
                    pending.append(pool.submit(_repair_batch, batch, write_output))
                    batch = []
                    batch_rows = 0
                    if len(pending) >= 2 * workers:
                        yield from consume_first()
            if batch:
                pending.append(pool.submit(_repair_batch, batch, write_output))
            while pending:
                yield from consume_first()
            if read_error is not None:
                raise read_error
        finally:
            for future in pending:
                future.cancel()


def process_rl_file(
    input_path: Path,
    *,
    output_path: Path | None = None,
    workers: int = 1,
    compresslevel: int = 3,
) -> dict[str, Any]:
    """Audit or repair a full `.rl.tsv(.gz)` file in bounded streaming memory."""
    if workers < 1:
        raise ValueError("--workers must be >= 1.")
    if not 1 <= compresslevel <= 9:
        raise ValueError("--compresslevel must be in 1..9.")
    in_resolved = Path(input_path).resolve()
    if output_path is not None:
        out_resolved = Path(output_path).resolve()
        if in_resolved == out_resolved:
            raise ValueError(
                f"Refusing to overwrite input file in place ({input_path}); pass a distinct --output path."
            )

    observer_trajectories = 0
    rows = 0
    affected_trajectories = 0
    reordered_pairs = 0
    # Compact per-UUID state: blake2b_16(uuid) -> (seat_bitmask, final_scores)
    seen_games: dict[bytes, tuple[int, tuple[int, int, int, int]]] = {}
    tmp_path: Path | None = None
    out_compress = bool(output_path is not None and Path(output_path).suffix == ".gz")
    try:
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_str = tempfile.mkstemp(
                dir=str(output_path.parent),
                prefix=f".{output_path.name}.",
                suffix=".tmp",
            )
            os.close(fd)
            tmp_path = Path(tmp_str)

        with (
            _open_text_write(tmp_path, compress=out_compress, compresslevel=compresslevel) as out_fp,
            closing(_iter_trajectories(Path(input_path))) as trajectories,
            closing(_iter_repaired(trajectories, workers=workers, write_output=out_fp is not None)) as results,
        ):
            for repaired, n_rows, n_rev, uid, seat, fscores in results:
                uid_key = hashlib.blake2b(uid.encode("utf-8"), digest_size=16).digest()
                seat_bit = 1 << seat
                prev_entry = seen_games.get(uid_key)
                if prev_entry is None:
                    seen_games[uid_key] = (seat_bit, fscores)
                else:
                    prev_mask, prev_scores = prev_entry
                    if prev_mask & seat_bit:
                        raise ValueError(
                            f"{input_path}: Duplicate terminal trajectory for (uuid={uid!r}, seat={seat})."
                        )
                    if prev_scores != fscores:
                        raise ValueError(
                            f"{input_path}: Conflicting final game scores across seats for uuid={uid!r}: "
                            f"{prev_scores} != {fscores}."
                        )
                    seen_games[uid_key] = (prev_mask | seat_bit, prev_scores)

                observer_trajectories += 1
                rows += n_rows
                if n_rev > 0:
                    affected_trajectories += 1
                    reordered_pairs += n_rev
                if out_fp is not None:
                    out_fp.write(repaired)

        if observer_trajectories == 0 or rows == 0:
            raise ValueError(f"Empty RL input file (0 observer trajectories): {input_path}.")

        if tmp_path is not None:
            assert output_path is not None
            if out_compress:
                with tmp_path.open("rb") as chk_fp:
                    magic = chk_fp.read(2)
                if magic != b"\x1f\x8b":
                    raise RuntimeError(
                        f"Internal error: expected gzip magic header in {tmp_path}, got {magic!r}."
                    )
            tmp_path.replace(output_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    report: dict[str, Any] = {
        "input": str(input_path),
        "output": str(output_path) if output_path is not None else None,
        "observer_trajectories": observer_trajectories,
        "unique_games": len(seen_games),
        "rows": rows,
        "affected_trajectories": affected_trajectories,
        "reordered_pairs": reordered_pairs,
    }
    if output_path is not None:
        h = hashlib.sha256()
        with Path(output_path).open("rb") as fp:
            for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                h.update(chunk)
        report["output_bytes"] = Path(output_path).stat().st_size
        report["output_sha256"] = h.hexdigest()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit/repair reversed intra-round ordering in source-v3 RL files.")
    parser.add_argument("--input", type=Path, required=True, help="Input .rl.tsv or .rl.tsv.gz file.")
    parser.add_argument("--output", type=Path, default=None, help="Output repaired .rl.tsv(.gz) path.")
    parser.add_argument("--check-only", action="store_true", help="Audit only; exit 1 if any reversed ordering is found.")
    parser.add_argument("--workers", type=int, default=1, help="Trajectory validation/repair processes (default 1).")
    parser.add_argument("--compresslevel", type=int, choices=range(1, 10), default=3, help="Gzip level (default 3).")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1.")

    if args.check_only and args.output is not None:
        raise ValueError("--check-only cannot be combined with --output.")
    if not args.check_only and args.output is None:
        raise ValueError("Pass either --check-only or --output <path>.")

    report = process_rl_file(
        args.input, output_path=args.output, workers=args.workers, compresslevel=args.compresslevel,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.check_only and report["reordered_pairs"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
