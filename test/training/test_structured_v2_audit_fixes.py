"""Regression test suite verifying all 23+ fixes from the StructuredDualDecoder V2 audit."""

from __future__ import annotations

import concurrent.futures
import copy
import gzip
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kanachan import _candidate_features
from kanachan.constants import (
    MAX_LENGTH_OF_PROGRESSION_FEATURES,
    MAX_NUM_ACTION_CANDIDATES,
    MAX_NUM_ACTIVE_SPARSE_FEATURES,
    NUM_NUMERIC_FEATURES,
    NUM_TYPES_OF_ACTIONS,
    NUM_TYPES_OF_SPARSE_FEATURES,
)
from kanachan.model_loader import load_model
from kanachan.nn.structured_dual_decoder import (
    DecisionStitchDecoder,
    StructuredActionHead,
    StructuredDualDecoder,
    StructuredKVCache,
    cached_structured_decision,
    structured_v2_schema,
)
from kanachan.nn.structured_iql import JointStructuredIQLModule
from kanachan.nn.decision_decoder import DecisionContext
from kanachan.structured_v2 import (
    CHI_ENCODE_MAP,
    DEFAULT_REWARD_WEIGHTS,
    OFFSETS_136,
    PAD_ACTION_ID,
    PON_ENCODE_MAP,
    STRUCTURED_V2_FEATURE_VERSION,
    derive_structured_v2_batch,
    permute_structured_batch,
)
from kanachan.structured_v2_ref import derive_structured_v2_batch_py
from kanachan.training.bc.streaming_v2 import (
    BoundedRoundPrefetcher,
    SpoolingRoundBCDataSource,
)
from kanachan.training.bc.trajectory_v2 import (
    TrajectoryBCModel,
    collate_round_batch,
    parse_bc_rounds,
    train_trajectory_bc_steps,
)
from kanachan.training.core.bc.data_iterator import DataIterator as CoreBCDataIterator
from kanachan.training.core.bc.prefetch import CandidateFeaturePrefetch
from kanachan.training.core.config.encoder import EncoderConfig, validate as validate_encoder_cfg
from kanachan.training.core.dataset_fingerprint import (
    bc_aug_seed_for_cursor,
    compute_reward_plugin_sha256,
)
from kanachan.training.core.offline_rl.prepared_mc import PreparedMCCache
from kanachan.training.core.offline_rl.streaming_mc import StreamingMCPrefetch
from kanachan.training.core.optimizers import (
    adamw_parameter_groups,
    validate_optimizer_parameter_coverage,
)
from kanachan.training.core.rl.discrete_cql import td_components
from kanachan.training.core.rl.rewards import RoundAndPlacementReward
from kanachan.training.core.test_env import (
    is_cuda_skipped,
    is_distributed_test_enabled,
    is_strict_acceptance,
    require_or_skip_cuda,
    require_or_skip_distributed,
)
from kanachan.training.grp import (
    FrozenGRP,
    FrozenGRPPBRSReward,
    PureStateGRP,
    extract_grp_samples_from_source,
    grp_samples_from_rounds,
    train_pure_state_grp,
)
from kanachan.training.iql.joint_v2 import (
    _ensure_grad_scaler_unscaled_for_ddp_fatal,
    attach_structured_v2_transition_features,
    build_joint_iql_optimizer,
    build_joint_iql_recipe,
    train_joint_iql_batches,
)
from kanachan.training.iql.streaming_v2 import (
    StreamingIQLDataset,
    _apply_suit_perm_transition,
)
from kanachan.training.online.state import cpu_state
from kanachan.training.online.train import SamplingPolicy
import tools.audit_structured_v2 as audit_tool


def _make_sparse(
    *,
    seat: int = 0,
    chang: int = 0,
    ju: int = 0,
    left: int = 60,
    doras: tuple[int, ...] = (1,),
    closed37: dict[int, int] | None = None,
    zimo: int | None = None,
    tonpuusen: bool = False,
    pad: bool = True,
) -> list[int]:
    row = [
        0,
        5 if tonpuusen else 6,
        7,
        23,
        39,
        55,
        71 + seat,
        75 + chang,
        78 + ju,
        82 + left,
    ]
    for slot, d in enumerate(doras):
        row.append(152 + slot * 37 + d)
    used_cnt = [0] * 37
    if closed37:
        for t37 in sorted(closed37):
            for _ in range(closed37[t37]):
                off = used_cnt[t37]
                used_cnt[t37] += 1
                row.append(337 + OFFSETS_136[t37] + off)
    if zimo is not None:
        row.append(473 + zimo)
    assert len(row) <= MAX_NUM_ACTIVE_SPARSE_FEATURES
    if pad:
        row.extend(
            [NUM_TYPES_OF_SPARSE_FEATURES] * (MAX_NUM_ACTIVE_SPARSE_FEATURES - len(row))
        )
    return row


def _pad_prog(events: list[int], width: int = MAX_LENGTH_OF_PROGRESSION_FEATURES) -> list[int]:
    return [0] + events + [2165] * (width - 1 - len(events))


def _pad_cands(cands: list[int]) -> list[int]:
    sc = sorted(cands)
    return sc + [PAD_ACTION_ID] * (MAX_NUM_ACTION_CANDIDATES - len(sc))


def _dahai(seat: int, t37: int, moqie: int = 0, liqi: int = 0) -> int:
    return 5 + 148 * seat + 4 * t37 + 2 * moqie + liqi


def _chi(seat: int, code: int) -> int:
    return 597 + 90 * seat + code


def _pon(seat: int, rel_from: int, code: int) -> int:
    return 957 + 120 * seat + 40 * rel_from + code


def _ankan(seat: int, b34: int) -> int:
    return 1881 + 34 * seat + b34


def _kakan(seat: int, t37: int) -> int:
    return 2017 + 37 * seat + t37


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_windows_gloo_ifname() -> str | None:
    if os.environ.get("GLOO_SOCKET_IFNAME"):
        return os.environ["GLOO_SOCKET_IFNAME"]
    if os.name != "nt":
        return None
    try:
        ip_proc = subprocess.run(
            ["ipconfig"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except Exception:
        return None
    cur_if: str | None = None
    host_ip = socket.gethostbyname(socket.gethostname())
    for line in ip_proc.stdout.splitlines():
        s = line.strip()
        if line and not line[0].isspace() and s.endswith(":"):
            m = re.search(r"(?:adapter|适配器)\s+(.+):$", s, flags=re.IGNORECASE)
            cur_if = m.group(1).strip() if m else s[:-1].strip()
        elif host_ip in s and cur_if:
            return cur_if
    return None


def _ddp_env(rank: int, world_size: int, port: int) -> dict[str, str]:
    env = dict(
        os.environ,
        PYTHONPATH=str(REPO_ROOT),
        TORCHDYNAMO_DISABLE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HYDRA_FULL_ERROR="1",
        PYTHONDONTWRITEBYTECODE="1",
        USE_LIBUV="0",
        KANACHAN_TEST_DISTRIBUTED="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        WORLD_SIZE=str(world_size),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
    )
    ifname = _resolve_windows_gloo_ifname()
    if ifname:
        env["GLOO_SOCKET_IFNAME"] = ifname
    return env


def _make_bc_tonpuusen_lines(
    uuid: str,
    *,
    final_scores: tuple[int, int, int, int] = (32000, 27000, 22000, 19000),
    unlabeled: bool = False,
) -> list[str]:
    assert sum(final_scores) == 100000
    s0 = (25000, 25000, 25000, 25000)

    def _interp(frac: float) -> tuple[int, int, int, int]:
        pts = [25000 + int(round((final_scores[i] - 25000) * frac / 100.0)) * 100 for i in range(4)]
        pts[0] += 100000 - sum(pts)
        return (pts[0], pts[1], pts[2], pts[3])

    post_seqs = [_interp(0.35), _interp(0.65), _interp(0.85), final_scores]
    code_table = [
        [-1, 4, 5, 6],
        [7, -1, 8, 9],
        [10, 11, -1, 12],
        [13, 14, 15, -1],
    ]
    lines: list[str] = []
    cur = s0
    for ju in range(4):
        loser = ju
        winner = (ju + 1) % 4
        rs_code = code_table[winner][loser]
        disc_tok = _dahai(loser, 32, moqie=1, liqi=0)
        post_s = post_seqs[ju]
        delta = tuple(post_s[i] - cur[i] for i in range(4))
        res_common = [*delta, 0, 0, *post_s, *final_scores]
        sp_loser = _make_sparse(seat=loser, chang=0, ju=ju, left=69, doras=(1,), closed37={
            1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1,
        }, zimo=32, tonpuusen=True, pad=False)
        sp_win = _make_sparse(seat=winner, chang=0, ju=ju, left=69, doras=(1,), closed37={
            1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1,
        }, zimo=None, tonpuusen=True, pad=False)
        nu = [0, 0, *cur]
        row0 = [
            uuid,
            ",".join(map(str, sp_loser)),
            ",".join(map(str, nu)),
            "0",
            "4,44,84,130",
            "3",
        ]
        if not unlabeled:
            row0.extend([str(rs_code), ",".join(map(str, res_common))])
        lines.append("\t".join(row0) + "\n")

        rel = (loser - winner) % 4
        ron_act = 543 + (rel - 1)
        row1 = [
            uuid,
            ",".join(map(str, sp_win)),
            ",".join(map(str, nu)),
            f"0,{disc_tok}",
            f"{ron_act}",
            "0",
        ]
        if not unlabeled:
            row1.extend([str(rs_code), ",".join(map(str, res_common))])
        lines.append("\t".join(row1) + "\n")
        cur = post_s
    return lines


def _make_rl_game_lines(*, seat: int = 0, uuid: str = "") -> list[str]:
    scores_list = (
        (25000, 25000, 25000, 25000),
        (28000, 24000, 24000, 24000),
        (32000, 26000, 22000, 20000),
    )
    closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
    sp0 = _make_sparse(seat=seat, chang=0, ju=0, left=60, doras=(1,), closed37=closed, zimo=32, tonpuusen=True, pad=False)
    nu0 = [0, 0, *scores_list[0]]
    sp1 = _make_sparse(seat=seat, chang=0, ju=0, left=56, doras=(1,), closed37=closed, zimo=32, tonpuusen=True, pad=False)
    nu1 = [0, 0, *scores_list[0]]
    sp2 = _make_sparse(seat=seat, chang=0, ju=1, left=62, doras=(1,), closed37=closed, zimo=32, tonpuusen=True, pad=False)
    nu2 = [0, 0, *scores_list[1]]
    d0 = [scores_list[1][i] - scores_list[0][i] for i in range(4)]
    res_eor = [*d0, 0, 0, *scores_list[1]]
    d1 = [scores_list[2][i] - scores_list[1][i] for i in range(4)]
    res_eog = [*d1, 0, 0, *scores_list[2], *scores_list[2]]
    return [
        "\t".join([
            uuid,
            ",".join(map(str, sp0)),
            ",".join(map(str, nu0)),
            "0",
            "4,44,84,130",
            "0",
            ",".join(map(str, sp1)),
            ",".join(map(str, nu1)),
            f"0,{5 + seat * 148}",
            "4,44,84,130",
        ]) + "\n",
        "\t".join([
            uuid,
            ",".join(map(str, sp1)),
            ",".join(map(str, nu1)),
            f"0,{5 + seat * 148}",
            "4,44,84,130",
            "1",
            ",".join(map(str, sp2)),
            ",".join(map(str, nu2)),
            "0",
            "4,44,84,130",
            "5",
            ",".join(map(str, res_eor)),
        ]) + "\n",
        "\t".join([
            uuid,
            ",".join(map(str, sp2)),
            ",".join(map(str, nu2)),
            "0",
            "4,44,84,130",
            "2",
            "5",
            ",".join(map(str, res_eog)),
        ]) + "\n",
    ]


class AuditFixesRegressionTests(unittest.TestCase):
    def test_spawned_bc_spool_parity_and_cleanup(self):
        import kanachan.training.bc.streaming_v2 as spool

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(spool, "_SPOOL_MP_MIN_BYTES", 0):
            root = Path(tmp)
            src = root / "train.bc.tsv"
            games = [_make_bc_tonpuusen_lines(f"game-{i}") for i in range(8)]
            rows = [line for step in zip(*games, strict=True) for line in step]
            src.write_text("".join(rows), encoding="utf-8")
            # Split evenly so each leaf fits individually but both exceed a single worker's budget.
            limit = 3 * src.stat().st_size // 4
            layout = dict(num_hash_buckets=2, max_bucket_bytes=limit)
            submit = spool.ProcessPoolExecutor.submit
            submitted = []

            def track_submit(executor, fn, path):
                self.assertTrue(limit / 2 < path.stat().st_size <= limit)
                if submitted:
                    # Check admission order without relying on worker startup timing.
                    submitted[0].result.assert_not_called()
                future = mock.Mock(wraps=submit(executor, fn, path))
                submitted.append(future)
                return future

            with (
                mock.patch.object(spool, "_uuid_bucket", lambda uuid, num_buckets, **kw: int(uuid[-1]) % num_buckets),
                mock.patch.object(spool.ProcessPoolExecutor, "submit", track_submit),
                mock.patch.object(spool, "ProcessPoolExecutor", wraps=spool.ProcessPoolExecutor) as pool,
                SpoolingRoundBCDataSource(src, spool_workers=1, **layout) as serial,
                SpoolingRoundBCDataSource(src, spool_workers=2, **layout) as parallel,
            ):
                pool.assert_called_once()
                self.assertEqual(len(submitted), 2)
                self.assertEqual(pool.call_args.kwargs["mp_context"].get_start_method(), "spawn")
                self.assertEqual(serial.data_sha256, parallel.data_sha256)
                self.assertEqual(serial.ordered_sample_sha256, parallel.ordered_sample_sha256)
                for name in ("rounds.bin", "index.bin", "meta.json"):
                    self.assertEqual((serial.cache_dir / name).read_bytes(), (parallel.cache_dir / name).read_bytes())
                self.assertEqual([r.uuid for r in parallel.get_rounds(range(8))], [f"game-{i}" for i in range(8)])

            src.write_text("game-0\tbroken\n" + "".join(rows[1:]), encoding="utf-8")
            cache = root / "failed"
            with self.assertRaisesRegex(ValueError, "line 1 .*Expected 8 columns"):
                SpoolingRoundBCDataSource(src, cache_dir=cache, num_hash_buckets=4, spool_workers=2)
            self.assertEqual(list(cache.iterdir()), [])

    def test_rl_repair_workers_and_compression(self):
        from tools import repair_rl_ordering as repair

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(repair, "_BATCH_ROWS", 3):
            src = Path(tmp) / "train.rl.tsv"
            dst = Path(tmp) / "fixed.rl.tsv.gz"
            # Reverse the two decisions at equal progression length, retaining next_* continuity.
            draw = "2,5,7,23,39,55,71,75,78,133\t0,0,25000,25000,25000,25000\t0,453\t4,44"
            skip = "2,5,7,23,39,55,71,75,78,134\t0,0,25000,25000,25000,25000\t0,453\t221,222"
            rev = f"rev\t{draw}\t0\t{skip}\nrev\t{skip}\t0\t5\t" + ",".join(["0"] * 14) + "\n"
            first = "".join(_make_rl_game_lines(uuid="g"))
            other = "".join(_make_rl_game_lines(uuid="g", seat=1))
            src.write_text(first + rev + other, encoding="utf-8")

            def run(workers: int, *args: str) -> tuple[int, dict[str, Any]]:
                with mock.patch("sys.stdout", new_callable=io.StringIO) as stdout:
                    code = repair.main(["--input", str(src), "--workers", str(workers), *args])
                    return code, json.loads(stdout.getvalue())

            check = run(1, "--check-only")
            self.assertEqual(check, run(2, "--check-only"))
            self.assertEqual((check[0], check[1]["reordered_pairs"]), (1, 1))
            serial = run(1, "--output", str(dst))
            expected = dst.read_bytes()
            self.assertEqual(serial, run(2, "--output", str(dst), "--compresslevel", "3"))
            self.assertEqual(dst.read_bytes(), expected)
            self.assertEqual(repair.process_rl_file(dst)["reordered_pairs"], 0)
            for key in ("rows", "unique_games", "observer_trajectories", "affected_trajectories", "reordered_pairs"):
                self.assertEqual(serial[1][key], check[1][key])

            for bad, message in (
                (first, "Duplicate terminal trajectory"),
                (other.replace("32000,26000,22000,20000", "31000,27000,22000,20000"), "Conflicting final"),
                (rev.replace("221,222", "222,221"), "strictly ascending"),
            ):
                src.write_text(first + bad, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    run(2, "--output", str(dst))
                self.assertEqual(dst.read_bytes(), expected)
                self.assertFalse(list(dst.parent.glob(".*.tmp")))
            with self.assertRaisesRegex(ValueError, "strictly ascending"):
                run(2, "--check-only")
            for level in ("0", "10"):
                with mock.patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
                    run(1, "--check-only", "--compresslevel", level)

    def test_v2_entrypoints_without_num_workers(self):
        from dataclasses import asdict
        from omegaconf import OmegaConf
        from kanachan.training.bc.config import TrajectoryV2Config
        from kanachan.training.bc.train import run_v2_trajectory_bc
        from kanachan.training.core.config.decoder import GlobalActionDecoderConfig
        from kanachan.training.core.config.device import CpuConfig
        from kanachan.training.core.config.encoder import StructuredV2TinyEncoderConfig
        from kanachan.training.core.config.optimizer import AdamWOptimizerConfig
        from kanachan.training.iql.config import JointV2Config
        from kanachan.training.iql.train import run_joint_v2_iql

        def config(cls, path):
            values = asdict(cls(
                device=CpuConfig(), encoder=StructuredV2TinyEncoderConfig(),
                decoder=GlobalActionDecoderConfig(), optimizer=AdamWOptimizerConfig(),
                training_data=path, batch_size=2,
            ))
            del values["num_workers"]
            return OmegaConf.create(values)

        runtime = dict(world_size=1, rank=0, local_rank=0, device=torch.device("cpu"),
                       dtype=torch.float32, amp_dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "train.bc.tsv"
            src.write_text("".join(_make_bc_tonpuusen_lines("game")), encoding="utf-8")
            bc = config(TrajectoryV2Config, src)
            bc.spool_cache_dir = Path(tmp) / "spool"
            bc.prepare_spool_only = True
            bc.validation_data = src
            with self.assertRaisesRegex(ValueError, "overlaps training_data"):
                run_v2_trajectory_bc(bc, **runtime)
            copy_path = Path(tmp) / "validation.bc.tsv"
            copy_path.write_bytes(src.read_bytes())
            bc.validation_data = copy_path
            with self.assertRaisesRegex(ValueError, "identical file contents"):
                run_v2_trajectory_bc(bc, **runtime)
            bc.validation_data = None
            self.assertEqual(run_v2_trajectory_bc(bc, **runtime)["status"], "spool_prepared")
            bc.prepare_spool_only = False
            with (
                mock.patch("kanachan.training.bc.train.HydraConfig.get") as hydra,
                mock.patch("kanachan.training.bc.train.SummaryWriter"),
                mock.patch("kanachan.training.bc.trajectory_v2.train_trajectory_bc_steps", side_effect=StopIteration) as train,
            ):
                hydra.return_value.runtime.output_dir = tmp
                with self.assertRaises(StopIteration):
                    run_v2_trajectory_bc(bc, **runtime)
                self.assertEqual(train.call_args.kwargs["prefetch_workers"], 1)

            iql = config(JointV2Config, Path(tmp) / "train.rl.tsv")
            iql.allow_from_scratch = True
            with mock.patch("kanachan.training.iql.streaming_v2.StreamingIQLDataset", side_effect=StopIteration) as data:
                with self.assertRaises(StopIteration):
                    run_joint_v2_iql(iql, **runtime)
                data.assert_called_once()
                iql.num_workers = 2
                with self.assertRaisesRegex(ValueError, "num_workers <= 1"):
                    run_joint_v2_iql(iql, **runtime)

    def test_harvest_bc_games_across_shard_sizes(self):
        from kanachan.training.core.test_env import harvest_bc_games

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.bc.tsv.gz"
            for size in (10, 64):
                with gzip.open(path, "wt", encoding="utf-8") as fp:
                    for i in range(615):
                        for game in range(size):
                            fp.write(f"g{game}\t{i}\n")
                    fp.write("tail\t0\n" * 6_000)
                games = harvest_bc_games(path, max_games=2)
                self.assertEqual(games, [[f"g{g}\t{i}\n" for i in range(615)] for g in range(2)])

    # ------------------------------------------------------------------
    # 1. C++ memory safety, type validation, bounds & B == 0
    # ------------------------------------------------------------------
    def test_01_cpp_safety_types_bounds_and_zero_batch(self):
        closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
        sp = np.asarray([_make_sparse(closed37=closed, zimo=32)], dtype=np.int32)
        nu = np.asarray([[0, 0, 25000, 25000, 25000, 25000]], dtype=np.int32)
        pr = np.asarray([_pad_prog([])], dtype=np.int32)
        ca = np.asarray([_pad_cands([4, 44, 84, 130])], dtype=np.int32)

        for bad_sp in (
            sp.astype(np.float32),
            sp.astype(np.uint32),
            sp.astype(">i4"),
            sp[0],
        ):
            with self.assertRaises(ValueError):
                _candidate_features.encode_structured_v2_batch(
                    bad_sp, nu, pr, ca, False, (1.5, 0.5, -0.5, -1.5)
                )

        # B == 0 works with both int32 and int64 tensors
        for dt in (torch.int32, torch.int64):
            empty_out = derive_structured_v2_batch(
                torch.empty((0, MAX_NUM_ACTIVE_SPARSE_FEATURES), dtype=dt),
                torch.empty((0, NUM_NUMERIC_FEATURES), dtype=dt),
                torch.empty((0, MAX_LENGTH_OF_PROGRESSION_FEATURES), dtype=dt),
                torch.empty((0, MAX_NUM_ACTION_CANDIDATES), dtype=dt),
            )
            self.assertEqual(empty_out["v2_tile_feats"].shape, (0, 34, 70))
            self.assertEqual(empty_out["v2_events"].shape[0], 0)

        # eval_mjsoul_hand invalid arguments raise ValueError (never SystemError)
        valid_c34 = [1, 1, 1, 0, 0, 0, 0, 0, 0] + [1, 1, 1, 0, 0, 0, 0, 0, 0] + [1, 1, 1, 0, 0, 0, 0, 0, 0] + [3, 2, 0, 0, 0, 0, 0]
        for bad_c34, bad_melds, win_t in (
            ([0] * 10, [], 0),
            ([-1] + [0] * 33, [], 0),
            ([5] + [0] * 33, [], 0),
            ([4, 4, 4, 3] + [0] * 30, [], 0),
            (valid_c34, [], 200),
            (valid_c34, [(9, [0, 0, 0], 1)], 0),
            (valid_c34, [(1, [0, 0, 99], 1)], 0),
        ):
            with self.assertRaises(ValueError):
                _candidate_features.eval_mjsoul_hand(bad_c34, bad_melds, win_t, 0, 0, 0)

        # eval_win_settlement invalid arguments raise ValueError
        for han, fu, is_tsumo, winner, loser, pre_s in (
            (-1, 30, 1, 0, -1, [25000, 25000, 25000, 25000]),
            (3, 30, 1, 10, -1, [25000, 25000, 25000, 25000]),
            (3, 30, 0, 1, 1, [25000, 25000, 25000, 25000]),
            (3, 30, 1, 0, -1, [25000, 25000]),
            (3, 30, 1, 0, -1, [1 << 40, 25000, 25000, 25000]),
        ):
            with self.assertRaises(ValueError):
                _candidate_features.eval_win_settlement(
                    han, fu, 0, is_tsumo, winner, loser, 0, 0, 0, 0, 1, pre_s
                )

        # Mixing OWN_ACT + RON candidates rejected
        with self.assertRaises(ValueError):
            derive_structured_v2_batch(
                torch.from_numpy(sp),
                torch.from_numpy(nu),
                torch.from_numpy(pr),
                torch.tensor([_pad_cands([4, 543])], dtype=torch.int32),
            )

    # ------------------------------------------------------------------
    # 2. C++ vs Python rules: Chankan+Ippatsu, ANKAN, open shanten, Kazoe, padding
    # ------------------------------------------------------------------
    def test_02_cpp_rules_chankan_ankan_shanten_kazoe_and_padding(self):
        # A. Chankan + Ippatsu under KAKAN_RESP
        closed_chankan = {1: 1, 2: 1, 3: 1, 14: 1, 16: 1, 21: 1, 22: 1, 23: 1, 27: 1, 28: 1, 29: 1, 31: 2}
        sp_ck = _make_sparse(seat=0, left=45, doras=(32,), closed37=closed_chankan, zimo=None, tonpuusen=True)
        nu_ck = [0, 1, 24000, 25000, 25000, 25000]
        pon_5p = PON_ENCODE_MAP[(10, 15, 15)]
        prog_ck = _pad_prog([
            _pon(1, 2, pon_5p),
            _dahai(0, 33, moqie=0, liqi=1),
            _kakan(1, 15),
        ])
        ca_ck = _pad_cands([221, 543])  # SKIP or RON on seat 1 kakan 5p
        cpp_ck = derive_structured_v2_batch(
            torch.tensor([sp_ck], dtype=torch.int32),
            torch.tensor([nu_ck], dtype=torch.int32),
            torch.tensor([prog_ck], dtype=torch.int32),
            torch.tensor([ca_ck], dtype=torch.int32),
            enable_early_shape_hint=True,
        )
        py_ck = derive_structured_v2_batch_py(
            np.asarray([sp_ck], dtype=np.int32),
            np.asarray([nu_ck], dtype=np.int32),
            np.asarray([prog_ck], dtype=np.int32),
            np.asarray([ca_ck], dtype=np.int32),
            enable_early_shape_hint=True,
        )
        self.assertEqual(float(cpp_ck["v2_player_feats"][0, 0, 16].item()), 1.0)
        for k in ("v2_tile_feats", "v2_events", "v2_event_len", "v2_global_feats", "v2_player_feats", "v2_cand_ids", "v2_cand_mask", "v2_cand_mode", "v2_cand_dyn"):
            np.testing.assert_allclose(cpp_ck[k].numpy(), py_ck[k], atol=1e-5, rtol=1e-5)

        # B. Non-Kokushi ANKAN does NOT mark furiten/full_suji, whereas Kokushi ANKAN does
        closed_std = {2: 1, 3: 1, 11: 3, 12: 3, 21: 3, 31: 2}
        sp_std = _make_sparse(seat=0, left=42, doras=(32,), closed37=closed_std, zimo=None, tonpuusen=True)
        prog_ak = _pad_prog([_dahai(0, 33, moqie=0, liqi=1), _ankan(1, 0)])
        ca_skip = _pad_cands([221])
        cpp_ak = derive_structured_v2_batch(
            torch.tensor([sp_std], dtype=torch.int32),
            torch.tensor([nu_ck], dtype=torch.int32),
            torch.tensor([prog_ak], dtype=torch.int32),
            torch.tensor([ca_skip], dtype=torch.int32),
        )
        py_ak = derive_structured_v2_batch_py(
            np.asarray([sp_std], dtype=np.int32),
            np.asarray([nu_ck], dtype=np.int32),
            np.asarray([prog_ak], dtype=np.int32),
            np.asarray([ca_skip], dtype=np.int32),
        )
        self.assertEqual(float(cpp_ak["v2_global_feats"][0, 19].item()), 0.0)
        self.assertEqual(float(cpp_ak["v2_tile_feats"][0, 0, 19 + 10].item()), 0.0)
        for k in ("v2_tile_feats", "v2_global_feats", "v2_player_feats", "v2_cand_dyn"):
            np.testing.assert_allclose(cpp_ak[k].numpy(), py_ak[k], atol=1e-5, rtol=1e-5)

        # Kokushi waiting on 1m encountering opponent ANKAN on 1m -> furiten in C++ & Py ref
        closed_kok = {9: 2, 11: 1, 19: 1, 21: 1, 29: 1, 30: 1, 31: 1, 32: 1, 33: 1, 34: 1, 35: 1, 36: 1}
        sp_kok = _make_sparse(seat=0, left=40, doras=(12,), closed37=closed_kok, zimo=36, tonpuusen=True)
        prog_kok = _pad_prog([_ankan(1, 0), _dahai(2, 33), _dahai(3, 33)])
        ca_kok = _pad_cands([144])  # discard 36 (moqie=0, riichi=0)
        cpp_kok = derive_structured_v2_batch(
            torch.tensor([sp_kok], dtype=torch.int32),
            torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
            torch.tensor([prog_kok], dtype=torch.int32),
            torch.tensor([ca_kok], dtype=torch.int32),
        )
        py_kok = derive_structured_v2_batch_py(
            np.asarray([sp_kok], dtype=np.int32),
            np.asarray([[0, 0, 25000, 25000, 25000, 25000]], dtype=np.int32),
            np.asarray([prog_kok], dtype=np.int32),
            np.asarray([ca_kok], dtype=np.int32),
        )
        for k in ("v2_tile_feats", "v2_global_feats", "v2_cand_dyn"):
            np.testing.assert_allclose(cpp_kok[k].numpy(), py_kok[k], atol=1e-5, rtol=1e-5)

        # C. Open meld + orphan tiles shanten / cand_dyn parity
        closed_open = {9: 1, 11: 1, 19: 1, 21: 1, 29: 1, 30: 1, 31: 1, 32: 1, 33: 1, 34: 1}
        sp_op = _make_sparse(seat=0, left=50, doras=(35,), closed37=closed_open, zimo=36, tonpuusen=True)
        prog_op = _pad_prog([_chi(0, CHI_ENCODE_MAP[(1, 2, 3)])])
        ca_op = _pad_cands([144])
        cpp_op = derive_structured_v2_batch(
            torch.tensor([sp_op], dtype=torch.int32),
            torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
            torch.tensor([prog_op], dtype=torch.int32),
            torch.tensor([ca_op], dtype=torch.int32),
            enable_early_shape_hint=True,
        )
        py_op = derive_structured_v2_batch_py(
            np.asarray([sp_op], dtype=np.int32),
            np.asarray([[0, 0, 25000, 25000, 25000, 25000]], dtype=np.int32),
            np.asarray([prog_op], dtype=np.int32),
            np.asarray([ca_op], dtype=np.int32),
            enable_early_shape_hint=True,
        )
        for k in ("v2_global_feats", "v2_cand_dyn"):
            np.testing.assert_allclose(cpp_op[k].numpy(), py_op[k], atol=1e-5, rtol=1e-5)

        # D. 26+ han non-yakuman Kazoe yakuman capped at 32,000 for non-dealer
        _, gain_26, _, _ = _candidate_features.eval_win_settlement(
            26, 30, 0, 1, 1, -1, 0, 0, 0, 0, 1, [25000, 25000, 25000, 25000]
        )
        self.assertEqual(gain_26, 32000)

        # E. v2_events padding parity across C++, Python ref, and collate_round_batch
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "pad.bc.tsv"
            p.write_text("".join(_make_bc_tonpuusen_lines("pad-g")), encoding="utf-8")
            rds = parse_bc_rounds(p)
            collated = collate_round_batch(rds[:2])
            pad_len = int(collated["round_events"].shape[1])
            ev_len0 = int(rds[0].round_event_len)
            if pad_len > ev_len0:
                tail = collated["round_events"][0, ev_len0:]
                self.assertTrue(torch.all(tail[:, 1:3] == 4))
                self.assertTrue(torch.all(cpp_ck["v2_events"][0, int(cpp_ck["v2_event_len"][0].item()):, 1:3] == 4))
                self.assertTrue(np.all(py_ck["v2_events"][0, int(py_ck["v2_event_len"][0]):, 1:3] == 4))

    # ------------------------------------------------------------------
    # 3. Model lmax==1 grad, static freeze, head_dim, cand_mask, schema & native verify
    # ------------------------------------------------------------------
    def test_03_model_lmax1_freeze_head_dim_mask_schema_and_native_verify(self):
        cpu = torch.device("cpu")
        f32 = torch.float32
        # lmax == 1 backward gives gradient to all active parameters in spatial_only + NextEventHead
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lmax1.bc.tsv"
            closed_1 = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
            sp_1 = _make_sparse(seat=0, chang=0, ju=0, left=69, doras=(1,), closed37=closed_1, zimo=32, tonpuusen=True, pad=False)
            res_1 = "0,0,0,0,0,0,25000,25000,25000,25000,25000,25000,25000,25000"
            p.write_text("\t".join(["lmax-1", ",".join(map(str, sp_1)), "0,0,25000,25000,25000,25000", "0", "220", "0", "16", res_1]) + "\n", encoding="utf-8")
            rds = parse_bc_rounds(p, allow_incomplete=True)
            self.assertEqual(rds[0].round_event_len, 1)
            batch = collate_round_batch(rds)
            m = TrajectoryBCModel(
                preset="spatial_only",
                dimension=64,
                num_heads=4,
                dim_feedforward=128,
                use_next_event_head=True,
                use_final_rank_head=False,
                device=cpu,
                dtype=f32,
            )
            out = m(batch)
            out["loss"].backward()
            for name, param in m.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"Missing grad on active param {name}")
                    self.assertTrue(torch.isfinite(param.grad).all())

        # Static freeze in spatial_only & v2_base_flat and legacy trainer re-freeze pattern
        for preset in ("spatial_only", "v2_base_flat"):
            bb = StructuredDualDecoder(preset=preset, dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32)
            inactive = bb.static_inactive_param_ids(use_d1_seq=False)
            self.assertGreater(len(inactive), 0)
            for param in bb.parameters():
                self.assertEqual(param.requires_grad, id(param) not in inactive)
            # Re-enable all then re-freeze as legacy trainers do
            bb.requires_grad_(True)
            bb.freeze_static_inactive_params(use_d1_seq=False)
            for param in bb.parameters():
                self.assertEqual(param.requires_grad, id(param) not in inactive)

            # Single-step BC forward leaves 0 trainable unused parameters
            bc_m = TrajectoryBCModel(
                preset=preset, dimension=64, num_heads=4, dim_feedforward=128, use_next_event_head=False, device=cpu, dtype=f32
            )
            opt = torch.optim.AdamW(adamw_parameter_groups(bc_m, 0.01), lr=1e-4)
            closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
            feats = derive_structured_v2_batch(
                torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32),
                torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
                torch.tensor([_pad_prog([])], dtype=torch.int32),
                torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32),
            )
            enc = bc_m.backbone(
                feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
                feats["v2_global_feats"], feats["v2_player_feats"],
                feats["v2_cand_ids"], feats["v2_cand_mask"], feats["v2_cand_mode"], feats["v2_cand_dyn"],
            )
            lg = bc_m.policy_head(torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32), enc)
            lg[:, :4].sum().backward()
            bc_inactive = bc_m.static_inactive_param_ids()
            validate_optimizer_parameter_coverage(
                bc_m, opt, inactive_param_ids=bc_inactive
            )
            for pname, p in bc_m.named_parameters():
                if id(p) not in bc_inactive:
                    self.assertIsNotNone(p.grad, f"Missing grad on active {pname}")

        # Odd head_dim rejected by EncoderConfig.validate & StructuredDualDecoder
        with self.assertRaises(ValueError):
            StructuredDualDecoder(dimension=90, num_heads=6, dim_feedforward=180, device=cpu, dtype=f32)
        cfg_odd = EncoderConfig(
            position_encoder="rope",
            dimension=90,
            num_heads=6,
            dim_feedforward=180,
            activation_function="gelu",
            dropout=0.0,
            layer_normalization=False,
            architecture="structured_dual_v2",
            num_layers=1,
            n_d1_layers=1,
            n_d2_layers=1,
            head_type="factorized",
            use_rel_bias=True,
            cand_self_attn=True,
            enable_early_shape_hint=False,
            include_room_level=False,
        )
        with self.assertRaises(ValueError):
            validate_encoder_cfg(cfg_odd)

        # Non-bool cand_mask in DecisionStitchDecoder (via bb_ok.decoder2)
        bb_ok = StructuredDualDecoder(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32)
        hd_ok = StructuredActionHead(input_dimension=64, head_type="factorized", device=cpu, dtype=f32)
        self.assertIsInstance(bb_ok.decoder2, DecisionStitchDecoder)
        closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
        td_in = TensorDict({
            "sparse": torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32),
            "numeric": torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
            "progression": torch.tensor([_pad_prog([])], dtype=torch.int32),
            "candidates": torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32),
        }, batch_size=[1])
        feats = derive_structured_v2_batch(td_in["sparse"], td_in["numeric"], td_in["progression"], td_in["candidates"])
        enc_out = bb_ok(
            feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
            feats["v2_global_feats"], feats["v2_player_feats"],
            feats["v2_cand_ids"], feats["v2_cand_mask"].to(torch.int32), feats["v2_cand_mode"], feats["v2_cand_dyn"],
        )
        enc_out_bool = bb_ok(
            feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
            feats["v2_global_feats"], feats["v2_player_feats"],
            feats["v2_cand_ids"], feats["v2_cand_mask"], feats["v2_cand_mode"], feats["v2_cand_dyn"],
        )
        torch.testing.assert_close(enc_out, enc_out_bool)
        logits_stitch = hd_ok(td_in["candidates"], enc_out)
        self.assertEqual(logits_stitch.shape, (1, MAX_NUM_ACTION_CANDIDATES))

        # dump_actor embeds exact structured_v2_schema() and tampered schema fails load_model
        with tempfile.TemporaryDirectory() as tmp:
            for cls, fn in (
                ("bc", lambda p: TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32).dump_actor(p)),
                ("iql", lambda p: JointStructuredIQLModule(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32).dump_actor(p)),
            ):
                mp = Path(tmp) / f"{cls}.kanachan"
                fn(mp)
                loaded = load_model(mp, map_location=torch.device("cpu"))
                self.assertIsNotNone(loaded)
                raw_state = torch.load(mp, map_location="cpu", weights_only=True)
                bad_state = copy.deepcopy(raw_state)
                if cls == "bc":
                    bb_kw = bad_state["args"][0]["args"][0]["kwargs"]
                else:
                    # Dual-path: actor.backbone is inside args[0]
                    bb_kw = bad_state["args"][0]["args"][0]["kwargs"]
                self.assertEqual(bb_kw["schema"], structured_v2_schema())
                bb_kw["schema"] = {**bb_kw["schema"], "structured_schema": "tampered_schema"}
                bad_p = Path(tmp) / f"{cls}_bad.kanachan"
                torch.save(bad_state, bad_p)
                with self.assertRaises((ValueError, RuntimeError)):
                    load_model(bad_p, map_location=torch.device("cpu"))

                # Missing schema entirely (legacy export) must also be rejected
                missing_schema_state = copy.deepcopy(raw_state)
                missing_schema_state["args"][0]["args"][0]["kwargs"].pop("schema", None)
                missing_p = Path(tmp) / f"{cls}_missing_schema.kanachan"
                torch.save(missing_schema_state, missing_p)
                with self.assertRaises((ValueError, RuntimeError)):
                    load_model(missing_p, map_location=torch.device("cpu"))

                # Wrong feature_version inside schema must be rejected
                bad_fv_state = copy.deepcopy(raw_state)
                bad_fv_kw = bad_fv_state["args"][0]["args"][0]["kwargs"]
                bad_fv_kw["schema"] = {**bad_fv_kw["schema"], "feature_version": STRUCTURED_V2_FEATURE_VERSION - 1}
                bad_fv_p = Path(tmp) / f"{cls}_bad_fv.kanachan"
                torch.save(bad_fv_state, bad_fv_p)
                with self.assertRaises((ValueError, RuntimeError)):
                    load_model(bad_fv_p, map_location=torch.device("cpu"))

        # derive_structured_v2_batch verifies schema ID, feature version & manifest hash
        with mock.patch.object(_candidate_features, "STRUCTURED_V2_SCHEMA_ID", "bad_id"):
            with self.assertRaises(RuntimeError):
                derive_structured_v2_batch(td_in["sparse"], td_in["numeric"], td_in["progression"], td_in["candidates"])
        for bad_fv in (None, STRUCTURED_V2_FEATURE_VERSION - 1, True, "2"):
            with mock.patch.object(_candidate_features, "STRUCTURED_V2_FEATURE_VERSION", bad_fv):
                with self.assertRaises(RuntimeError):
                    derive_structured_v2_batch(td_in["sparse"], td_in["numeric"], td_in["progression"], td_in["candidates"])
        with mock.patch.object(_candidate_features, "action_manifest", return_value=b"\x00" * 100):
            with self.assertRaises(RuntimeError):
                derive_structured_v2_batch(td_in["sparse"], td_in["numeric"], td_in["progression"], td_in["candidates"])

    # ------------------------------------------------------------------
    # 4. KVCache invalidation, value-based env key, no_grad & bounds
    # ------------------------------------------------------------------
    def test_04_kv_cache_invalidation_bounds_and_nograd(self):
        torch.manual_seed(17)
        cpu = torch.device("cpu")
        f32 = torch.float32
        bb = StructuredDualDecoder(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32).eval()
        closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
        sp = torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32)
        nu = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32)
        pr = torch.tensor([_pad_prog([_dahai(1, 9), _dahai(2, 12)])], dtype=torch.int32)
        ca = torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32)
        feats = derive_structured_v2_batch(sp, nu, pr, ca)

        cache = StructuredKVCache()
        ctx1 = DecisionContext(
            environment="".join(["env", "_", "key"]),
            game="g0",
            seat=0,
            round_instance=(0, 0, 0),
            model_version="v1",
        )
        ctx2 = DecisionContext(
            environment="env_key",
            game="g0",
            seat=0,
            round_instance=(0, 0, 0),
            model_version="v1",
        )
        obs = TensorDict({"sparse": sp, "numeric": nu, "progression": pr, "candidates": ca}, batch_size=[1])
        head = StructuredActionHead(input_dimension=64, head_type="factorized", device=cpu, dtype=f32).eval()

        res1 = cached_structured_decision(bb, head, ctx1, cache, sp, nu, pr, ca)
        self.assertIsNone(res1.grad_fn)
        cached_ptr = id(cache.layer_kv[0][0])
        ver1 = cache.weight_version
        res2 = cached_structured_decision(bb, head, ctx2, cache, sp, nu, pr, ca)
        self.assertEqual(id(cache.layer_kv[0][0]), cached_ptr)
        self.assertEqual(cache.weight_version, ver1)
        torch.testing.assert_close(res1, res2, atol=0.0, rtol=0.0)

        # Compare against uncached forward
        ref_enc = bb(
            feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
            feats["v2_global_feats"], feats["v2_player_feats"],
            feats["v2_cand_ids"], feats["v2_cand_mask"], feats["v2_cand_mode"], feats["v2_cand_dyn"],
        )
        ref_dec = head(ca, ref_enc)
        torch.testing.assert_close(res1, ref_dec, atol=1e-5, rtol=1e-5)

        # In-place weight mutation auto-invalidates cache cleanly
        with torch.no_grad():
            next(bb.parameters()).add_(0.25)
        res3 = cached_structured_decision(bb, head, ctx2, cache, sp, nu, pr, ca)
        ref_enc2 = bb(
            feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
            feats["v2_global_feats"], feats["v2_player_feats"],
            feats["v2_cand_ids"], feats["v2_cand_mask"], feats["v2_cand_mode"], feats["v2_cand_dyn"],
        )
        torch.testing.assert_close(res3, head(ca, ref_enc2), atol=1e-5, rtol=1e-5)

        # Parameter replacement via load_state_dict(assign=True) also auto-invalidates cache cleanly
        bb.load_state_dict(
            {k: (v + 0.1 if v.is_floating_point() else v.clone()) for k, v in bb.state_dict().items()},
            assign=True,
        )
        res4 = cached_structured_decision(bb, head, ctx2, cache, sp, nu, pr, ca)
        ref_enc3 = bb(
            feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
            feats["v2_global_feats"], feats["v2_player_feats"],
            feats["v2_cand_ids"], feats["v2_cand_mask"], feats["v2_cand_mode"], feats["v2_cand_dyn"],
        )
        torch.testing.assert_close(res4, head(ca, ref_enc3), atol=1e-5, rtol=1e-5)

        # cur_len == 0 or cur_len > L raises ValueError
        with self.assertRaises(ValueError):
            bb.forward_step_cached(
                context=ctx2,
                cache=cache,
                tile_feats=feats["v2_tile_feats"],
                events=feats["v2_events"],
                event_len=torch.tensor([0], dtype=torch.int32),
                global_feats=feats["v2_global_feats"],
                player_feats=feats["v2_player_feats"],
                cand_ids=feats["v2_cand_ids"],
                cand_mask=feats["v2_cand_mask"],
                cand_mode=feats["v2_cand_mode"],
                cand_dyn=feats["v2_cand_dyn"],
            )
        with self.assertRaises(ValueError):
            bb.forward_step_cached(
                context=ctx2,
                cache=cache,
                tile_feats=feats["v2_tile_feats"],
                events=feats["v2_events"],
                event_len=torch.tensor([int(feats["v2_events"].shape[1]) + 1], dtype=torch.int32),
                global_feats=feats["v2_global_feats"],
                player_feats=feats["v2_player_feats"],
                cand_ids=feats["v2_cand_ids"],
                cand_mask=feats["v2_cand_mask"],
                cand_mode=feats["v2_cand_mode"],
                cand_dyn=feats["v2_cand_dyn"],
            )

    # ------------------------------------------------------------------
    # 5. GradScaler FP16 DDP helper, DDP error/uneven sync, BC accum metrics, legacy fixes
    # ------------------------------------------------------------------
    def test_05b_fp16_grad_scaler_fatal_state_recovery_cuda(self):
        dev_cu = require_or_skip_cuda(self, context="FP16 GradScaler fatal state recovery")
        w_cu = nn.Parameter(torch.tensor([1.0, 2.0], device=dev_cu, dtype=torch.float32))
        opt_cu = torch.optim.AdamW([w_cu], lr=1e-3)
        sc_cu = torch.amp.GradScaler("cuda", enabled=True)
        loss = (w_cu * 2.0).sum()
        sc_cu.scale(loss).backward()
        opt_cu.zero_grad(set_to_none=True)
        _ensure_grad_scaler_unscaled_for_ddp_fatal(sc_cu, opt_cu, dev_cu)
        sc_cu.step(opt_cu)
        sc_cu.update()

    def test_05_ddp_scaler_sync_metrics_and_legacy_fixes(self):
        # A. _ensure_grad_scaler_unscaled_for_ddp_fatal records inf_checks so update() never fails
        w = nn.Parameter(torch.tensor([1.0, 2.0]))
        opt = torch.optim.SGD([w], lr=0.1)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        _ensure_grad_scaler_unscaled_for_ddp_fatal(scaler, opt, torch.device("cpu"))

        # B. BC grad_accum_steps=2 matches grad_accum_steps=1 loss + writes mid-run TB scalars
        cpu = torch.device("cpu")
        f32 = torch.float32
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bc_acc.bc.tsv"
            p.write_text("".join(_make_bc_tonpuusen_lines("acc-0")), encoding="utf-8")
            rds = parse_bc_rounds(p)
            torch.manual_seed(55)
            m1 = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32)
            o1 = torch.optim.AdamW(adamw_parameter_groups(m1, 0.01), lr=1e-3)
            r1 = train_trajectory_bc_steps(m1, rds[:2], o1, batch_size=2, max_steps=1, device=cpu, log_interval=1)

            torch.manual_seed(55)
            m2 = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32)
            o2 = torch.optim.AdamW(adamw_parameter_groups(m2, 0.01), lr=1e-3)
            tb_events: list[tuple[str, float, int]] = []
            fake_sw = SimpleNamespace(add_scalar=lambda tag, val, step: tb_events.append((tag, float(val), int(step))))
            r2 = train_trajectory_bc_steps(
                m2, rds[:4], o2, batch_size=1, grad_accum_steps=2, max_steps=2, device=cpu, log_interval=1,
                summary_writer=fake_sw,
            )
            # First step only: compare accum=2 over rds[:2]
            torch.manual_seed(55)
            m2b = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32)
            o2b = torch.optim.AdamW(adamw_parameter_groups(m2b, 0.01), lr=1e-3)
            r2b = train_trajectory_bc_steps(
                m2b, rds[:2], o2b, batch_size=1, grad_accum_steps=2, max_steps=1, device=cpu, log_interval=10,
                summary_writer=fake_sw,
            )
            self.assertAlmostEqual(r1["metrics"]["loss"], r2b["metrics"]["loss"], places=4)
            steps_logged = {s for _, _, s in tb_events}
            self.assertIn(1, steps_logged)
            self.assertIn(2, steps_logged)
            self.assertGreaterEqual(r2["last_flushed_step"], 2)

        # C. PreparedMCCache skips next/v2_* derivation via include_next=False
        closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
        td_mc = TensorDict(
            {
                "sparse": torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32),
                "numeric": torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
                "progression": torch.tensor([_pad_prog([])], dtype=torch.int32),
                "candidates": torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32),
                "mc_return": torch.tensor([1.0], dtype=torch.float32),
                "next": {
                    "sparse": torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32),
                    "numeric": torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
                    "progression": torch.tensor([_pad_prog([])], dtype=torch.int32),
                    "candidates": torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32),
                    "done": torch.tensor([True]),
                },
            },
            batch_size=[1],
        )

        class _MockSource:
            def __init__(self, b):
                self._b = b
                self._done = False
            def __iter__(self):
                return self
            def __next__(self):
                if self._done:
                    raise StopIteration
                self._done = True
                return self._b
            def state_dict(self):
                return {
                    "source": ("mock", 0, 0),
                    "reward_identity": "mock",
                    "discount_factor": 1.0,
                    "batch_size": 1,
                    "max_size": 16,
                }

        mc_cache = PreparedMCCache(
            lambda: _MockSource(td_mc),
            workers=1,
            max_bytes=16 * 1024 * 1024,
            seed=7,
            feature_mode="structured_v2",
        )
        b0 = next(iter(mc_cache))
        self.assertIn("v2_tile_feats", b0)
        self.assertNotIn("v2_tile_feats", b0["next"])

        # D. online SamplingPolicy recognizes StructuredDualDecoder for tie-breaking & cpu_state detaches
        bb_pol = StructuredDualDecoder(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=torch.device("cpu"), dtype=torch.float32)
        hd_pol = StructuredActionHead(input_dimension=64, head_type="factorized", device=torch.device("cpu"), dtype=torch.float32)
        pol = SamplingPolicy(nn.Sequential(bb_pol, hd_pol), lambda d: d)
        self.assertTrue(pol.stable_ties)
        state_cpu = cpu_state({"w": torch.ones((2,), requires_grad=True), "nested": [torch.zeros((1,))]})
        self.assertFalse(state_cpu["w"].requires_grad)

        # E. audit_structured_v2 catches +inf/-inf & ref_steps=0 no false missing_required_coverage
        with tempfile.TemporaryDirectory() as tmp:
            bc_aud = Path(tmp) / "aud.bc.tsv"
            bc_aud.write_text("".join(_make_bc_tonpuusen_lines("aud-0")), encoding="utf-8")
            out_json = Path(tmp) / "rep.json"
            rc0 = audit_tool.main([
                "--data", str(bc_aud), "--steps", "4", "--ref-steps", "0", "--perm-steps", "0",
                "--out", str(out_json),
            ])
            self.assertEqual(rc0, 0)
            inf_mask = torch.zeros((2, 32), dtype=torch.bool)
            inf_mask[:, :4] = True
            inf_mode = torch.zeros((2, 32), dtype=torch.int32)
            inf_mode[:, :4] = 1
            with mock.patch.object(
                audit_tool, "derive_structured_v2_batch",
                return_value={
                    "v2_tile_feats": torch.full((2, 34, 70), float("inf")),
                    "v2_events": torch.zeros((2, 2, 10), dtype=torch.int32),
                    "v2_event_len": torch.ones((2,), dtype=torch.int32),
                    "v2_global_feats": torch.zeros((2, 48)),
                    "v2_player_feats": torch.zeros((2, 4, 32)),
                    "v2_cand_ids": torch.full((2, 32), PAD_ACTION_ID, dtype=torch.int32),
                    "v2_cand_mask": inf_mask,
                    "v2_cand_mode": inf_mode,
                    "v2_cand_dyn": torch.zeros((2, 32, 8)),
                },
            ):
                rc_inf = audit_tool.main([
                    "--data", str(bc_aud), "--steps", "2", "--ref-steps", "0", "--perm-steps", "0",
                ])
                self.assertEqual(rc_inf, 1)

        # F. Optional 2-rank DDP checks (single-rank exception, uneven non-stream, TD-CQL all-done)
        if is_distributed_test_enabled():
            with tempfile.TemporaryDirectory() as tmp:
                for mode in ("ddp_single_fail", "ddp_uneven_seq", "ddp_td_all_done"):
                    port = _free_port()
                    procs = [
                        subprocess.Popen(
                            [sys.executable, "-B", __file__, f"--{mode}", str(r), "2", tmp],
                            cwd=REPO_ROOT,
                            env=_ddp_env(r, 2, port),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                        )
                        for r in (0, 1)
                    ]
                    outs = [p.communicate(timeout=45) for p in procs]
                    for r, (p, (so, se)) in enumerate(zip(procs, outs, strict=True)):
                        self.assertEqual(p.returncode, 0, f"{mode} rank {r} failed:\n{so}\n{se}")

    # ------------------------------------------------------------------
    # 6. CLI defaults (--config-name config training_mode=v2_joint), fail-closed & epsilon
    # ------------------------------------------------------------------
    def test_06_cli_v2_joint_defaults_fail_closed_and_epsilon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rl_p = root / "cli.rl.tsv"
            rl_lines: list[str] = []
            for g in range(3):
                rl_lines.extend(_make_rl_game_lines(seat=g % 4, uuid=f"cli-rl-{g}"))
            rl_p.write_text("".join(rl_lines), encoding="utf-8")
            bc_p = root / "cli.bc.tsv"
            bc_p.write_text("".join(_make_bc_tonpuusen_lines("c-0")), encoding="utf-8")

            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), TORCHDYNAMO_DISABLE="1", HYDRA_FULL_ERROR="1")
            common_iql = [
                "allow_from_scratch=true",
                "device=cpu",
                "encoder=v2_tiny",
                "encoder.dimension=64",
                "encoder.num_heads=4",
                "encoder.dim_feedforward=128",
                "encoder.n_d1_layers=1",
                "encoder.n_d2_layers=1",
                "batch_size=2",
                "replay_buffer_size=8",
                "warmup_transitions=4",
                "max_steps=1",
                "snapshot_interval=1",
                "optimizer.epsilon=1e-4",
                f"training_data={rl_p.as_posix()}",
            ]
            # --config-name config training_mode=v2_joint succeeds without reward_plugin!
            ok = subprocess.run(
                [
                    sys.executable, "-B", "-m", "kanachan.training.iql.train",
                    "--config-name", "config", "training_mode=v2_joint", "optimizer=adamw",
                    "contiguous_training_data=true", "expectile=0.7", *common_iql,
                    f"hydra.run.dir={(root / 'ok_cfg').as_posix()}",
                ],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            from kanachan.training.iql.config import JointV2Config as _JointV2Config
            self.assertEqual(_JointV2Config.__dataclass_fields__["num_quantiles"].default, 32)
            ckpt = torch.load(root / "ok_cfg/snapshots/joint-iql-1.pt", map_location="cpu", weights_only=True)
            self.assertAlmostEqual(ckpt["recipe"]["training_config"]["epsilon"], 1e-4, places=10)
            self.assertAlmostEqual(ckpt["optimizer"]["param_groups"][0]["eps"], 1e-4, places=10)

            ok_cql = subprocess.run(
                [
                    sys.executable, "-B", "-m", "kanachan.training.iql.train",
                    "--config-name", "v2_joint", "use_cql_quantile_head=true", *common_iql,
                    f"hydra.run.dir={(root / 'ok_cql').as_posix()}",
                ],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(ok_cql.returncode, 0, ok_cql.stdout + ok_cql.stderr)
            ckpt_cql = torch.load(root / "ok_cql/snapshots/joint-iql-1.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt_cql["recipe"]["iql"]["num_quantiles"], 32)

            # Fail-closed rejections in v2_joint
            for tag, extra in (
                ("zero", ["optimizer.use_zero=true"]),
                ("vnorm", ["v_max_gradient_norm=2.0", "q_max_gradient_norm=1.0"]),
                ("init", ["optimizer.initialize=true"]),
                ("newep", ["start_new_epoch=true"]),
                ("nw", ["num_workers=4"]),
                ("dec", ["decoder=double"]),
            ):
                bad = subprocess.run(
                    [
                        sys.executable, "-B", "-m", "kanachan.training.iql.train",
                        "--config-name", "v2_joint", *common_iql, *extra,
                        f"hydra.run.dir={(root / f'bad_{tag}').as_posix()}",
                    ],
                    cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=90,
                )
                self.assertNotEqual(bad.returncode, 0, f"Expected failure for {tag}")

            # Fail-closed in v2_trajectory
            for tag, extra in (
                ("bc_init", ["optimizer.initialize=true"]),
                ("bc_newep", ["start_new_epoch=true"]),
                ("bc_dec", ["decoder=double"]),
            ):
                bad_bc = subprocess.run(
                    [
                        sys.executable, "-B", "-m", "kanachan.training.bc.train",
                        "--config-name", "v2_trajectory",
                        "device=cpu", "encoder=v2_tiny", "encoder.dimension=64",
                        "encoder.num_heads=4", "encoder.dim_feedforward=128",
                        "encoder.n_d1_layers=1", "encoder.n_d2_layers=1",
                        "batch_size=2", "max_steps=1", "spool_num_buckets=2",
                        f"training_data={bc_p.as_posix()}", *extra,
                        f"hydra.run.dir={(root / f'bad_{tag}').as_posix()}",
                    ],
                    cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=90,
                )
                self.assertNotEqual(bad_bc.returncode, 0, f"Expected BC failure for {tag}")

            # build_joint_iql_optimizer forwards eps cleanly
            jm = JointStructuredIQLModule(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=torch.device("cpu"), dtype=torch.float32)
            jopt = build_joint_iql_optimizer(jm, base_lr=1e-4, weight_decay=0.01, eps=1e-4)
            self.assertAlmostEqual(jopt.param_groups[0]["eps"], 1e-4, places=10)

    # ------------------------------------------------------------------
    # 7. GRP RoundTrajectory, delayed riichi, PBRS discount, perm next_*, fingerprint, MC identity
    # ------------------------------------------------------------------
    def test_07_grp_pbrs_perm_fingerprints_and_mc_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_p = root / "grp.bc.tsv"
            lines: list[str] = []
            # Unlabeled game first + delayed riichi stick game + 12 labeled games
            # allow_unlabeled skips unlabeled without consuming max_games!
            lines.extend(_make_bc_tonpuusen_lines("unlab-0", unlabeled=True))
            closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
            sp_r0 = _make_sparse(seat=0, chang=0, ju=0, left=60, closed37=closed, zimo=None, tonpuusen=True, pad=False)
            sp_r1 = _make_sparse(seat=0, chang=0, ju=0, left=60, closed37=closed, zimo=32, tonpuusen=True, pad=False)
            res_delay = "25000,0,0,0,0,0,25000,25000,25000,25000,25000,25000,25000,25000"
            d_tok = _dahai(0, 1, moqie=0, liqi=1)
            lines.append("\t".join(["delay-0", ",".join(map(str, sp_r0)), "0,0,25000,25000,25000,25000", f"0,{d_tok}", "221", "0", "4", res_delay]) + "\n")
            lines.append("\t".join(["delay-0", ",".join(map(str, sp_r1)), "0,1,24000,25000,25000,25000", f"0,{d_tok}", "4", "0", "4", res_delay]) + "\n")
            for i in range(12):
                lines.extend(_make_bc_tonpuusen_lines(f"lab-{i}"))
            bc_p.write_text("".join(lines), encoding="utf-8")

            ds_grp = extract_grp_samples_from_source(bc_p, max_games=12, allow_unlabeled=True)
            self.assertEqual(len(ds_grp), 1 + 11 * 8)
            self.assertNotIn("unlab-0", ds_grp.uuids)
            self.assertIn("delay-0", ds_grp.uuids)

            bc_only = root / "rounds_only.bc.tsv"
            bc_only.write_text("".join(ln for i in range(6) for ln in _make_bc_tonpuusen_lines(f"r-{i}")), encoding="utf-8")
            rds = parse_bc_rounds(bc_only)
            rds_grp_ds = grp_samples_from_rounds(rds)
            tr, va = rds_grp_ds.split_by_uuid(val_fraction=0.25, seed=7)
            frozen, _rep = train_pure_state_grp(tr, va, epochs=3, batch_size=8, require_gate=False, seed=7)
            self.assertEqual(bc_aug_seed_for_cursor(42, 0, 1, 0) != bc_aug_seed_for_cursor(42, 1, 0, 0), True)

            # StreamingIQLDataset rejects discount_factor != 1.0 for FrozenGRPPBRSReward
            rl_p = root / "pbrs.rl.tsv"
            rl_p.write_text("".join(_make_rl_game_lines(seat=0)), encoding="utf-8")
            pbrs_fn = FrozenGRPPBRSReward(frozen)
            with self.assertRaises(ValueError):
                StreamingIQLDataset(
                    rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0,
                    reward_scheme="grp_pbrs", reward_fn=pbrs_fn, discount_factor=0.99,
                )

            # StreamingIQLDataset extracts self.grp = reward_fn.frozen_grp
            ds_pbrs = StreamingIQLDataset(
                rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0,
                reward_scheme="grp_pbrs", reward_fn=pbrs_fn,
            )
            self.assertIs(ds_pbrs.grp, frozen)
            ds_pbrs.close()

            # permute_structured_batch handles flat next_* and 0-D perm_idx, and terminal candidates stay 546
            sp_t = torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32)
            nu_t = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32)
            pr_t = torch.tensor([_pad_prog([])], dtype=torch.int32)
            ca_t = torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32)
            f0 = derive_structured_v2_batch(sp_t, nu_t, pr_t, ca_t)
            flat_td = TensorDict({
                "v2_tile_feats": f0["v2_tile_feats"],
                "v2_events": f0["v2_events"],
                "v2_event_len": f0["v2_event_len"],
                "v2_global_feats": f0["v2_global_feats"],
                "v2_player_feats": f0["v2_player_feats"],
                "v2_cand_ids": f0["v2_cand_ids"],
                "v2_cand_mask": f0["v2_cand_mask"],
                "v2_cand_mode": f0["v2_cand_mode"],
                "v2_cand_dyn": f0["v2_cand_dyn"],
                "next_v2_tile_feats": f0["v2_tile_feats"].clone(),
                "next_v2_events": f0["v2_events"].clone(),
            }, batch_size=[1])
            perm_0d = permute_structured_batch(flat_td, torch.tensor(1, dtype=torch.int64))
            ref_1 = permute_structured_batch(f0, 1)
            torch.testing.assert_close(perm_0d["next_v2_tile_feats"], ref_1["v2_tile_feats"])
            torch.testing.assert_close(perm_0d["next_v2_events"], ref_1["v2_events"])

            # Terminal next["candidates"] stay all PAD (546) after _apply_suit_perm_transition
            term_td = TensorDict({
                "sparse": sp_t.clone(), "numeric": nu_t.clone(), "progression": pr_t.clone(), "candidates": ca_t.clone(),
                **f0,
                "action": torch.tensor([0]),
                "next": {
                    "sparse": torch.full_like(sp_t, NUM_TYPES_OF_SPARSE_FEATURES),
                    "numeric": nu_t.clone(),
                    "progression": torch.full_like(pr_t, 2165),
                    "candidates": torch.full_like(ca_t, PAD_ACTION_ID),
                    "reward": torch.zeros((1,), dtype=torch.float32),
                    "discount": torch.tensor([1.0], dtype=torch.float32),
                    "end_of_game": torch.tensor([True]),
                    "final_rank": torch.tensor([0], dtype=torch.int64),
                    "done": torch.tensor([True]),
                },
            }, batch_size=[1])
            term_td = attach_structured_v2_transition_features(term_td)
            perm_term = _apply_suit_perm_transition(term_td, 1)
            self.assertTrue(torch.all(perm_term["next", "candidates"] == PAD_ACTION_ID))

            # compute_reward_plugin_sha256 distinguishes state & has zero address instability
            rw1 = RoundAndPlacementReward(round_weight=0.1, score_unit=10000.0)
            rw2 = RoundAndPlacementReward(round_weight=0.5, score_unit=10000.0)
            self.assertNotEqual(compute_reward_plugin_sha256(rw1), compute_reward_plugin_sha256(rw2))

            def _make_closure(scale: float):
                def _fn(ep):
                    return ep["sparse"].float() * scale
                return _fn

            self.assertNotEqual(compute_reward_plugin_sha256(_make_closure(1.0)), compute_reward_plugin_sha256(_make_closure(2.0)))
            self.assertEqual(compute_reward_plugin_sha256(_make_closure(1.0)), compute_reward_plugin_sha256(_make_closure(1.0)))

            class _BoundHelper:
                def __init__(self, v: int):
                    self.v = v
                def score(self, ep):
                    return self.v

            self.assertEqual(compute_reward_plugin_sha256(_BoundHelper(7).score), compute_reward_plugin_sha256(_BoundHelper(7).score))
            self.assertNotEqual(compute_reward_plugin_sha256(_BoundHelper(7).score), compute_reward_plugin_sha256(_BoundHelper(8).score))

            # StreamingMCPrefetch.identity includes enable_early_shape_hint under structured_v2
            dummy_rl = root / "dummy_id.rl.tsv"
            dummy_rl.write_text("", encoding="utf-8")
            base_args = {
                "training_data": dummy_rl,
                "batch_size": 2,
                "max_size": 100,
                "reward_identity": "p",
                "discount_factor": 1.0,
                "rewrite_rooms": None,
                "rewrite_grades": None,
                "num_skip_samples": 0,
            }
            s_f = StreamingMCPrefetch(base_args, seed=1, feature_mode="structured_v2", enable_early_shape_hint=False)
            s_t = StreamingMCPrefetch(base_args, seed=1, feature_mode="structured_v2", enable_early_shape_hint=True)
            self.assertNotEqual(s_f.identity, s_t.identity)

    # ------------------------------------------------------------------
    # 8. Windows file lock, BoundedRoundPrefetcher, DataIterator EOF, CandidateFeaturePrefetch, StreamingIQLDataset
    # ------------------------------------------------------------------
    def test_08_windows_locks_prefetch_data_iterator_and_streaming_iql(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc1 = root / "s1.bc.tsv"
            bc2 = root / "s2.bc.tsv"
            bc1.write_text("".join(_make_bc_tonpuusen_lines("a-0") + _make_bc_tonpuusen_lines("a-1")), encoding="utf-8")
            bc2.write_text("".join(_make_bc_tonpuusen_lines("b-0") + _make_bc_tonpuusen_lines("b-1")), encoding="utf-8")

            # Two datasets sharing schedule_dir don't overwrite; open TLS handles don't block epoch rebuild
            shared_sched = root / "shared_sched"
            with SpoolingRoundBCDataSource(bc1, cache_dir=root / "c1", num_hash_buckets=2) as src1, \
                 SpoolingRoundBCDataSource(bc2, cache_dir=root / "c2", num_hash_buckets=2) as src2:
                samp1 = src1.create_sampler(batch_size=2, seed=5, schedule_dir=shared_sched)
                samp2 = src2.create_sampler(batch_size=2, seed=5, schedule_dir=shared_sched)
                try:
                    _ = list(samp1)
                    # Force rebuild of same epoch while reader handles had just been used (Windows lock check)
                    samp1._build_epoch_schedule_disk(0)
                    samp1.reset_epoch(0)
                    _ = list(samp1)
                    _ = list(samp2)
                    self.assertNotEqual(samp1._epoch_paths(0)[0], samp2._epoch_paths(0)[0])
                finally:
                    samp1.close()
                    samp2.close()

            # BoundedRoundPrefetcher close/exhausted re-iteration does not hang
            with SpoolingRoundBCDataSource(bc1, num_hash_buckets=2) as src_pf:
                samp_pf = src_pf.create_sampler(batch_size=2, seed=3)
                try:
                    pf = BoundedRoundPrefetcher(src_pf, samp_pf.iter_pending_indexed_batches(), max_prefetch=2, sampler=samp_pf)
                    items1 = list(pf)
                    self.assertGreater(len(items1), 0)
                    self.assertEqual(list(pf), [])
                    pf.close()
                    self.assertEqual(list(pf), [])
                finally:
                    samp_pf.close()

            # DataIterator next_line after EOF raises StopIteration
            it = CoreBCDataIterator(path=bc1, num_skip_samples=0, rewrite_rooms=None, rewrite_grades=None, local_rank=0)
            while True:
                try:
                    next(it)
                except StopIteration:
                    break
            with self.assertRaises(StopIteration):
                it.next_line()

            # CandidateFeaturePrefetch does NOT mutate caller's batch["next"] and closes cleanly
            closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
            orig_next = TensorDict({
                "sparse": torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32),
                "numeric": torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
                "progression": torch.tensor([_pad_prog([])], dtype=torch.int32),
                "candidates": torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32),
                "done": torch.tensor([False]),
            }, batch_size=[1])
            orig_batch = TensorDict({
                "sparse": orig_next["sparse"].clone(),
                "numeric": orig_next["numeric"].clone(),
                "progression": orig_next["progression"].clone(),
                "candidates": orig_next["candidates"].clone(),
                "next": orig_next,
            }, batch_size=[1])
            with CandidateFeaturePrefetch([orig_batch], workers=1, batches=2, mode="structured_v2", include_next=True) as pipe:
                got = next(iter(pipe))
                self.assertIn("v2_tile_feats", got["next"])
                self.assertNotIn("v2_tile_feats", orig_next)

            # StreamingIQLDataset: 0-game rank skips rescan on reset_pass() & non-owned EOF truncation fails
            rl_1game = root / "one_game.rl.tsv"
            rl_1game.write_text("".join(_make_rl_game_lines(seat=0)), encoding="utf-8")
            with StreamingIQLDataset(
                rl_1game, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0,
                rank=0, world_size=2, seed=42,
            ) as ds_probe:
                zero_rank = 1 - ds_probe._game_owner_rank(0)
            with StreamingIQLDataset(
                rl_1game, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0,
                rank=zero_rank, world_size=2, seed=42,
            ) as ds0:
                self.assertIsNone(ds0.next_batch())
                self.assertTrue(ds0._rank_has_zero_games)
                with mock.patch.object(ds0, "_read_next_owned_game", side_effect=AssertionError("should not rescan")):
                    ds0.reset_pass()
                    self.assertIsNone(ds0.next_batch())

            rl_trunc = root / "trunc_non_owned.rl.tsv"
            g_ok = _make_rl_game_lines(seat=0)
            g_trunc = _make_rl_game_lines(seat=1)[:1]  # incomplete non-owned game on rank 0
            rl_trunc.write_text("".join(g_ok + g_trunc), encoding="utf-8")
            # Determine which rank does NOT own game_idx=1
            owner1 = 1
            for cand_r in (0, 1):
                with StreamingIQLDataset(
                    rl_trunc, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0,
                    rank=cand_r, world_size=2, seed=42,
                ) as d_chk:
                    if d_chk._game_owner_rank(1) != cand_r:
                        owner1 = cand_r
                        break
            with StreamingIQLDataset(
                rl_trunc, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0,
                rank=owner1, world_size=2, seed=42,
            ) as d_trunc:
                with self.assertRaisesRegex(RuntimeError, "Incomplete episode"):
                    while d_trunc.next_batch() is not None:
                        pass

            # StreamingIQLDataset._worker_error raised in next_batch stops background worker immediately
            with StreamingIQLDataset(
                rl_1game, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=1,
            ) as d_err:
                with mock.patch.object(d_err, "_produce_next_raw_with_rollback", side_effect=RuntimeError("boom_iql")):
                    with self.assertRaisesRegex(RuntimeError, "boom_iql"):
                        d_err.next_batch()
                    self.assertIsNone(d_err._worker)

            # train_trajectory_bc_steps external sampler binding + protected close()
            with SpoolingRoundBCDataSource(bc1, num_hash_buckets=2) as src_ext:
                ext_samp = src_ext.create_sampler(batch_size=3, seed=99, bucket_mult=4, drop_last=True)
                try:
                    m_ext = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=torch.device("cpu"), dtype=torch.float32)
                    o_ext = torch.optim.AdamW(adamw_parameter_groups(m_ext, 0.01), lr=1e-3)
                    train_trajectory_bc_steps(
                        m_ext, src_ext, o_ext, batch_size=2, sampler_seed=1, bucket_mult=8, drop_last=False,
                        sampler=ext_samp, max_steps=1, device=torch.device("cpu"),
                    )
                    # Check recipe fingerprint reflects ext_samp's batch_size=3, seed=99
                    with SpoolingRoundBCDataSource(bc1, num_hash_buckets=2) as src_ref:
                        src_ref.bind_preprocess_config(
                            suit_augmentation=False, aug_seed=1337, sampler_seed=99,
                            batch_size=3, bucket_mult=4, drop_last=True,
                        )
                        self.assertEqual(src_ext.preprocess_recipe_sha256, src_ref.preprocess_recipe_sha256)
                finally:
                    ext_samp.close()

            # Protected close(): primary training exception wins over sampler.close() failure
            with SpoolingRoundBCDataSource(bc1, num_hash_buckets=2) as src_fail:
                m_pf = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=torch.device("cpu"), dtype=torch.float32)
                o_pf = torch.optim.AdamW(adamw_parameter_groups(m_pf, 0.01), lr=1e-3)
                with mock.patch.object(
                    TrajectoryBCModel, "forward", side_effect=ValueError("primary_forward_boom")
                ), mock.patch(
                    "kanachan.training.bc.streaming_v2.DiskLengthBucketBatchSampler.close",
                    side_effect=OSError("secondary_close_boom"),
                ):
                    with self.assertRaisesRegex(ValueError, "primary_forward_boom") as ctx_err:
                        train_trajectory_bc_steps(m_pf, src_fail, o_pf, batch_size=2, max_steps=1, device=torch.device("cpu"))
                    sup_close = getattr(ctx_err.exception, "__suppressed_cleanup_errors__", ())
                    self.assertEqual(len(sup_close), 1)
                    self.assertIn("secondary_close_boom", str(sup_close[0]))
                    if hasattr(ctx_err.exception, "add_note"):
                        self.assertIn("bc_sampler_close", "\n".join(getattr(ctx_err.exception, "__notes__", [])))

    # ------------------------------------------------------------------
    # 11. Phase 1 regressions: DDP lazy-init dummy, microgroup length sync,
    #     broadcast_buffers guard, and mid-backward failure propagation
    # ------------------------------------------------------------------
    def test_11_phase1_ddp_regressions(self):
        from kanachan.training.core.optimizers import dummy_ddp_zero_loss

        lin = nn.Linear(4, 2)
        z = dummy_ddp_zero_loss(lin, torch.device("cpu"), prepare_reducer=True)
        self.assertEqual(float(z.item()), 0.0)
        z.backward()

        if is_distributed_test_enabled():
            with tempfile.TemporaryDirectory() as tmp:
                for mode in (
                    "ddp_micro_len_mismatch",
                    "ddp_broadcast_buffers_guard",
                    "ddp_bc_last_micro_backward_fail",
                ):
                    port = _free_port()
                    procs = [
                        subprocess.Popen(
                            [sys.executable, "-B", __file__, f"--{mode}", str(r), "2", tmp],
                            cwd=REPO_ROOT,
                            env=_ddp_env(r, 2, port),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                        )
                        for r in (0, 1)
                    ]
                    outs = [p.communicate(timeout=45) for p in procs]
                    for r, (p, (so, se)) in enumerate(zip(procs, outs, strict=True)):
                        self.assertEqual(p.returncode, 0, f"{mode} rank {r} failed:\n{so}\n{se}")

    # ------------------------------------------------------------------
    # 12. Phase 2 regressions: 4-of-a-kind fake tenpai, open PON,
    #     PENDING_RINSHAN_KAN parity, dtype/bounds guards, permute fixes
    # ------------------------------------------------------------------
    def test_12_phase2_features_and_permutation_regressions(self):
        # A. Closed 1111m 234p 567p 789s (1m exhausted -> cannot wait on 1m) & open PON(111m)
        sp_closed = _make_sparse(
            doras=(33,),
            closed37={1: 4, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 27: 1, 28: 1, 29: 1},
            zimo=32,
        )
        pon_111m = PON_ENCODE_MAP[(1, 1, 1)]
        sp_open = _make_sparse(
            doras=(33,),
            closed37={1: 1, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 27: 1, 28: 1, 29: 1},
            zimo=32,
        )
        pr_closed = _pad_prog([])
        pr_open = _pad_prog([_pon(0, 1, pon_111m)])
        ca_disc = _pad_cands([128])  # discard 白 (t37=32 -> aid=128)

        sp_t = torch.tensor([sp_closed, sp_open], dtype=torch.int32)
        nu_t = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]] * 2, dtype=torch.int32)
        pr_t = torch.tensor([pr_closed, pr_open], dtype=torch.int32)
        ca_t = torch.tensor([ca_disc, ca_disc], dtype=torch.int32)

        for hint in (False, True):
            cpp_out = derive_structured_v2_batch(
                sp_t, nu_t, pr_t, ca_t, enable_early_shape_hint=hint, include_room_level=False
            )
            py_out = derive_structured_v2_batch_py(
                sp_t.numpy(), nu_t.numpy(), pr_t.numpy(), ca_t.numpy(),
                enable_early_shape_hint=hint,
            )
            for k, v_cpp in cpp_out.items():
                v_py = torch.from_numpy(py_out[k])
                diff = (v_cpp.double() - v_py.double()).abs().max().item() if v_cpp.numel() > 0 else 0.0
                self.assertEqual(diff, 0.0, f"1111m/PON parity diff key={k} hint={hint}: {diff}")
            # Independent expected-value assertions under Scheme B (physical-count shanten):
            # After discarding t37=32 (West, base34=29, aid=128), both closed 1111m and open PON(111m)+1m
            # have physical shanten s=1 (norm 0.125), is_tenpai=0, is_furiten=0, 5th 1m excluded,
            # unseen East (base34=27) improves physical shanten -> u > 0, and single-candidate u_ratio == 1.0.
            for row_i in (0, 1):
                self.assertAlmostEqual(cpp_out["v2_tile_feats"][row_i, 29, 63].item(), 0.125, places=6)
                self.assertEqual(cpp_out["v2_tile_feats"][row_i, 29, 66].item(), 0.0)
                self.assertEqual(cpp_out["v2_tile_feats"][row_i, 29, 67].item(), 0.0)
                self.assertGreater(cpp_out["v2_tile_feats"][row_i, 29, 64].item(), 0.0)
                self.assertAlmostEqual(cpp_out["v2_tile_feats"][row_i, 29, 65].item(), 1.0, places=6)
                self.assertAlmostEqual(cpp_out["v2_cand_dyn"][row_i, 0, 0].item(), 0.125, places=6)
                self.assertGreater(cpp_out["v2_cand_dyn"][row_i, 0, 2].item(), 0.0)
                self.assertAlmostEqual(cpp_out["v2_cand_dyn"][row_i, 0, 3].item(), 1.0, places=6)
                self.assertEqual(cpp_out["v2_cand_dyn"][row_i, 0, 4].item(), 0.0)
                self.assertEqual(cpp_out["v2_cand_dyn"][row_i, 0, 5].item(), 0.0)

        # A2. PASS response stage on pure virtual tenpai + true table-exhausted Karaten (s=0, u=0, is_tenpai=1)
        sp_resp_closed = _make_sparse(
            doras=(33,),
            closed37={1: 4, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 27: 1, 28: 1, 29: 1},
            zimo=None,
        )
        sp_resp_open = _make_sparse(
            doras=(33,),
            closed37={1: 1, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 27: 1, 28: 1, 29: 1},
            zimo=None,
        )
        pr_resp_c = _pad_prog([_dahai(1, 34)])
        pr_resp_o = _pad_prog([_pon(0, 1, pon_111m), _dahai(1, 34)])
        ca_pass = _pad_cands([221])  # SKIP / PASS
        resp_cpp = derive_structured_v2_batch(
            torch.tensor([sp_resp_closed, sp_resp_open], dtype=torch.int32),
            torch.tensor([[0, 0, 25000, 25000, 25000, 25000]] * 2, dtype=torch.int32),
            torch.tensor([pr_resp_c, pr_resp_o], dtype=torch.int32),
            torch.tensor([ca_pass, ca_pass], dtype=torch.int32),
        )
        resp_py = derive_structured_v2_batch_py(
            np.asarray([sp_resp_closed, sp_resp_open], dtype=np.int32),
            np.asarray([[0, 0, 25000, 25000, 25000, 25000]] * 2, dtype=np.int32),
            np.asarray([pr_resp_c, pr_resp_o], dtype=np.int32),
            np.asarray([ca_pass, ca_pass], dtype=np.int32),
        )
        for k, vc in resp_cpp.items():
            vp = torch.from_numpy(resp_py[k])
            diff = (vc.double() - vp.double()).abs().max().item() if vc.numel() > 0 else 0.0
            if vc.is_floating_point():
                self.assertLess(diff, 1e-6, f"resp diff {k}: {diff}")
            else:
                self.assertEqual(diff, 0.0, f"resp diff {k}: {diff}")
        for row_i in (0, 1):
            self.assertAlmostEqual(resp_cpp["v2_global_feats"][row_i, 23].item(), 0.125, places=6)
            # 5th 1m (base34=0) is neither wait nor effective tile
            self.assertEqual(resp_cpp["v2_tile_feats"][row_i, 0, 68].item(), 0.0)
            self.assertEqual(resp_cpp["v2_tile_feats"][row_i, 0, 69].item(), 0.0)
            # Unseen East (base34=27) is not direct wait, IS effective improving tile
            self.assertEqual(resp_cpp["v2_tile_feats"][row_i, 27, 68].item(), 0.0)
            self.assertEqual(resp_cpp["v2_tile_feats"][row_i, 27, 69].item(), 1.0)
            self.assertEqual(int(resp_cpp["v2_cand_mode"][row_i, 0].item()), 4)
            self.assertGreater(resp_cpp["v2_cand_dyn"][row_i, 0, 2].item(), 0.0)

        # True table-exhausted Karaten: 1m tanki (1 in closed, 3 in rivers) -> s=0, u=0, is_tenpai=1
        sp_kara = _make_sparse(
            doras=(33,),
            closed37={1: 1, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 21: 1, 22: 1, 23: 1, 27: 1, 28: 1, 29: 1},
            zimo=32,
        )
        pr_kara = _pad_prog([_dahai(1, 1), _dahai(2, 1), _dahai(3, 1)])
        kara_cpp = derive_structured_v2_batch(
            torch.tensor([sp_kara], dtype=torch.int32),
            torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
            torch.tensor([pr_kara], dtype=torch.int32),
            torch.tensor([ca_disc], dtype=torch.int32),
        )
        self.assertEqual(kara_cpp["v2_tile_feats"][0, 29, 63].item(), 0.0)
        self.assertEqual(kara_cpp["v2_tile_feats"][0, 29, 64].item(), 0.0)
        self.assertEqual(kara_cpp["v2_tile_feats"][0, 29, 66].item(), 1.0)
        self.assertEqual(kara_cpp["v2_cand_dyn"][0, 0, 0].item(), 0.0)
        self.assertEqual(kara_cpp["v2_cand_dyn"][0, 0, 2].item(), 0.0)
        self.assertEqual(kara_cpp["v2_cand_dyn"][0, 0, 4].item(), 1.0)

        # A3. PON envelope (cm == 2) leading to pure virtual tenpai hand
        sp_pon_env = _make_sparse(
            doras=(33,),
            closed37={1: 3, 12: 1, 13: 1, 14: 1, 15: 1, 16: 1, 17: 1, 27: 1, 28: 1, 29: 1, 32: 1},
            zimo=None,
        )
        pr_pon_env = _pad_prog([_dahai(1, 1)])
        pon_aid = 312 + pon_111m
        ca_pon_env = _pad_cands([221, pon_aid])
        penv_cpp = derive_structured_v2_batch(
            torch.tensor([sp_pon_env], dtype=torch.int32),
            torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32),
            torch.tensor([pr_pon_env], dtype=torch.int32),
            torch.tensor([ca_pon_env], dtype=torch.int32),
        )
        penv_py = derive_structured_v2_batch_py(
            np.asarray([sp_pon_env], dtype=np.int32),
            np.asarray([[0, 0, 25000, 25000, 25000, 25000]], dtype=np.int32),
            np.asarray([pr_pon_env], dtype=np.int32),
            np.asarray([ca_pon_env], dtype=np.int32),
        )
        for k, vc in penv_cpp.items():
            vp = torch.from_numpy(penv_py[k])
            diff = (vc.double() - vp.double()).abs().max().item() if vc.numel() > 0 else 0.0
            if vc.is_floating_point():
                self.assertLess(diff, 1e-6, f"pon_env diff {k}: {diff}")
            else:
                self.assertEqual(diff, 0.0, f"pon_env diff {k}: {diff}")
        self.assertEqual(int(penv_cpp["v2_cand_mode"][0, 1].item()), 2)
        self.assertAlmostEqual(penv_cpp["v2_cand_dyn"][0, 1, 0].item(), 0.125, places=6)
        self.assertGreater(penv_cpp["v2_cand_dyn"][0, 1, 2].item(), 0.0)
        self.assertEqual(penv_cpp["v2_cand_dyn"][0, 1, 4].item(), 0.0)

        # B. PENDING_RINSHAN_KAN parity for ANKAN(151), KAKAN(186), DAIMINKAN(432) of 4m (t37=4, b34=3)
        pon_444m = PON_ENCODE_MAP[(4, 4, 4)]
        sp_ankan = _make_sparse(
            doras=(33,),
            closed37={4: 3, 11: 1, 12: 1, 13: 1, 15: 1, 16: 1, 17: 1, 21: 1, 22: 1, 23: 1, 31: 1},
            zimo=4,
        )
        sp_kakan = _make_sparse(
            doras=(33,),
            closed37={11: 1, 12: 1, 13: 1, 15: 1, 16: 1, 17: 1, 21: 1, 22: 1, 23: 1, 31: 1},
            zimo=4,
        )
        sp_dmkan = _make_sparse(
            doras=(33,),
            closed37={4: 3, 11: 1, 12: 1, 13: 1, 15: 1, 16: 1, 17: 1, 21: 1, 22: 1, 23: 1, 31: 1},
            zimo=None,
        )
        sp_k = torch.tensor([sp_ankan, sp_kakan, sp_dmkan], dtype=torch.int32)
        nu_k = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]] * 3, dtype=torch.int32)
        pr_k = torch.tensor(
            [_pad_prog([]), _pad_prog([_pon(0, 1, pon_444m)]), _pad_prog([_dahai(1, 4)])],
            dtype=torch.int32,
        )
        ca_k = torch.tensor(
            [_pad_cands([16, 151]), _pad_cands([16, 186]), _pad_cands([432, 221])],
            dtype=torch.int32,
        )
        for hint in (False, True):
            cpp_k = derive_structured_v2_batch(
                sp_k, nu_k, pr_k, ca_k, enable_early_shape_hint=hint, include_room_level=False
            )
            py_k = derive_structured_v2_batch_py(
                sp_k.numpy(), nu_k.numpy(), pr_k.numpy(), ca_k.numpy(),
                enable_early_shape_hint=hint,
            )
            for k, v_cpp in cpp_k.items():
                v_py = torch.from_numpy(py_k[k])
                diff = (v_cpp.double() - v_py.double()).abs().max().item() if v_cpp.numel() > 0 else 0.0
                self.assertEqual(diff, 0.0, f"RINSHAN_KAN key={k} hint={hint}: diff={diff}")

        # C. Dtype & int64 overflow rejection
        for bad_t in (sp_t.float(), sp_t.to(torch.uint8), sp_t.bool()):
            with self.assertRaises((TypeError, ValueError)):
                derive_structured_v2_batch(bad_t, nu_t, pr_t, ca_t)
        nu_over = nu_t.to(torch.int64)
        nu_over[0, 0] = 2**40
        with self.assertRaises((OverflowError, ValueError, RuntimeError)):
            derive_structured_v2_batch(sp_t, nu_over, pr_t, ca_t)

        # D. permute_structured_batch mixed raw+v2 keys, reward/done-only next, [B,1] action & -1 sentinel
        from kanachan.structured_v2 import permute_raw_four_fields

        ca_perm = torch.tensor([_pad_cands([4, 48]), _pad_cands([4, 48])], dtype=torch.int32)
        feats = derive_structured_v2_batch(sp_t, nu_t, pr_t, ca_perm, include_room_level=False)
        mixed = {
            **feats,
            "sparse": sp_t.clone(),
            "numeric": nu_t.clone(),
            "progression": pr_t.clone(),
            "candidates": ca_perm.clone(),
            "action": torch.tensor([[0], [-1]], dtype=torch.int64),
            "next_candidates": ca_perm.clone(),
            "next": {"reward": torch.tensor([1.5, -0.5]), "done": torch.tensor([True, False])},
        }
        p_sp, _, p_pr, p_ca, act_map = permute_raw_four_fields(
            sp_t, nu_t, pr_t, ca_perm, perm_idx=2, chosen_cand_idx=torch.tensor([0, 0], dtype=torch.int64)
        )
        assert act_map is not None
        p_out = permute_structured_batch(mixed, 2)
        self.assertTrue(torch.equal(p_out["sparse"], p_sp))
        self.assertTrue(torch.equal(p_out["progression"], p_pr))
        self.assertTrue(torch.equal(p_out["candidates"], p_ca))
        self.assertTrue(torch.equal(p_out["next_candidates"], p_ca))
        self.assertEqual(tuple(p_out["action"].shape), (2, 1))
        self.assertEqual(int(p_out["action"][0, 0].item()), int(act_map[0].item()))
        self.assertEqual(int(p_out["action"][0, 0].item()), 1)
        self.assertEqual(int(p_out["action"][1, 0].item()), -1)
        self.assertTrue(torch.equal(p_out["next"]["reward"], mixed["next"]["reward"]))
        self.assertTrue(torch.equal(p_out["next"]["done"], mixed["next"]["done"]))

    # ------------------------------------------------------------------
    # 13. Phase 3 regressions: RoPE inference_mode, KVCache .data.copy_ &
    #     shape checks, spatial_only AMP, flat546 bounds, IQL init_from_bc,
    #     non-AdamW requires_grad filter, and checkpointing=False exports
    # ------------------------------------------------------------------
    def test_13_phase3_model_amp_exports_regressions(self):
        from kanachan.training.core.config import optimizer as opt_cfg_mod

        cpu = torch.device("cpu")
        sp_one = torch.tensor(
            [_make_sparse(closed37={1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}, zimo=32)],
            dtype=torch.int32,
        )
        nu_one = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32)
        pr_one = torch.tensor([_pad_prog([])], dtype=torch.int32)
        ca_one = torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32)
        feats = derive_structured_v2_batch(sp_one, nu_one, pr_one, ca_one, include_room_level=False)

        # A. RoPE tables touched/built inside inference_mode remain non-inference tensors for backward
        m_inf = StructuredDualDecoder(
            preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
            device=cpu, dtype=torch.float32,
        )
        with torch.inference_mode():
            m_ctor_inf = StructuredDualDecoder(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
                device=cpu, dtype=torch.float32,
            )
            self.assertFalse(m_ctor_inf.decoder1._rope_cos.is_inference())
            self.assertFalse(m_ctor_inf.decoder1._rope_sin.is_inference())
            m_inf.decoder1._rope_cos = torch.empty_like(m_inf.decoder1._rope_cos)
            m_inf.decoder1._apply(lambda t: t)
            cos_t, sin_t = m_inf.decoder1._get_rope_slice(0, 4, cpu)
            self.assertFalse(cos_t.is_inference())
            self.assertFalse(sin_t.is_inference())
        enc_grad = m_inf(
            feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
            feats["v2_global_feats"], feats["v2_player_feats"],
            feats["v2_cand_ids"], feats["v2_cand_mask"], feats["v2_cand_mode"], feats["v2_cand_dyn"],
        )
        enc_grad.sum().backward()

        # B. StructuredKVCache invalidates on _version AND .data.copy_ without _version bump + shape checks
        m_inf.eval()
        cache = StructuredKVCache()
        ctx = DecisionContext(environment=0, game=0, seat=0, round_instance=0, model_version=0)
        out1 = m_inf.forward_step_cached(
            context=ctx, cache=cache,
            tile_feats=feats["v2_tile_feats"], events=feats["v2_events"], event_len=feats["v2_event_len"],
            global_feats=feats["v2_global_feats"], player_feats=feats["v2_player_feats"],
            cand_ids=feats["v2_cand_ids"], cand_mask=feats["v2_cand_mask"],
            cand_mode=feats["v2_cand_mode"], cand_dyn=feats["v2_cand_dyn"],
        )
        with self.assertRaises(ValueError):
            m_inf.forward_step_cached(
                context=ctx, cache=cache,
                tile_feats=feats["v2_tile_feats"], events=feats["v2_events"][:, 0, :], event_len=feats["v2_event_len"],
                global_feats=feats["v2_global_feats"], player_feats=feats["v2_player_feats"],
                cand_ids=feats["v2_cand_ids"], cand_mask=feats["v2_cand_mask"],
                cand_mode=feats["v2_cand_mode"], cand_dyn=feats["v2_cand_dyn"],
            )
        with self.assertRaises(ValueError):
            m_inf.forward_step_cached(
                context=ctx, cache=cache,
                tile_feats=feats["v2_tile_feats"], events=feats["v2_events"][..., :2], event_len=feats["v2_event_len"],
                global_feats=feats["v2_global_feats"], player_feats=feats["v2_player_feats"],
                cand_ids=feats["v2_cand_ids"], cand_mask=feats["v2_cand_mask"],
                cand_mode=feats["v2_cand_mode"], cand_dyn=feats["v2_cand_dyn"],
            )
        with self.assertRaises(ValueError):
            m_inf.forward_step_cached(
                context=ctx, cache=cache,
                tile_feats=feats["v2_tile_feats"], events=feats["v2_events"], event_len=torch.tensor([1, 1], dtype=torch.int32),
                global_feats=feats["v2_global_feats"], player_feats=feats["v2_player_feats"],
                cand_ids=feats["v2_cand_ids"], cand_mask=feats["v2_cand_mask"],
                cand_mode=feats["v2_cand_mode"], cand_dyn=feats["v2_cand_dyn"],
            )

        p_mut = m_inf.decoder1.ev_norm.weight
        old_ver = p_mut._version
        with torch.no_grad():
            p_mut.data.copy_(p_mut.data + 2.5)
        self.assertEqual(p_mut._version, old_ver)
        out2 = m_inf.forward_step_cached(
            context=ctx, cache=cache,
            tile_feats=feats["v2_tile_feats"], events=feats["v2_events"], event_len=feats["v2_event_len"],
            global_feats=feats["v2_global_feats"], player_feats=feats["v2_player_feats"],
            cand_ids=feats["v2_cand_ids"], cand_mask=feats["v2_cand_mask"],
            cand_mode=feats["v2_cand_mode"], cand_dyn=feats["v2_cand_dyn"],
        )
        self.assertFalse(torch.allclose(out1, out2))

        with torch.no_grad():
            next(m_inf.decoder1.parameters()).add_(1.0)
        out3 = m_inf.forward_step_cached(
            context=ctx, cache=cache,
            tile_feats=feats["v2_tile_feats"], events=feats["v2_events"], event_len=feats["v2_event_len"],
            global_feats=feats["v2_global_feats"], player_feats=feats["v2_player_feats"],
            cand_ids=feats["v2_cand_ids"], cand_mask=feats["v2_cand_mask"],
            cand_mode=feats["v2_cand_mode"], cand_dyn=feats["v2_cand_dyn"],
        )
        self.assertFalse(torch.allclose(out2, out3))

        # C. spatial_only (n_d1_layers=0) under CPU BF16 autocast + flat546 candidate bounds
        m_sp0 = StructuredDualDecoder(
            preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
            n_d1_layers=0, device=cpu, dtype=torch.float32,
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            sp0_out = m_sp0(
                feats["v2_tile_feats"], feats["v2_events"], feats["v2_event_len"],
                feats["v2_global_feats"], feats["v2_player_feats"],
                feats["v2_cand_ids"], feats["v2_cand_mask"], feats["v2_cand_mode"], feats["v2_cand_dyn"],
            )
        self.assertTrue(torch.isfinite(sp0_out).all())

        hd_flat = StructuredActionHead(input_dimension=64, head_type="flat546", device=cpu, dtype=torch.float32)
        with torch.no_grad():
            assert hd_flat.flat_proj is not None and hd_flat.flat_proj.bias is not None
            hd_flat.flat_proj.bias.fill_(1.0)
        bad_cands = torch.tensor([[-1, 4, 546, 999] + [PAD_ACTION_ID] * 28], dtype=torch.int32)
        logits_flat = hd_flat(bad_cands, enc_grad.detach())
        self.assertTrue(torch.isfinite(logits_flat[0, 1]))
        self.assertNotEqual(float(logits_flat[0, 1].item()), 0.0)
        self.assertTrue(torch.all(logits_flat[0, torch.tensor([0, 2, 3])] == 0.0))

        # D. JointStructuredIQLModule init_from_bc preserves non-floating buffer dtypes + outer autocast
        bc_fp = TrajectoryBCModel(
            preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
            device=cpu, dtype=torch.float32,
        )
        iql_bf = JointStructuredIQLModule(
            preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
            device=cpu, dtype=torch.bfloat16,
        )
        bc_fp.backbone.register_buffer("test_int_buf", torch.tensor([11], dtype=torch.int64))
        iql_bf.backbone.register_buffer("test_int_buf", torch.tensor([0], dtype=torch.int64))
        if iql_bf.backbone_target is not None:
            iql_bf.backbone_target.register_buffer("test_int_buf", torch.tensor([0], dtype=torch.int64))
        iql_bf.init_from_bc(bc_fp.backbone, bc_fp.policy_head)
        self.assertEqual(iql_bf.backbone.test_int_buf.dtype, torch.int64)
        self.assertEqual(int(iql_bf.backbone.test_int_buf.item()), 11)
        if iql_bf.backbone_target is not None:
            self.assertEqual(iql_bf.backbone_target.test_int_buf.dtype, torch.int64)
            self.assertEqual(int(iql_bf.backbone_target.test_int_buf.item()), 11)

        iql_f32 = JointStructuredIQLModule(
            preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
            device=cpu, dtype=torch.float32,
        )
        nxt = TensorDict(
            {
                "sparse": sp_one, "numeric": nu_one, "progression": pr_one, "candidates": ca_one,
                **feats,
                "reward": torch.tensor([0.2]),
                "done": torch.tensor([True]),
            },
            batch_size=[1],
        )
        iql_td = TensorDict(
            {
                "sparse": sp_one, "numeric": nu_one, "progression": pr_one, "candidates": ca_one,
                **feats,
                "action": torch.tensor([0], dtype=torch.int64),
                "next": nxt,
            },
            batch_size=[1],
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            iql_out = iql_f32(iql_td)
        self.assertTrue(torch.isfinite(iql_out["loss"]))

        # E. Non-AdamW optimizer excludes frozen params + portable actor serializes checkpointing=False
        mod_mix = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        mod_mix[0].weight.requires_grad_(False)
        for opt_type, extra in (("sgd", {"momentum": 0.9, "epsilon": None}), ("adam", {"momentum": None, "epsilon": 1e-8})):
            cfg_o = SimpleNamespace(
                type=opt_type, learning_rate=1e-3, warmup_start_lr=1e-5, warmup_steps=0,
                annealing_steps=0, annealing_steps_factor=1, use_zero=False, initialize=False, **extra,
            )
            opt_built, _ = opt_cfg_mod.create("cpu", cfg_o, mod_mix)
            built_ids = {id(p) for g in opt_built.param_groups for p in g["params"]}
            self.assertNotIn(id(mod_mix[0].weight), built_ids)
            self.assertIn(id(mod_mix[1].weight), built_ids)

        bc_ckpt = TrajectoryBCModel(
            preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
            checkpointing=True, device=cpu, dtype=torch.float32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            actor_p = Path(tmp) / "actor.kanachan"
            bc_ckpt.dump_actor(actor_p)
            saved = torch.load(actor_p, map_location="cpu", weights_only=True)
            saved_str = repr(saved)
            self.assertNotIn("'checkpointing': True", saved_str)

    # ------------------------------------------------------------------
    # 14. Phase 4 regressions: optimizer/encoder/decoder validation,
    #     capture_rng(include_cuda=False), checkpoint scheduler/scaler/stream checks
    # ------------------------------------------------------------------
    def test_14_phase4_config_checkpoint_regressions(self):
        from kanachan.training.core.config import optimizer as opt_cfg_mod
        from kanachan.training.core.config import encoder as enc_cfg_mod
        from kanachan.training.core.config.decoder import validate_structured_v2_decoder
        from kanachan.training.online.state import capture_rng
        from kanachan.training.bc.trajectory_v2 import (
            LengthBucketBatchSampler,
            load_trajectory_bc_checkpoint,
            save_trajectory_bc_checkpoint,
        )
        from kanachan.training.iql.joint_v2 import (
            build_joint_iql_optimizer,
            build_joint_iql_recipe,
            load_joint_iql_checkpoint,
            save_joint_iql_checkpoint,
            train_joint_iql_batches,
        )
        from kanachan.training.iql.streaming_v2 import StreamingIQLDataset

        # A. Optimizer validate NaN/inf + warmup_steps=0 with small learning_rate
        base_adam = dict(
            type="adam", momentum=None, epsilon=1e-8, learning_rate=1e-4,
            warmup_start_lr=1e-5, warmup_steps=0, annealing_steps=0,
            annealing_steps_factor=1, use_zero=False, initialize=False,
        )
        opt_cfg_mod.validate(SimpleNamespace(**{**base_adam, "learning_rate": 1e-9, "warmup_start_lr": 1e-8}))
        for bad_val in (float("nan"), float("inf")):
            with self.assertRaises(RuntimeError):
                opt_cfg_mod.validate(SimpleNamespace(**{**base_adam, "learning_rate": bad_val}))
            with self.assertRaises(RuntimeError):
                opt_cfg_mod.validate(SimpleNamespace(**{**base_adam, "epsilon": bad_val}))
            with self.assertRaises(RuntimeError):
                opt_cfg_mod.validate(SimpleNamespace(**{**base_adam, "warmup_start_lr": bad_val}))
            with self.assertRaises(RuntimeError):
                opt_cfg_mod.validate(SimpleNamespace(**{**base_adam, "type": "sgd", "momentum": bad_val, "epsilon": None}))

        # B. Encoder custom preset + V2 decoder validation
        enc_cfg_mod.validate(SimpleNamespace(
            architecture="structured_dual_v2", preset="custom",
            dimension=64, num_heads=4, dim_feedforward=128,
            num_layers=4, dropout=0.0, activation_function="silu",
            position_encoder="rope", layer_normalization=False,
            n_d1_layers=2, n_d2_layers=2,
            head_type="factorized", rope_base=10000.0,
            load_from=None, checkpointing=False,
        ))
        with self.assertRaises(ValueError):
            validate_structured_v2_decoder(
                SimpleNamespace(
                    num_layers=3, activation_function="silu", dropout=0.0,
                    layer_normalization=False, dimension=64,
                    load_from=None, num_qr_intervals=0,
                    candidate_features="none", initial_encoder_dimension=None,
                ),
                64,
            )

        # C. capture_rng(include_cuda=False) returns empty CUDA list
        rng_cpu = capture_rng(include_cuda=False)
        self.assertEqual(rng_cpu["cuda"], [])

        # D. Trajectory BC & Joint IQL checkpoint fail-closed scheduler/scaler/stream checks
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_p = root / "mini.bc.tsv"
            bc_p.write_text("".join(_make_bc_tonpuusen_lines("c4-0")), encoding="utf-8")
            rds = parse_bc_rounds(bc_p)
            samp = LengthBucketBatchSampler([r.round_event_len for r in rds], batch_size=2, seed=1)
            bc_mod = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=torch.float32)
            bc_opt = torch.optim.AdamW(bc_mod.parameters(), lr=1e-3)
            bc_sched = torch.optim.lr_scheduler.StepLR(bc_opt, step_size=1)
            rec_bc = {"source_data_sha256": "a", "preprocess_recipe_sha256": "b", "ordered_sample_sha256": ""}
            ckpt_bc = save_trajectory_bc_checkpoint(
                root / "bc_ckpts", bc_mod, bc_opt, sampler=samp, step=1, recipe=rec_bc, scheduler=bc_sched
            )
            with self.assertRaisesRegex(ValueError, "scheduler"):
                load_trajectory_bc_checkpoint(ckpt_bc, bc_mod, bc_opt, expected_recipe=rec_bc, scheduler=None)

            pay_bc = torch.load(ckpt_bc, map_location="cpu", weights_only=True)
            pay_bc["grad_scaler"] = {"scale": 1024.0}
            ckpt_bc_sc = root / "bc_sc.pt"
            torch.save(pay_bc, ckpt_bc_sc)
            with self.assertRaisesRegex(ValueError, "GradScaler"):
                load_trajectory_bc_checkpoint(
                    ckpt_bc_sc, bc_mod, bc_opt, expected_recipe=rec_bc, scheduler=bc_sched, grad_scaler=None
                )

            rl_p = root / "mini.rl.tsv"
            rl_p.write_text("".join(_make_rl_game_lines(seat=0) * 4), encoding="utf-8")
            j_mod = JointStructuredIQLModule(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=torch.float32)
            j_opt = build_joint_iql_optimizer(j_mod, base_lr=1e-3, weight_decay=0.01)
            j_rec = build_joint_iql_recipe(j_mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            j_sched = torch.optim.lr_scheduler.StepLR(j_opt, step_size=1)
            with StreamingIQLDataset(rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0) as ds:
                b0 = ds.next_batch()
                ckpt_j_stream = save_joint_iql_checkpoint(
                    root / "j_ckpts_s", j_mod, j_opt, step=1, cursor=1, recipe=j_rec,
                    scheduler=j_sched, stream_state=ds.state_dict(),
                )
            ckpt_j_nostream = save_joint_iql_checkpoint(
                root / "j_ckpts_n", j_mod, j_opt, step=1, cursor=1, recipe=j_rec, scheduler=j_sched, stream_state=None
            )
            with self.assertRaisesRegex(ValueError, "scheduler"):
                load_joint_iql_checkpoint(ckpt_j_nostream, j_mod, j_opt, expected_recipe=j_rec, scheduler=None)

            pay_j = torch.load(ckpt_j_nostream, map_location="cpu", weights_only=True)
            pay_j["grad_scaler"] = {"scale": 1024.0}
            ckpt_j_sc = root / "j_sc.pt"
            torch.save(pay_j, ckpt_j_sc)
            with self.assertRaisesRegex(ValueError, "GradScaler"):
                load_joint_iql_checkpoint(ckpt_j_sc, j_mod, j_opt, expected_recipe=j_rec, scheduler=j_sched, grad_scaler=None)

            with self.assertRaisesRegex(ValueError, "non-streaming"):
                train_joint_iql_batches(
                    j_mod, [b0], j_opt, recipe=j_rec, device=cpu, scheduler=j_sched,
                    resume_from=ckpt_j_stream, max_steps=2,
                )
            with StreamingIQLDataset(rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0) as ds2:
                with self.assertRaisesRegex(ValueError, "stream_state_by_rank"):
                    train_joint_iql_batches(
                        j_mod, ds2, j_opt, recipe=j_rec, device=cpu, scheduler=j_sched,
                        resume_from=ckpt_j_nostream, max_steps=2,
                    )

    # ------------------------------------------------------------------
    # 15. Phase 5 regressions: fingerprint CodeType/slots/CSR/CSC/repr,
    #     StreamingIQLDataset max_games/zero_games/prefetch order,
    #     BC spooling/TLS/meta, prefetch shutdown, 1D GRP, audit/bench tools
    # ------------------------------------------------------------------
    def test_15_phase5_streaming_fingerprints_grp_tools_regressions(self):
        import hashlib
        import math
        from kanachan.training.core.dataset_fingerprint import _hash_state_obj
        from kanachan.training.bc.streaming_v2 import _unpack_round_record, DiskLengthBucketBatchSampler
        from kanachan.training.iql.streaming_v2 import StreamingIQLDataset
        from kanachan.training.grp import PureStateGRP
        from tools.audit_structured_v2 import _max_nan
        from tools.benchmark_structured_v2 import benchmark_presets, _sim_schedule_params

        # A. dataset_fingerprint: CodeType, staticmethod/classmethod/property, private slots + __dict__, CSR/CSC, repr
        class _DescDemo:
            __slots__ = ("__priv", "__dict__")

            def __init__(self, v: int) -> None:
                self.__priv = v
                self.pub = v + 1

            @staticmethod
            def sm(x: int) -> int:
                return x + 1

            @classmethod
            def cm(cls, x: int) -> int:
                return x + 2

            @property
            def prop(self) -> int:
                return self.__priv

        class _SingleDictSlot:
            __slots__ = "__dict__"

        class _OpaqueAddr:
            def __repr__(self) -> str:
                return f"<_OpaqueAddr at 0x{id(self):x}, ok=1>"

        def _make_hash(fn) -> str:
            h = hashlib.sha256()
            _hash_state_obj(h, fn)
            return h.hexdigest()

        comp_fn = lambda xs: [x * 2 for x in xs]  # nested comprehension CodeType!
        d_a = _DescDemo(3)
        d_b = _DescDemo(3)
        d_c = _DescDemo(9)
        self.assertEqual(
            _make_hash((comp_fn.__code__, _DescDemo.sm, _DescDemo.cm, _DescDemo.prop, d_a, _SingleDictSlot(), _OpaqueAddr())),
            _make_hash((comp_fn.__code__, _DescDemo.sm, _DescDemo.cm, _DescDemo.prop, d_b, _SingleDictSlot(), _OpaqueAddr())),
        )
        self.assertNotEqual(_make_hash(d_a), _make_hash(d_c))

        csr = torch.eye(3).to_sparse_csr()
        csc = torch.eye(3).to_sparse_csc()
        self.assertEqual(_make_hash((csr, csc)), _make_hash((csr.clone(), csc.clone())))
        self.assertNotEqual(_make_hash(csr), _make_hash(torch.eye(3).mul(2).to_sparse_csr()))

        # B. max_games closes _fp, a dropped tail still owns a game, FIFO ok before err
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rl_short = root / "short.rl.tsv"
            rl_short.write_text("".join(_make_rl_game_lines(seat=0) * 3), encoding="utf-8")
            with StreamingIQLDataset(
                rl_short, batch_size=2, reservoir_size=16, warmup_transitions=1, max_games=1, max_prefetch=0
            ) as ds_mg:
                _ = list(ds_mg)
                self.assertTrue(ds_mg._eof)
                self.assertIsNone(ds_mg._fp)

            rl_one = root / "one.rl.tsv"
            rl_one.write_text("".join(_make_rl_game_lines(seat=0)), encoding="utf-8")
            with StreamingIQLDataset(
                rl_one, batch_size=8, reservoir_size=16, warmup_transitions=1, drop_last=True, max_prefetch=0
            ) as ds_drop0:
                self.assertEqual(list(ds_drop0), [])
                self.assertFalse(ds_drop0._rank_has_zero_games)

            with StreamingIQLDataset(
                rl_short, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=2
            ) as ds_pf:
                first = ds_pf.next_batch()
                self.assertIsNotNone(first)
                ds_pf._stop_prefetcher(rollback_queued=False, raise_worker_error=False)
                import queue as _q
                q_fake: _q.Queue = _q.Queue()
                q_fake.put(("ok", first, None))
                q_fake.put(("err", RuntimeError("boom_after_ok")))
                ds_pf._prefetch_queue = q_fake
                ds_pf._worker_error = RuntimeError("boom_after_ok")
                ds_pf._error_raised = False
                with mock.patch.object(ds_pf, "_ensure_prefetcher_started"):
                    got_ok = ds_pf.next_batch()
                    self.assertIs(got_ok, first)
                    with self.assertRaisesRegex(RuntimeError, "boom_after_ok"):
                        ds_pf.next_batch()

            # C. BC spooling: _unpack_round_record validation, close_readers TLS invalidation, _try_load_epoch_meta
            with self.assertRaises(ValueError):
                _unpack_round_record(b"\x00" * 4, 1, 1)
            bc_p = root / "spool_p5.bc.tsv"
            bc_p.write_text("".join(_make_bc_tonpuusen_lines("p5-0") + _make_bc_tonpuusen_lines("p5-1")), encoding="utf-8")
            with SpoolingRoundBCDataSource(bc_p, cache_dir=root / "spool_cache", num_hash_buckets=2) as src_s:
                samp_s = src_s.create_sampler(batch_size=2, seed=7, schedule_dir=root / "sched_cache")
                try:
                    _ = src_s.get_rounds([0])
                    src_s.close_readers()
                    rds_after = src_s.get_rounds([0])
                    self.assertEqual(len(rds_after), 1)
                    _ = samp_s.get_rank_batch(0)
                    samp_s.close_readers()
                    idxs_after, _ = samp_s.get_rank_batch(0)
                    self.assertGreaterEqual(len(idxs_after), 1)

                    _, _, meta_p = samp_s._epoch_paths(samp_s.epoch)
                    good_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    bad_meta = {**good_meta, "total_batches": -1}
                    meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
                    self.assertFalse(samp_s._try_load_epoch_meta(samp_s.epoch))
                    bad_bool_meta = {**good_meta, "total_batches": True}
                    meta_p.write_text(json.dumps(bad_bool_meta), encoding="utf-8")
                    self.assertFalse(samp_s._try_load_epoch_meta(samp_s.epoch))
                finally:
                    samp_s.close()

            # D. CandidateFeaturePrefetch.close calls pool.shutdown unconditionally even if thread alive
            pf = CandidateFeaturePrefetch(
                iter([]),
                workers=1,
                batches=1,
                mode="structured_v2",
            )
            with mock.patch.object(pf.thread, "is_alive", return_value=True), mock.patch.object(
                pf.pool, "shutdown", wraps=pf.pool.shutdown
            ) as spy_shut:
                pf.close()
                spy_shut.assert_any_call(wait=True, cancel_futures=True)

        # E. PureStateGRP 1-D predict_probs_and_potential
        grp = PureStateGRP()
        sp_1d = torch.tensor(
            _make_sparse(closed37={1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}, zimo=32),
            dtype=torch.int32,
        )
        nu_1d = torch.tensor([0, 0, 25000, 25000, 25000, 25000], dtype=torch.int32)
        probs_1d, pot_1d = grp.predict_probs_and_potential(sp_1d, nu_1d)
        self.assertEqual(tuple(probs_1d.shape), (4,))
        self.assertEqual(tuple(pot_1d.shape), ())

        # F. audit_structured_v2._max_nan & benchmark_structured_v2 concurrency bounds
        self.assertTrue(math.isnan(_max_nan(0.0, float("nan"))))
        with self.assertRaises(ValueError):
            benchmark_presets(Path("."), num_hanchans=0)
        for h in (1, 4, 8, 16, 64):
            bs, conc = _sim_schedule_params(h)
            self.assertGreaterEqual(bs, 1)
            self.assertLessEqual(bs, h)
            self.assertGreaterEqual(conc, 2 * bs - 1)

    # ------------------------------------------------------------------
    # 18. Codex pre-training readiness fixes: RL/BC guards, reward_weights
    #     persistence + KL anchor, consecutive nonfinite / progress guards,
    #     BC spool prebuild, inference_mode KVCache, strict audit tol
    # ------------------------------------------------------------------
    def test_18_pre_training_codex_readiness_fixes(self):
        from kanachan.training.bc.train import run_v2_trajectory_bc
        from kanachan.training.core.dataset_fingerprint import resolve_dataset_source_files
        from tools.audit_structured_v2 import AUDIT_FLOAT_TOL, main as audit_main

        cpu = torch.device("cpu")
        f32 = torch.float32

        # 1. resolve_dataset_source_files: dataset.json, cross-kind & mixed-split rejection
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_p = root / "train.bc.tsv"
            rl_p = root / "train.rl.tsv"
            val_rl_p = root / "validation.rl.tsv"
            eor_p = root / "train.eor.tsv"
            bc_lines = _make_bc_tonpuusen_lines("bc-g-0")
            rl_lines = _make_rl_game_lines(seat=0, uuid="rl-g-0")
            bc_p.write_text("".join(bc_lines), encoding="utf-8")
            rl_p.write_text("".join(rl_lines), encoding="utf-8")
            val_rl_p.write_text("".join(rl_lines), encoding="utf-8")
            eor_p.write_text("dummy\n", encoding="utf-8")

            # Cross-kind direct file rejection
            with self.assertRaises(ValueError):
                resolve_dataset_source_files(bc_p, kind="rl")
            with self.assertRaises(ValueError):
                resolve_dataset_source_files(rl_p, kind="bc")
            with self.assertRaises(ValueError):
                resolve_dataset_source_files(eor_p, kind="rl")
            # Mixed-kind directory without dataset.json rejected
            with self.assertRaises(ValueError):
                resolve_dataset_source_files(root, kind="rl")
            # Mixed-split directory without dataset.json rejected
            split_dir = root / "splits"
            split_dir.mkdir()
            (split_dir / "train.rl.tsv").write_text("".join(rl_lines), encoding="utf-8")
            (split_dir / "validation.rl.tsv").write_text("".join(rl_lines), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_dataset_source_files(split_dir, kind="rl")
            # dataset.json resolves exact train split cleanly even with sibling files present
            from kanachan.training.core.dataset_fingerprint import (
                compute_source_data_fingerprint,
                resolve_dataset_source_with_manifest,
                sha256_file_bytes,
            )

            rl_sz, rl_sha = sha256_file_bytes(rl_p)
            bc_sz, bc_sha = sha256_file_bytes(bc_p)
            manifest = {
                "files": {
                    "train": {
                        "bc": {"path": str(bc_p), "bytes": bc_sz, "sha256": bc_sha},
                        "rl": {"path": str(rl_p), "bytes": rl_sz, "sha256": rl_sha},
                    }
                }
            }
            (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
            res_rl, from_m_rl = resolve_dataset_source_files(root, kind="rl")
            res_bc, from_m_bc = resolve_dataset_source_files(root, kind="bc")
            self.assertTrue(from_m_rl and res_rl == [rl_p])
            self.assertTrue(from_m_bc and res_bc == [bc_p])

            # Bare shard names (bc.tsv / rl.tsv / eor.tsv) are also recognized
            bare_bc = root / "bc.tsv"
            bare_bc.write_text("".join(bc_lines), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_dataset_source_files(bare_bc, kind="rl")

            # Tampered manifest sha256 fails closed during fingerprint verification
            bad_m_dir = root / "bad_manifest"
            bad_m_dir.mkdir()
            (bad_m_dir / "train.rl.tsv").write_text("".join(rl_lines), encoding="utf-8")
            (bad_m_dir / "dataset.json").write_text(
                json.dumps({"files": {"train": {"rl": {"path": "train.rl.tsv", "bytes": rl_sz, "sha256": "0" * 64}}}}),
                encoding="utf-8",
            )
            mf_files, mf_entries = resolve_dataset_source_with_manifest(bad_m_dir, kind="rl")
            with self.assertRaises(RuntimeError):
                compute_source_data_fingerprint(
                    mf_files, source_format="source_v3_rl_v1", expected_manifest_entries=mf_entries
                )

            # 2. StreamingIQLDataset: shuffled BC file (even as 2nd file after valid RL) rejected on __init__
            disguised_bc = root / "shuffled_custom.tsv"
            shuf_bc = list(_make_bc_tonpuusen_lines("shuf-0") + _make_bc_tonpuusen_lines("shuf-1"))
            random.Random(7).shuffle(shuf_bc)
            disguised_bc.write_text("".join(shuf_bc), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                StreamingIQLDataset(disguised_bc, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0)
            # Multi-file per-file prefix check catches disguised BC in 2nd file even after >256 RL rows
            big_rl = root / "part0.tsv"
            big_rl.write_text(
                "".join(ln for g in range(100) for ln in _make_rl_game_lines(seat=g % 4, uuid=f"ok-{g}")),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                StreamingIQLDataset(
                    [big_rl, disguised_bc], batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0
                )

            # Empty UUID rejected when require_nonempty_uuid=True
            empty_uid_rl = root / "empty_uid.rl.tsv"
            empty_uid_rl.write_text("".join(_make_rl_game_lines(seat=0, uuid="")), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                StreamingIQLDataset(
                    empty_uid_rl, batch_size=2, reservoir_size=16, warmup_transitions=1,
                    max_prefetch=0, require_nonempty_uuid=True,
                )

            # Duplicate (uuid, seat) terminal rejected even with multi-step RL trajectories
            dup_term_rl = root / "dup_term.rl.tsv"
            dup_term_rl.write_text(
                "".join(_make_rl_game_lines(seat=0, uuid="dup-u") + _make_rl_game_lines(seat=0, uuid="dup-u")),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                with StreamingIQLDataset(
                    dup_term_rl, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0
                ) as ds_dup:
                    _ = list(ds_dup)

            # Next-state discontinuity rejected in streaming RL reader
            bad_cont_lines = list(_make_rl_game_lines(seat=0, uuid="cont-u"))
            cols1 = bad_cont_lines[1].rstrip("\n").split("\t")
            cols1[3] = "0"  # break progression match with line 0's next_progression
            bad_cont_lines[1] = "\t".join(cols1) + "\n"
            bad_cont_rl = root / "bad_cont.rl.tsv"
            bad_cont_rl.write_text("".join(bad_cont_lines), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                with StreamingIQLDataset(
                    bad_cont_rl, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0
                ) as ds_bc:
                    _ = list(ds_bc)

            # 3. Custom reward_weights end-to-end: model, dump_actor, load_model, KVCache, KL anchor
            custom_rw = (2.0, 0.75, -0.75, -2.0)
            torch.manual_seed(123)
            bc_m = TrajectoryBCModel(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
                reward_weights=DEFAULT_REWARD_WEIGHTS, device=cpu, dtype=f32,
            ).eval()
            iql_m = JointStructuredIQLModule(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
                reward_weights=custom_rw, kl_coef=0.1, keep_bc_anchor=True,
                device=cpu, dtype=f32,
            )
            iql_m.init_from_bc(bc_m.backbone, bc_m.policy_head, keep_bc_anchor=True)
            self.assertEqual(iql_m.backbone.reward_weights, custom_rw)
            self.assertEqual(iql_m.bc_anchor_backbone.reward_weights, DEFAULT_REWARD_WEIGHTS)

            # Verify KL anchor does not mutate batch and applies anchor's reward_weights to global_feats[44:48]
            valid_rl = root / "valid_rw.rl.tsv"
            valid_rl.write_text(
                "".join(_make_rl_game_lines(seat=0, uuid="rw-0") + _make_rl_game_lines(seat=1, uuid="rw-1")),
                encoding="utf-8",
            )
            with StreamingIQLDataset(
                valid_rl, batch_size=2, reservoir_size=16, warmup_transitions=2,
                reward_weights=custom_rw, max_prefetch=0, require_nonempty_uuid=True,
            ) as ds_rw:
                batch_rw = ds_rw.next_batch()
                self.assertIsNotNone(batch_rw)
                gf_before = batch_rw["v2_global_feats"].clone()
                torch.testing.assert_close(
                    gf_before[:, 44:48],
                    torch.tensor([custom_rw] * 2, dtype=f32),
                )
                out_kl = iql_m(batch_rw)
                self.assertTrue(torch.isfinite(out_kl["loss"]).item())
                torch.testing.assert_close(batch_rw["v2_global_feats"], gf_before)

                # Mismatched dataset vs model reward_weights must fail closed in train_joint_iql_batches
                iql_def = JointStructuredIQLModule(
                    preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
                    reward_weights=DEFAULT_REWARD_WEIGHTS, device=cpu, dtype=f32,
                )
                opt_def = build_joint_iql_optimizer(iql_def, base_lr=1e-3, weight_decay=0.01)
                rec_def = build_joint_iql_recipe(iql_def, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
                with self.assertRaises(ValueError):
                    train_joint_iql_batches(iql_def, ds_rw, opt_def, recipe=rec_def, device=cpu, max_steps=1)

            # Actor export preserves custom reward_weights and matches precomputed & KVCache logits
            actor_p = root / "iql_custom_rw.kanachan"
            iql_m.eval()
            iql_m.dump_actor(actor_p)
            loaded_actor = load_model(actor_p, map_location=cpu).eval()
            loaded_bb = loaded_actor[0].module
            loaded_hd = loaded_actor[1].module
            self.assertEqual(loaded_bb.reward_weights, custom_rw)

            sp_1 = batch_rw["sparse"][:1]
            nu_1 = batch_rw["numeric"][:1]
            pr_1 = batch_rw["progression"][:1]
            ca_1 = batch_rw["candidates"][:1]
            td_raw = TensorDict(
                {"sparse": sp_1, "numeric": nu_1, "progression": pr_1, "candidates": ca_1},
                batch_size=[1],
            )
            out_raw = loaded_actor(td_raw.clone())
            pre_feats = derive_structured_v2_batch(sp_1, nu_1, pr_1, ca_1, reward_weights=custom_rw)
            enc_pre = loaded_bb(
                pre_feats["v2_tile_feats"], pre_feats["v2_events"], pre_feats["v2_event_len"],
                pre_feats["v2_global_feats"], pre_feats["v2_player_feats"],
                pre_feats["v2_cand_ids"], pre_feats["v2_cand_mask"],
                pre_feats["v2_cand_mode"], pre_feats["v2_cand_dyn"],
            )
            logits_pre = loaded_hd(ca_1, enc_pre)
            torch.testing.assert_close(out_raw["decode"], logits_pre, atol=1e-5, rtol=1e-5)

            kv_cache = StructuredKVCache()
            kv_ctx = DecisionContext(
                environment="rw_kv_test",
                game="g0",
                seat=0,
                round_instance=(0, 0, 0),
                model_version="v1",
            )
            logits_kv = cached_structured_decision(loaded_bb, loaded_hd, kv_ctx, kv_cache, sp_1, nu_1, pr_1, ca_1)
            torch.testing.assert_close(logits_kv, logits_pre, atol=1e-5, rtol=1e-5)

            # Standalone checkpoint resume with custom IQL reward_weights + default BC Anchor (no bc_initial_model)
            from kanachan.training.iql.joint_v2 import (
                load_joint_iql_checkpoint,
                peek_joint_iql_checkpoint_anchor_reward_weights,
                save_joint_iql_checkpoint,
            )

            kl_opt = build_joint_iql_optimizer(iql_m, base_lr=1e-3, weight_decay=0.01)
            kl_rec = build_joint_iql_recipe(iql_m, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            kl_ckpt_dir = root / "kl_resume_ckpt"
            kl_ckpt_p = save_joint_iql_checkpoint(
                kl_ckpt_dir, iql_m, kl_opt, step=1, cursor=1, recipe=kl_rec
            )
            resumed_iql = JointStructuredIQLModule(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
                reward_weights=custom_rw, kl_coef=0.1, keep_bc_anchor=True,
                device=cpu, dtype=f32,
            )
            peeked_rw = peek_joint_iql_checkpoint_anchor_reward_weights(kl_ckpt_p)
            self.assertEqual(peeked_rw, DEFAULT_REWARD_WEIGHTS)
            resumed_iql.bc_anchor_backbone.reward_weights = peeked_rw
            resumed_opt = build_joint_iql_optimizer(resumed_iql, base_lr=1e-3, weight_decay=0.01)
            resumed_rec = build_joint_iql_recipe(
                resumed_iql, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25
            )
            r_step, _ = load_joint_iql_checkpoint(
                kl_ckpt_p, resumed_iql, resumed_opt, expected_recipe=resumed_rec
            )
            self.assertEqual(r_step, 1)
            self.assertEqual(resumed_iql.bc_anchor_backbone.reward_weights, DEFAULT_REWARD_WEIGHTS)
            out_orig_kl = iql_m.eval()(batch_rw)
            out_res_kl = resumed_iql.eval()(batch_rw)
            torch.testing.assert_close(out_res_kl["loss"], out_orig_kl["loss"], atol=1e-6, rtol=1e-6)

            # 4. Consecutive non-finite limit + zero optimizer progress guard
            rds = parse_bc_rounds(bc_p)
            m_nf = TrajectoryBCModel(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32
            )
            opt_nf = torch.optim.AdamW(adamw_parameter_groups(m_nf, 0.01), lr=1e-3)
            with self.assertRaises(RuntimeError):
                train_trajectory_bc_steps(
                    m_nf, rds, opt_nf, batch_size=2, max_steps=3, device=cpu,
                    max_consecutive_nonfinite_steps=1,
                    loss_transform=lambda loss, _s: loss * float("nan"),
                )
            with self.assertRaises(RuntimeError):
                train_trajectory_bc_steps(
                    m_nf, rds, opt_nf, batch_size=2, max_steps=2, device=cpu,
                    require_optimizer_progress=True,
                    loss_transform=lambda loss, _s: loss * float("nan"),
                )

            # 5. inference_mode-constructed StructuredDualDecoder works with forward_step_cached()
            with torch.inference_mode():
                bb_inf = StructuredDualDecoder(
                    preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32
                ).eval()
                hd_inf = StructuredActionHead(
                    input_dimension=64, head_type="factorized", device=cpu, dtype=f32
                ).eval()
                inf_cache = StructuredKVCache()
                inf_ctx = DecisionContext(
                    environment="inf_env",
                    game="g0",
                    seat=0,
                    round_instance=(0, 0, 0),
                    model_version="v1",
                )
                out_inf = cached_structured_decision(bb_inf, hd_inf, inf_ctx, inf_cache, sp_1, nu_1, pr_1, ca_1)
                self.assertEqual(tuple(out_inf.shape), (1, MAX_NUM_ACTION_CANDIDATES))
                self.assertTrue(torch.isfinite(out_inf[:, :4]).all().item())

            # 6. prepare_spool_only mode on CPU using canonical config dataclasses
            from dataclasses import asdict
            from omegaconf import OmegaConf
            from kanachan.training.core.config.decoder import GlobalActionDecoderConfig
            from kanachan.training.core.config.optimizer import AdamWOptimizerConfig

            spool_dir = root / "prebuilt_spool"
            cfg = OmegaConf.create(
                {
                    "training_data": bc_p,
                    "training_mode": "v2_trajectory",
                    "encoder": {
                        "architecture": "structured_dual_v2",
                        "preset": "v2_tiny",
                        "dimension": 64,
                        "num_heads": 4,
                        "dim_feedforward": 128,
                        "n_d1_layers": 1,
                        "n_d2_layers": 1,
                        "use_rel_bias": True,
                        "cand_self_attn": True,
                        "head_type": "factorized",
                        "enable_early_shape_hint": False,
                        "rope_base": 10000.0,
                        "load_from": None,
                    },
                    "decoder": asdict(GlobalActionDecoderConfig()),
                    "optimizer": asdict(AdamWOptimizerConfig(learning_rate=1e-3)),
                    "rewrite_rooms": None,
                    "rewrite_grades": None,
                    "initial_model_prefix": None,
                    "initial_model_index": None,
                    "candidate_feature_workers": 0,
                    "prefetch_batches": 0,
                    "spool_cache_dir": spool_dir,
                    "spool_num_buckets": 2,
                    "spool_max_bucket_bytes": 65536,
                    "batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "max_gradient_norm": 1.0,
                    "snapshot_interval": 0,
                    "next_event_weight": 0.0,
                    "use_next_event_head": False,
                    "use_final_rank_head": False,
                    "final_rank_weight": 0.0,
                    "allow_unlabeled": False,
                    "allow_incomplete": False,
                    "label_smoothing": 0.0,
                    "start_new_epoch": False,
                    "suit_augmentation": False,
                    "aug_seed": 1337,
                    "sampler_seed": 42,
                    "max_steps": None,
                    "max_rounds": None,
                    "resume_from": None,
                    "drop_last": False,
                    "prepare_spool_only": True,
                    "ddp_timeout_seconds": 60,
                    "verify_source_per_rank": False,
                    "max_nonfinite_steps": None,
                    "max_consecutive_nonfinite_steps": 32,
                    "require_optimizer_progress": True,
                }
            )
            prep_res = run_v2_trajectory_bc(
                cfg, world_size=1, rank=0, local_rank=0, device=cpu, dtype=f32, amp_dtype=f32
            )
            self.assertEqual(prep_res["status"], "spool_prepared")
            self.assertTrue(any(spool_dir.glob("*/meta.json")))
            self.assertGreater(prep_res["num_rounds"], 0)
            cfg_bad_ws = copy.deepcopy(cfg)
            with self.assertRaises(ValueError):
                run_v2_trajectory_bc(
                    cfg_bad_ws, world_size=2, rank=0, local_rank=0, device=cpu, dtype=f32, amp_dtype=f32
                )

            # 7. Audit strict mode gates & <1e-6 float tolerance constant
            self.assertEqual(AUDIT_FLOAT_TOL, 1e-6)
            with self.assertRaises(ValueError):
                audit_main(["--data", str(bc_p), "--steps", "100", "--ref-steps", "100", "--strict", "--harvest-categories"])
            with self.assertRaises(ValueError):
                audit_main(["--data", str(bc_p), "--steps", "10000", "--ref-steps", "10000", "--strict", "--harvest-categories", "--allow-unverified-categories"])

    # ------------------------------------------------------------------
    # 19. Deep-dive Codex fixes: RL temporal ordering & repair tool,
    #     GRP decimal payoffs & true round-start reconstruction, sharded
    #     stream checkpoints, O(B) Fisher-Yates sampling, parallel spool
    #     determinism, schedule SHA-256, CQL temp stability, BC use_zero
    # ------------------------------------------------------------------
    def test_19_rl_ordering_grp_sharded_ckpt_and_scaling_fixes(self):
        import importlib.util
        from kanachan.nn.structured_iql import quantile_cql_loss
        from kanachan.training.grp import (
            FrozenGRP,
            FrozenGRPPBRSReward,
            PureStateGRP,
            _reconstruct_round_start_numeric_ints,
            load_frozen_grp,
            save_frozen_grp,
        )
        from kanachan.training.iql.joint_v2 import (
            load_joint_iql_checkpoint,
            save_joint_iql_checkpoint,
        )
        from kanachan.training.iql.streaming_v2 import _CompactTransitionReservoir
        import tools.repair_rl_ordering as repair_mod
        from tools.repair_rl_ordering import process_rl_file

        self.assertEqual(repair_mod.MAX_NUM_ACTIVE_SPARSE_FEATURES, MAX_NUM_ACTIVE_SPARSE_FEATURES)
        self.assertEqual(repair_mod.NUM_TYPES_OF_SPARSE_FEATURES, NUM_TYPES_OF_SPARSE_FEATURES)
        self.assertEqual(repair_mod.MAX_LENGTH_OF_PROGRESSION_FEATURES, MAX_LENGTH_OF_PROGRESSION_FEATURES)
        self.assertEqual(repair_mod.MAX_NUM_ACTION_CANDIDATES, MAX_NUM_ACTION_CANDIDATES)

        cpu = torch.device("cpu")
        f32 = torch.float32

        # 1. bin/annotation/rl/rl.py sorts left_tiles descending (-left_tiles) and is_own_turn ascending
        rl_spec = importlib.util.spec_from_file_location(
            "kanachan_bin_rl_conv", REPO_ROOT / "bin" / "annotation" / "rl" / "rl.py"
        )
        assert rl_spec is not None and rl_spec.loader is not None
        rl_conv = importlib.util.module_from_spec(rl_spec)
        rl_spec.loader.exec_module(rl_conv)

        closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
        sp_skip = _make_sparse(seat=0, chang=0, ju=0, left=52, doras=(1,), closed37=closed, zimo=None, tonpuusen=True, pad=False)
        sp_draw = _make_sparse(seat=0, chang=0, ju=0, left=51, doras=(1,), closed37=closed, zimo=32, tonpuusen=True, pad=False)
        nu_s = "0,0,25000,25000,25000,25000"
        pr_same = "0,453"  # kamicha (seat 3) discard of 1m (chiable via 2m+3m -> action 222)
        k_skip = rl_conv._get_annotation_key("g-ord", ",".join(map(str, sp_skip)), nu_s, pr_same, "221,222")
        k_draw = rl_conv._get_annotation_key("g-ord", ",".join(map(str, sp_draw)), nu_s, pr_same, "4,44,84,130")
        self.assertLess(k_skip, k_draw)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Reversed RL trajectory: draw(left=51) wrongly placed before skip(left=52)
            res_eog = "0,0,0,0,0,0,25000,25000,25000,25000,25000,25000,25000,25000"
            rev_rl = root / "reversed.rl.tsv"
            rev_rl.write_text(
                "\t".join([
                    "g-rev", ",".join(map(str, sp_draw)), nu_s, pr_same, "4,44,84,130", "0",
                    ",".join(map(str, sp_skip)), nu_s, pr_same, "221,222",
                ]) + "\n"
                + "\t".join([
                    "g-rev", ",".join(map(str, sp_skip)), nu_s, pr_same, "221,222", "0",
                    "5", res_eog,
                ]) + "\n",
                encoding="utf-8",
            )
            # StreamingIQLDataset rejects reversed RL ordering fail-closed
            with self.assertRaises(RuntimeError):
                with StreamingIQLDataset(rev_rl, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0) as ds_bad:
                    _ = list(ds_bad)

            # tools/repair_rl_ordering.py detects & repairs reversed transitions cleanly, writing real gzip
            chk_rep = process_rl_file(rev_rl, output_path=None)
            self.assertEqual(chk_rep["reordered_pairs"], 1)
            self.assertEqual(chk_rep["observer_trajectories"], 1)
            with self.assertRaises(ValueError):
                process_rl_file(rev_rl, output_path=rev_rl)
            fixed_rl = root / "fixed.rl.tsv.gz"
            fix_rep = process_rl_file(rev_rl, output_path=fixed_rl)
            self.assertEqual(fix_rep["reordered_pairs"], 1)
            self.assertEqual(fix_rep["rows"], 2)
            self.assertEqual(fix_rep["observer_trajectories"], 1)
            self.assertEqual(fixed_rl.read_bytes()[:2], b"\x1f\x8b")
            rechk_rep = process_rl_file(fixed_rl, output_path=None)
            self.assertEqual(rechk_rep["reordered_pairs"], 0)
            with StreamingIQLDataset(fixed_rl, batch_size=2, reservoir_size=16, warmup_transitions=1, max_prefetch=0) as ds_ok:
                b_ok = ds_ok.next_batch()
                self.assertIsNotNone(b_ok)

            # Repair tool --check-only rejects corrupted next_* continuity, empty files, and bad round_summary
            # while supporting real multi-code CSV round summaries (double ron & exhaustive draw) on 12-col & 8-col rows
            sp_r2 = _make_sparse(seat=0, chang=0, ju=1, left=60, doras=(1,), closed37=closed, zimo=32, tonpuusen=True, pad=False)
            res_eor_mc = "0,0,0,0,0,0,25000,25000,25000,25000"
            multi_summary_rl = root / "multi_summary.rl.tsv.tmp"  # also verifies .tmp input is not truncated!
            multi_summary_rl.write_text(
                "\t".join([
                    "g-mc", ",".join(map(str, sp_draw)), nu_s, pr_same, "4,44,84,130", "0",
                    ",".join(map(str, sp_skip)), nu_s, pr_same, "221,222",
                ]) + "\n"
                + "\t".join([
                    "g-mc", ",".join(map(str, sp_skip)), nu_s, pr_same, "221,222", "0",
                    ",".join(map(str, sp_r2)), nu_s, "0", "4,44,84,130",
                    "4,11", res_eor_mc,  # 12-col multi-code EOR summary (double ron on same loser)
                ]) + "\n"
                + "\t".join([
                    "g-mc", ",".join(map(str, sp_r2)), nu_s, "0", "4,44,84,130", "0",
                    "16,19,22,25", res_eog,  # 8-col multi-code terminal summary (exhaustive draw)
                ]) + "\n",
                encoding="utf-8",
            )
            multi_out = root / "multi_summary.rl.tsv"
            mc_rep = process_rl_file(multi_summary_rl, output_path=multi_out)
            self.assertEqual(mc_rep["reordered_pairs"], 1)
            self.assertEqual(mc_rep["rows"], 3)
            self.assertTrue(multi_summary_rl.is_file() and multi_summary_rl.stat().st_size > 0)
            out_lines_mc = multi_out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(out_lines_mc[1].split("\t")[10], "4,11")
            self.assertEqual(out_lines_mc[2].split("\t")[6], "16,19,22,25")
            for bad_rs in ("29", "-1", "0,1,2,3,4,5,6,7"):
                bad_rs_rl = root / f"bad_rs_{bad_rs.replace(',', '_')}.rl.tsv"
                bad_rs_rl.write_text(
                    "\t".join([
                        "g-brs", ",".join(map(str, sp_r2)), nu_s, "0", "4,44,84,130", "0",
                        bad_rs, res_eog,
                    ]) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    process_rl_file(bad_rs_rl, output_path=None)

            empty_rl = root / "empty.rl.tsv"
            empty_rl.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                process_rl_file(empty_rl, output_path=None)
            bad_next_rl = root / "bad_next.rl.tsv"
            bad_next_rl.write_text(
                "\t".join([
                    "g-bad", ",".join(map(str, sp_skip)), nu_s, pr_same, "221,222", "0",
                    ",".join(map(str, sp_skip)), nu_s, pr_same, "221,222",  # mismatched next != row 1
                ]) + "\n"
                + "\t".join([
                    "g-bad", ",".join(map(str, sp_draw)), nu_s, pr_same, "4,44,84,130", "0",
                    "5", res_eog,
                ]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                process_rl_file(bad_next_rl, output_path=None)

            # 2. GRP decimal rank_payoffs FP32 canonicalization + uncalibrated save/reload gate
            dec_payoffs = (1.1, 0.1, -0.3, -0.9)
            grp_m = PureStateGRP(rank_payoffs=dec_payoffs)
            f_grp = FrozenGRP(grp_m, None, require_gate=False)
            grp_p = root / "decimal_grp.pt"
            save_frozen_grp(grp_p, f_grp)
            loaded_grp = load_frozen_grp(grp_p, require_gate=False)
            self.assertEqual(loaded_grp.ruleset_sha256, f_grp.ruleset_sha256)
            self.assertEqual(loaded_grp.grp_sha256, f_grp.grp_sha256)
            with self.assertRaises(ValueError):
                load_frozen_grp(grp_p, require_gate=True)

            # Round-start numeric reconstruction undoes pre-decision riichi stick shift
            rec_nu = _reconstruct_round_start_numeric_ints(
                0,
                [0, 1, 24000, 25000, 25000, 25000],
                [-1000, 1000, 0, 0, 0, 0, 24000, 26000, 25000, 25000],
                allow_fallback=False,
            )
            self.assertEqual(rec_nu, [0, 0, 25000, 25000, 25000, 25000])

            # 3. Sharded IQL stream checkpoint with generation IDs + single-load + overwrite + tamper rejection
            valid_rl = root / "shard_test.rl.tsv"
            valid_rl.write_text(
                "".join(_make_rl_game_lines(seat=0, uuid="sh-0") + _make_rl_game_lines(seat=1, uuid="sh-1")),
                encoding="utf-8",
            )
            with StreamingIQLDataset(
                valid_rl, batch_size=2, reservoir_size=16, warmup_transitions=2, max_prefetch=0
            ) as ds_sh:
                _ = ds_sh.next_batch()
                s_state = ds_sh.state_dict()
            mod_sh = JointStructuredIQLModule(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=cpu, dtype=f32
            )
            opt_sh = build_joint_iql_optimizer(mod_sh, base_lr=1e-3, weight_decay=0.01)
            rec_sh = build_joint_iql_recipe(mod_sh, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            sh_dir = root / "sh_ckpt"
            sh_ckpt = save_joint_iql_checkpoint(
                sh_dir, mod_sh, opt_sh, step=1, cursor=1, recipe=rec_sh,
                stream_state=s_state, shard_stream_states=True,
            )
            main_payload = torch.load(sh_ckpt, map_location="cpu", weights_only=True)
            self.assertIsNone(main_payload["stream_state_by_rank"])
            self.assertEqual(len(main_payload["stream_state_shards"]), 1)
            shard_file_1 = sh_dir / main_payload["stream_state_shards"][0]["filename"]
            self.assertTrue(shard_file_1.is_file())
            self.assertTrue(main_payload["stream_state_shards"][0].get("generation"))
            # Unrelated sibling shard must NOT be deleted when overwriting step 1
            unrelated_shard = sh_dir / "joint-iql-1.otherjob1234.stream.rank0.pt"
            unrelated_shard.write_bytes(b"unrelated")
            # Overwriting same step creates a new generation shard and cleans up ONLY the superseded shard
            sh_ckpt2 = save_joint_iql_checkpoint(
                sh_dir, mod_sh, opt_sh, step=1, cursor=1, recipe=rec_sh,
                stream_state=s_state, shard_stream_states=True,
            )
            main_payload2 = torch.load(sh_ckpt2, map_location="cpu", weights_only=True)
            shard_file_2 = sh_dir / main_payload2["stream_state_shards"][0]["filename"]
            self.assertNotEqual(shard_file_1.name, shard_file_2.name)
            self.assertFalse(shard_file_1.exists())
            self.assertTrue(shard_file_2.is_file())
            self.assertTrue(unrelated_shard.is_file())
            restored_ss: list[Any] = []
            load_joint_iql_checkpoint(
                sh_ckpt2, mod_sh, opt_sh, expected_recipe=rec_sh,
                stream_state_out=restored_ss, preloaded_payload=main_payload2,
            )
            self.assertEqual(len(restored_ss), 1)
            self.assertEqual(restored_ss[0]["reservoir"]["length"], s_state["reservoir"]["length"])
            # Mismatched generation in main checkpoint metadata must fail ValueError even with intact shard
            bad_gen_payload = dict(main_payload2)
            bad_gen_payload["stream_state_shards"] = [
                {**main_payload2["stream_state_shards"][0], "generation": "deadbeef0000"}
            ]
            with self.assertRaises(ValueError):
                load_joint_iql_checkpoint(
                    sh_ckpt2, mod_sh, opt_sh, expected_recipe=rec_sh,
                    stream_state_out=[], preloaded_payload=bad_gen_payload,
                )
            # Tampering active shard file must fail SHA-256 check
            raw_b = bytearray(shard_file_2.read_bytes())
            raw_b[0] ^= 0xFF
            shard_file_2.write_bytes(bytes(raw_b))
            with self.assertRaises(RuntimeError):
                load_joint_iql_checkpoint(
                    sh_ckpt2, mod_sh, opt_sh, expected_recipe=rec_sh, stream_state_out=[]
                )

            # 4. O(batch_size) sparse Fisher-Yates reservoir sampling uniqueness & determinism
            res = _CompactTransitionReservoir(128)
            g_in = torch.Generator(device="cpu").manual_seed(11)
            dummy_game = {
                "sp": torch.zeros((100, MAX_NUM_ACTIVE_SPARSE_FEATURES), dtype=torch.int16),
                "nu": torch.zeros((100, NUM_NUMERIC_FEATURES), dtype=torch.int32),
                "pr": torch.zeros((100, MAX_LENGTH_OF_PROGRESSION_FEATURES), dtype=torch.int16),
                "ca": torch.zeros((100, MAX_NUM_ACTION_CANDIDATES), dtype=torch.int16),
                "act": torch.arange(100, dtype=torch.uint8),
                "nsp": torch.zeros((100, MAX_NUM_ACTIVE_SPARSE_FEATURES), dtype=torch.int16),
                "nnu": torch.zeros((100, NUM_NUMERIC_FEATURES), dtype=torch.int32),
                "npr": torch.zeros((100, MAX_LENGTH_OF_PROGRESSION_FEATURES), dtype=torch.int16),
                "nca": torch.zeros((100, MAX_NUM_ACTION_CANDIDATES), dtype=torch.int16),
                "reward": torch.zeros((100,), dtype=torch.float32),
                "discount": torch.ones((100,), dtype=torch.float32),
                "done": torch.zeros((100,), dtype=torch.bool),
                "eog": torch.zeros((100,), dtype=torch.bool),
                "final_rank": torch.zeros((100,), dtype=torch.int8),
                "final_rank_weight": torch.full((100,), 0.01),
                "mc_return": torch.zeros(100),
            }
            res.ingest_game(dummy_game, g_in)
            g_s1 = torch.Generator(device="cpu").manual_seed(99)
            g_s2 = torch.Generator(device="cpu").manual_seed(99)
            b1 = res.sample_batch(8, g_s1)
            b2 = res.sample_batch(8, g_s2)
            torch.testing.assert_close(b1["act"], b2["act"])
            self.assertEqual(len(set(b1["act"].tolist())), 8)

            # 5. Parallel BC spooling matches single-thread ordered_sample_sha256 + schedule SHA-256 & bounds
            bc_p = root / "par.bc.tsv"
            bc_p.write_text(
                "".join(_make_bc_tonpuusen_lines("p-0") + _make_bc_tonpuusen_lines("p-1")),
                encoding="utf-8",
            )
            with (
                SpoolingRoundBCDataSource(bc_p, cache_dir=root / "sp1", num_hash_buckets=4, spool_workers=1) as s1,
                SpoolingRoundBCDataSource(bc_p, cache_dir=root / "sp2", num_hash_buckets=4, spool_workers=2) as s2,
            ):
                self.assertEqual(s1.ordered_sample_sha256, s2.ordered_sample_sha256)
                samp = s1.create_sampler(batch_size=2, seed=42, rank=0, world_size=1)
                try:
                    bad_st = dict(samp.state_dict(), cursor=len(samp) + 5)
                    with self.assertRaises(ValueError):
                        samp.load_state_dict(bad_st)
                    bad_ep = dict(samp.state_dict(), epoch=-1)
                    with self.assertRaises(ValueError):
                        samp.load_state_dict(bad_ep)
                finally:
                    samp.close()

            # 6. decoder1_lr_scale validation & tiny cql_temperature FP32 forward/backward stability + lower bound
            with self.assertRaises(ValueError):
                mod_sh.parameter_groups(base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=-0.1)
            qq = (torch.randn((2, MAX_NUM_ACTION_CANDIDATES, 8), dtype=f32) * 10.0).requires_grad_(True)
            cands_q = torch.full((2, MAX_NUM_ACTION_CANDIDATES), PAD_ACTION_ID, dtype=torch.int32)
            cands_q[:, :4] = torch.tensor([[4, 44, 84, 130]] * 2, dtype=torch.int32)
            loss_tiny_t, _ = quantile_cql_loss(
                qq, cands_q, torch.zeros((2,), dtype=torch.int64), torch.zeros((2,), dtype=f32),
                alpha=0.1, temperature=1e-6,
            )
            self.assertTrue(torch.isfinite(loss_tiny_t).item())
            loss_tiny_t.backward()
            self.assertIsNotNone(qq.grad)
            self.assertTrue(torch.isfinite(qq.grad).all().item())
            with self.assertRaises(ValueError):
                quantile_cql_loss(
                    qq.detach(), cands_q, torch.zeros((2,), dtype=torch.int64), torch.zeros((2,), dtype=f32),
                    alpha=0.1, temperature=1e-50,
                )

    # ------------------------------------------------------------------
    # 20. Adversarial audit fixes: GRP __main__, IQL warmup/prefill &
    #     sync rollback & stateful plugin, BC completeness/in-memory/spool
    #     isolation, FP16 reward_weights safety, Ryuuiisou perm, manifest
    # ------------------------------------------------------------------
    def test_20_adversarial_audit_fixes(self):
        from kanachan.simulation.run import _parse_arguments
        from kanachan.nn.structured_dual_decoder import _decoder_weight_signature
        from kanachan.structured_v2 import permute_raw_four_fields
        from kanachan.training.bc.trajectory_v2 import (
            InMemoryRoundBCDataSource,
            _compute_in_memory_rounds_sha256,
            build_round_trajectories_from_raw,
        )
        from kanachan.training.core.dataset_fingerprint import (
            resolve_dataset_source_with_manifest,
        )
        from tools.repair_rl_ordering import process_rl_file

        cpu = torch.device("cpu")
        f32 = torch.float32

        for alias in ("bfloat16", "bf16"):
            argv = [
                "run", "--baseline-model", "a", "--proposed-model", "b",
                "--baseline-grade", "0", "--proposed-grade", "0", "--room", "gold",
                "--dtype", alias,
            ]
            with mock.patch.object(sys, "argv", argv):
                self.assertEqual(_parse_arguments().dtype, alias)

        # 1. python -m kanachan.training.grp actually executes CLI entrypoint
        grp_help = subprocess.run(
            [sys.executable, "-B", "-m", "kanachan.training.grp", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(grp_help.returncode, 0, grp_help.stderr)
        self.assertIn("--rank-payoffs", grp_help.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 2. StreamingIQLDataset default warmup == reservoir_size + prefill_full_pass + sync rollback
            rl_2g = root / "two_games.rl.tsv"
            rl_2g.write_text(
                "".join(_make_rl_game_lines(seat=0, uuid="tw-0") + _make_rl_game_lines(seat=1, uuid="tw-1")),
                encoding="utf-8",
            )
            with StreamingIQLDataset(
                rl_2g, batch_size=2, reservoir_size=16, warmup_transitions=None, max_prefetch=0, prefill_full_pass=True
            ) as ds_def:
                self.assertEqual(ds_def.warmup_transitions, 16)
                b_first = ds_def.next_batch()
                self.assertIsNotNone(b_first)
                self.assertTrue(ds_def._eof)
                self.assertEqual(ds_def.pass_transitions_seen, 6)

            with self.assertRaisesRegex(ValueError, "reservoir_size >= batch_size"):
                StreamingIQLDataset(
                    rl_2g, batch_size=4, reservoir_size=3, prefill_full_pass=True, drop_last=True
                )

            # N=6, M=3. A short final batch caps first-pass draws at M.
            with StreamingIQLDataset(
                rl_2g, batch_size=2, reservoir_size=3, max_prefetch=0, prefill_full_pass=True
            ) as small:
                raw_first, undo = small._produce_next_raw_with_rollback()
                self.assertEqual(small._reservoir.total_seen, 6)
                self.assertEqual(small.pass_target_batches, 2)
                self.assertEqual(undo["undos"], [])
                small._rollback_snapshot(undo)
                self.assertEqual((small._reservoir.length, small._reservoir.total_seen), (0, 0))
                retry, _ = small._produce_next_raw_with_rollback()
                for key, value in raw_first.items():
                    torch.testing.assert_close(retry[key], value)
                self.assertEqual(small.next_batch().batch_size[0], 1)
                self.assertIsNone(small.next_batch())
                small.reset_pass()
                self.assertEqual(len(list(small)), 3)
                self.assertEqual(small._reservoir.total_seen, 12)

                # Force a replacement, then fail after writing the first fields.
                res = small._reservoir
                before = res.state_dict()
                broken = {k: v[:1].clone() for k, v in before["buffers"].items()}
                broken["sp"].fill_(123)
                del broken["discount"]
                with mock.patch.object(torch, "randint", return_value=torch.tensor([0])):
                    with self.assertRaises(KeyError):
                        res.ingest_game(broken, small._ingest_rng)
                self.assertEqual(res.total_seen, before["total_seen"])
                for key, value in before["buffers"].items():
                    torch.testing.assert_close(res._bufs[key][:res.length], value)

            # Sync max_prefetch=0 rollback when _build_tensordict_batch raises
            with StreamingIQLDataset(
                rl_2g, batch_size=2, reservoir_size=16, warmup_transitions=2, max_prefetch=0
            ) as ds_rb:
                orig_build = ds_rb._build_tensordict_batch
                ds_rb._build_tensordict_batch = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    ds_rb.next_batch()
                self.assertEqual(ds_rb.pass_batches_emitted, 0)
                self.assertEqual(ds_rb._reservoir.length, 0)
                ds_rb._build_tensordict_batch = orig_build
                self.assertIsNotNone(ds_rb.next_batch())

            # Stateful reward plugin with state_dict/load_state_dict rolls back identically under prefetch
            class _StatefulReward:
                def __init__(self) -> None:
                    self.calls = 0
                    self.nested = [torch.zeros(1)]

                def state_dict(self) -> dict[str, Any]:
                    return {"calls": self.calls, "nested": self.nested}

                def load_state_dict(self, st: dict[str, Any]) -> None:
                    self.calls = int(st["calls"])
                    self.nested = st["nested"]

                def __call__(self, episode: TensorDict, contiguous: bool) -> None:
                    self.calls += 1
                    self.nested[0].add_(1)
                    n = int(episode.size(0))
                    episode["next", "done"] = episode["next", "end_of_game"].bool().clone()
                    episode["next", "reward"] = torch.full((n,), float(self.calls), dtype=torch.float32)

            rf1 = _StatefulReward()
            rf2 = _StatefulReward()
            with StreamingIQLDataset(
                rl_2g, batch_size=2, reservoir_size=16, warmup_transitions=2,
                reward_fn=rf1, max_prefetch=2,
            ) as ds_s1:
                _ = ds_s1.next_batch()
                snap_st = ds_s1.state_dict()
                saved_tensor = snap_st["reward_fn_state"]["nested"][0]
                frozen_value = saved_tensor.clone()
                rem1 = [ds_s1.next_batch() for _ in range(2)]
            with StreamingIQLDataset(
                rl_2g, batch_size=2, reservoir_size=16, warmup_transitions=2,
                reward_fn=rf2, max_prefetch=2,
            ) as ds_s2:
                torch.testing.assert_close(saved_tensor, frozen_value)
                with self.assertRaisesRegex(ValueError, "reward_fn_state"):
                    ds_s2.load_state_dict({k: v for k, v in snap_st.items() if k != "reward_fn_state"})
                ds_s2.load_state_dict(snap_st)
                rem2 = [ds_s2.next_batch() for _ in range(2)]
                torch.testing.assert_close(saved_tensor, frozen_value)
            for b1, b2 in zip(rem1, rem2, strict=True):
                torch.testing.assert_close(b1["next", "reward"], b2["next", "reward"])

            for field in ("reward", "discount"):
                for invalid in ("matrix", "infinite"):
                    def _invalid_reward(episode, contiguous):
                        n = episode.size(0)
                        episode["next", "reward"] = torch.zeros(n)
                        episode["next", field] = (
                            torch.zeros(n, 1) if invalid == "matrix" else torch.full((n,), float("inf"))
                        )

                    with StreamingIQLDataset(
                        rl_2g, batch_size=2, reservoir_size=3, reward_fn=_invalid_reward, max_prefetch=0
                    ) as invalid_ds:
                        with self.assertRaisesRegex(RuntimeError, f"next.{field}"):
                            invalid_ds.next_batch()
                        self.assertEqual(invalid_ds._reservoir.total_seen, 0)

            # 3. BC completeness rejects SKIP masquerading as missing dahai AND wrong Ron deal-in source
            good_bc = _make_bc_tonpuusen_lines("cmp-0")
            # Replace seat 0 dahai action with SKIP (221) while keeping same progression=(0,)
            bad_skip_lines = list(good_bc)
            c0 = bad_skip_lines[0].rstrip("\r\n").split("\t")
            c0[4] = "221"
            c0[5] = "0"
            bad_skip_lines[0] = "\t".join(c0) + "\n"
            p_skip = root / "bad_skip.bc.tsv"
            p_skip.write_text("".join(bad_skip_lines), encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_bc_rounds(p_skip, allow_incomplete=False)

            bad_ron_lines = list(good_bc)
            c1 = bad_ron_lines[1].rstrip("\r\n").split("\t")
            c1[4] = "543"  # wrong source (shimocha instead of kamicha=545)
            c1[5] = "0"
            bad_ron_lines[1] = "\t".join(c1) + "\n"
            p_ron = root / "bad_ron.bc.tsv"
            p_ron.write_text("".join(bad_ron_lines), encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_bc_rounds(p_ron, allow_incomplete=False)

            for kind in ("riichi", "duplicate", "wrong_actor"):
                corrupted = [line.rstrip("\n").split("\t") for line in good_bc]
                if kind == "riichi":
                    corrupted[0][4] = "4,44,84,131"
                elif kind == "duplicate":
                    for row in corrupted[:2]:
                        row[6] = "7,7"
                else:
                    # Winner 1 claims seat 2 (code 8, action 543), but seat 0 discarded.
                    for row in corrupted[:2]:
                        row[6] = "8"
                    corrupted[1][4] = "543"
                p_invalid = root / f"bad_{kind}.bc.tsv"
                p_invalid.write_text("".join("\t".join(row) + "\n" for row in corrupted), encoding="utf-8")
                with self.assertRaises(ValueError):
                    parse_bc_rounds(p_invalid, allow_incomplete=False)

            # 4. build_round_trajectories_from_raw rejects mixed observer seats & sets uuid/observer_seat
            closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
            sp_mix = torch.tensor(
                [_make_sparse(seat=k % 2, left=48 - k, doras=(1,), closed37=closed, zimo=32) for k in range(2)],
                dtype=torch.int32,
            )
            nu_mix = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]] * 2, dtype=torch.int32)
            pr_mix = torch.tensor([_pad_prog([_dahai(1, 35)]), _pad_prog([_dahai(1, 35), _dahai(2, 35)])], dtype=torch.int32)
            ca_mix = torch.tensor([_pad_cands([4, 44, 84, 130])] * 2, dtype=torch.int32)
            act_mix = torch.tensor([0, 1], dtype=torch.long)
            with self.assertRaises(ValueError):
                build_round_trajectories_from_raw(sp_mix, nu_mix, pr_mix, ca_mix, act_mix, ["g0", "g0"])

            # 5. parse_bc_rounds returns InMemoryRoundBCDataSource with reward_weights & content hash enforcement
            ok_bc_p = root / "ok_mem.bc.tsv"
            ok_bc_p.write_text("".join(good_bc), encoding="utf-8")
            custom_rds = parse_bc_rounds(ok_bc_p, reward_weights=(2.0, 0.5, -0.5, -2.0))
            self.assertIsInstance(custom_rds, InMemoryRoundBCDataSource)
            default_m = TrajectoryBCModel(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
                n_d1_layers=1, n_d2_layers=1, device=cpu, dtype=f32,
            )
            default_opt = torch.optim.AdamW(adamw_parameter_groups(default_m, 0.01), lr=1e-3)
            with self.assertRaises(ValueError):
                train_trajectory_bc_steps(default_m, custom_rds, default_opt, batch_size=2, max_steps=1, device=cpu)
            # Even stripping to a bare Python list must still be caught via global_feats[44:48]!
            with self.assertRaises(ValueError):
                train_trajectory_bc_steps(default_m, list(custom_rds), default_opt, batch_size=2, max_steps=1, device=cpu)

            live_rounds = parse_bc_rounds(ok_bc_p)
            old_digest = live_rounds.ordered_sample_sha256
            live_rounds[0].v2_cand_dyn[0, 0, 0] += 1
            self.assertNotEqual(_compute_in_memory_rounds_sha256(live_rounds), old_digest)
            with self.assertRaisesRegex(ValueError, "ordered_sample_sha256"):
                train_trajectory_bc_steps(
                    default_m, live_rounds, default_opt, batch_size=2, max_steps=1, device=cpu,
                    recipe={"ordered_sample_sha256": old_digest},
                )

            # 6. Versioned BC spool cache dirs isolate concurrent/distinct datasets sharing cache root
            bc_a = root / "a.bc.tsv"
            bc_b = root / "b.bc.tsv"
            bc_a.write_text("".join(_make_bc_tonpuusen_lines("va-0")), encoding="utf-8")
            bc_b.write_text("".join(_make_bc_tonpuusen_lines("vb-0")), encoding="utf-8")
            shared_root = root / "shared_cache_root"
            with (
                SpoolingRoundBCDataSource(bc_a, cache_dir=shared_root, num_hash_buckets=2) as sa,
                SpoolingRoundBCDataSource(bc_b, cache_dir=shared_root, num_hash_buckets=2) as sb,
            ):
                self.assertNotEqual(sa.cache_dir, sb.cache_dir)
                self.assertEqual(sa.cache_dir.parent, shared_root)
                self.assertEqual(sb.cache_dir.parent, shared_root)
                with (
                    SpoolingRoundBCDataSource(bc_a, cache_dir=shared_root, num_hash_buckets=4) as sc,
                    SpoolingRoundBCDataSource(
                        bc_a, cache_dir=shared_root, num_hash_buckets=2, max_bucket_bytes=1 << 20
                    ) as sd,
                    SpoolingRoundBCDataSource(bc_a, cache_dir=shared_root, num_hash_buckets=2) as reused,
                ):
                    self.assertEqual(len({sa.cache_dir, sc.cache_dir, sd.cache_dir}), 3)
                    self.assertEqual(reused.cache_dir, sa.cache_dir)
                    self.assertEqual(sa.ordered_sample_sha256, sc.ordered_sample_sha256)
                with SpoolingRoundBCDataSource(
                    bc_a, cache_dir=shared_root, num_hash_buckets=2, reuse_cache=False
                ) as rebuilt:
                    self.assertNotEqual(sa.cache_dir, rebuilt.cache_dir)
                    self.assertTrue(sa.meta_path.is_file())
                    self.assertEqual(sa.get_rounds([0])[0].uuid, rebuilt.get_rounds([0])[0].uuid)
                    with rebuilt.create_sampler(batch_size=2) as disk_sampler:
                        good = disk_sampler.state_dict()
                        with mock.patch.object(disk_sampler, "_ensure_epoch_schedule") as schedule:
                            for change in ({"epoch": -1}, {"epoch": 1.5}, {"cursor": len(disk_sampler) + 1}):
                                with self.assertRaises(ValueError):
                                    disk_sampler.load_state_dict({**good, **change})
                            schedule.assert_not_called()
                        self.assertEqual(disk_sampler.state_dict(), good)
                    with mock.patch.object(
                        SpoolingRoundBCDataSource, "_build_disk_cache_files", side_effect=OSError("failed build")
                    ), self.assertRaisesRegex(OSError, "failed build"):
                        SpoolingRoundBCDataSource(
                            bc_a, cache_dir=shared_root, num_hash_buckets=2, reuse_cache=False
                        )
                    with SpoolingRoundBCDataSource(bc_a, cache_dir=shared_root, num_hash_buckets=2) as after:
                        self.assertEqual(after.cache_dir, rebuilt.cache_dir)

            # 7. FP16 global_proj safe with large reward_weights & weight generation invalidates KVCache sig
            m_fp16 = StructuredDualDecoder(
                preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128,
                n_d1_layers=1, n_d2_layers=1, reward_weights=(100000.0, 0.0, 0.0, -100000.0),
                device=cpu, dtype=f32,
            )
            sig_before = _decoder_weight_signature(m_fp16.decoder1, m_fp16.decoder1.rope_base)
            parent = torch.nn.Sequential(m_fp16)
            old_generation = m_fp16.decoder1._weight_generation
            parent.load_state_dict(parent.state_dict())
            self.assertEqual(m_fp16.decoder1._weight_generation, old_generation + 1)
            sig_after = _decoder_weight_signature(m_fp16.decoder1, m_fp16.decoder1.rope_base)
            self.assertNotEqual(sig_before, sig_after)

            m_fp16.eval()
            proj = m_fp16.decoder2.global_proj
            with torch.no_grad():
                # Large inputs, small finite outputs. Premature narrowing gives inf/NaN.
                proj.weight.zero_()
                proj.bias.zero_()
                proj.weight[:, 44] = 2.0 ** -16
                with torch.autocast(device_type="cpu", dtype=torch.float16):
                    amp_out = m_fp16(sp_mix, nu_mix, pr_mix, ca_mix, return_dict=True)
                m_fp16.half()
                half_out = m_fp16(sp_mix, nu_mix, pr_mix, ca_mix, return_dict=True)
                for key in ("h_global", "h_val", "h_cand"):
                    self.assertTrue(torch.isfinite(amp_out[key]).all())
                    self.assertTrue(torch.isfinite(half_out[key]).all())
                proj.weight[:, 44] = 2.0
                with self.assertRaisesRegex(FloatingPointError, "global projection"):
                    m_fp16(sp_mix, nu_mix, pr_mix, ca_mix)

            # 8. Unconditional left_tiles check across growing progression in repair_rl_ordering
            sp_l50 = _make_sparse(seat=0, chang=0, ju=0, left=50, doras=(1,), closed37=closed, zimo=32, tonpuusen=True, pad=False)
            sp_l55 = _make_sparse(seat=0, chang=0, ju=0, left=55, doras=(1,), closed37=closed, zimo=32, tonpuusen=True, pad=False)
            nu_s = "0,0,25000,25000,25000,25000"
            res_eog = "0,0,0,0,0,0,25000,25000,25000,25000,25000,25000,25000,25000"
            bad_lt = root / "bad_lt.rl.tsv"
            bad_lt.write_text(
                "\t".join([
                    "g-lt", ",".join(map(str, sp_l50)), nu_s, "0", "4,44,84,130", "0",
                    ",".join(map(str, sp_l55)), nu_s, "0,5", "4,44,84,130",
                ]) + "\n"
                + "\t".join([
                    "g-lt", ",".join(map(str, sp_l55)), nu_s, "0,5", "4,44,84,130", "0",
                    "5", res_eog,
                ]) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                process_rl_file(bad_lt, output_path=None)

            # 9. Manifest Windows relative subpath + hyphenated split + manifest-less split mismatch
            ds_win_dir = root / "win_ds"
            (ds_win_dir / "shards").mkdir(parents=True)
            win_f = ds_win_dir / "shards" / "train-0001.bc.tsv"
            win_f.write_text("".join(good_bc), encoding="utf-8")
            (ds_win_dir / "dataset.json").write_text(
                json.dumps({"files": {"train": {"bc": {"path": "shards\\train-0001.bc.tsv"}}}}),
                encoding="utf-8",
            )
            resolved_w, _ = resolve_dataset_source_with_manifest(ds_win_dir, kind="bc", split="train")
            self.assertEqual(resolved_w, [win_f])

            val_only_dir = root / "val_only_ds"
            val_only_dir.mkdir()
            (val_only_dir / "validation-0001.bc.tsv").write_text("".join(good_bc), encoding="utf-8")
            with self.assertRaises(ValueError):
                resolve_dataset_source_with_manifest(val_only_dir, kind="bc", split="train")

            # 10. Ryuuiisou winning hand preserves souzu under permute_structured_batch
            tf_ryuu = torch.zeros((1, 34, 70), dtype=f32)
            # 234s (tiles 19,20,21), 6s (23), 8s (25), hatsu (32)
            for b_idx in (19, 20, 21, 23, 25, 32):
                tf_ryuu[0, b_idx, 0] = 1.0
            cids_ryuu = torch.full((1, 32), PAD_ACTION_ID, dtype=torch.int32)
            cids_ryuu[0, 0] = 219  # Tsumo
            perm_out = permute_structured_batch(
                {"v2_tile_feats": tf_ryuu, "v2_cand_ids": cids_ryuu}, perm_idx=3
            )
            # Souzu tiles 19,20,21,23,25 must remain in souzu (not moved to man/pin!)
            for b_idx in (19, 20, 21, 23, 25, 32):
                self.assertEqual(float(perm_out["v2_tile_feats"][0, b_idx, 0].item()), 1.0)

            # Only the second decision is risky. The first decision, public events,
            # candidate ordering and action must all use the same safe swap (2).
            sp_pair = sp_mix.clone()
            sp_pair[1, 6] = sp_pair[0, 6]
            pr_pair = torch.tensor([
                _pad_prog([_dahai(1, 14)]),
                _pad_prog([_dahai(1, 14), _dahai(0, 1)]),
            ], dtype=torch.int32)
            trajectory = build_round_trajectories_from_raw(
                sp_pair, nu_mix, pr_pair, ca_mix, act_mix, ["green", "green"]
            )[0]
            trajectory.v2_tile_feats[1] = tf_ryuu[0]
            # A non-ownership channel distinguishes the safe swap from identity.
            trajectory.v2_tile_feats[1, 0, 14] = 1.0
            trajectory.v2_cand_ids[1, 3] = 219
            trajectory.candidates[1, 3] = 219
            with mock.patch.object(torch, "randint", return_value=torch.tensor([3])):
                augmented = collate_round_batch([trajectory], suit_perm_generator=torch.Generator())
            expected = permute_structured_batch({
                "v2_tile_feats": trajectory.v2_tile_feats,
                "v2_cand_ids": trajectory.v2_cand_ids,
                "action": trajectory.action_idx,
                "v2_events": trajectory.round_events.unsqueeze(0).expand(2, -1, -1),
            }, 2)
            self.assertEqual(float(expected["v2_tile_feats"][1, 9, 14]), 1.0)
            self.assertFalse(torch.equal(expected["v2_events"][0], trajectory.round_events))
            torch.testing.assert_close(augmented["round_events"][0], expected["v2_events"][0])
            for key in ("v2_tile_feats", "v2_cand_ids", "action"):
                torch.testing.assert_close(augmented[key][0], expected[key])

            # Force independent raw and structured witnesses in both halves of an IQL pair.
            pair_feats = derive_structured_v2_batch(sp_pair, nu_mix, pr_pair, ca_mix)
            pair_feats["v2_tile_feats"] = trajectory.v2_tile_feats
            pair_feats["v2_cand_ids"] = trajectory.v2_cand_ids
            rows = {
                "sparse": sp_pair, "numeric": nu_mix, "progression": pr_pair,
                "candidates": trajectory.candidates, **pair_feats,
            }
            transition = TensorDict({
                **{k: v[:1].clone() for k, v in rows.items()},
                "action": act_mix[:1].clone(),
                "next": {
                    **{k: v[1:].clone() for k, v in rows.items()},
                    "done": torch.tensor([False]),
                },
            }, batch_size=[1])
            sp_ref, _, pr_ref, ca_ref, act_ref = permute_raw_four_fields(
                sp_pair, nu_mix, pr_pair, trajectory.candidates, 2, act_mix
            )
            ev_ref = permute_structured_batch({"v2_events": pair_feats["v2_events"]}, 2)["v2_events"]
            for requested in (2, 3):
                transformed = _apply_suit_perm_transition(transition, requested)
                for idx, state in enumerate((transformed, transformed["next"])):
                    torch.testing.assert_close(state["sparse"][0], sp_ref[idx])
                    torch.testing.assert_close(state["progression"][0], pr_ref[idx])
                    torch.testing.assert_close(state["candidates"][0], ca_ref[idx])
                    torch.testing.assert_close(state["v2_cand_ids"][0], ca_ref[idx])
                    torch.testing.assert_close(state["v2_tile_feats"][0], expected["v2_tile_feats"][idx])
                    torch.testing.assert_close(state["v2_events"][0], ev_ref[idx])
                torch.testing.assert_close(transformed["action"], act_ref[:1])


def _run_ddp_worker(mode: str, rank: int, world_size: int, out_dir: Path) -> int:
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        dev = torch.device("cpu")
        if mode == "--ddp_single_fail":
            rl_p = out_dir / "ddp_f.rl.tsv"
            if rank == 0:
                rl_p.write_text("".join(_make_rl_game_lines(seat=0) * 4), encoding="utf-8")
            dist.barrier()
            mod = JointStructuredIQLModule(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=dev, dtype=torch.float32)
            mod_ddp = torch.nn.parallel.DistributedDataParallel(mod)
            opt = build_joint_iql_optimizer(mod, base_lr=1e-3, weight_decay=0.01)
            rec = build_joint_iql_recipe(mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            with StreamingIQLDataset(rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, rank=0, world_size=1) as ds:
                batches = [ds.next_batch()]
            orig_fwd = JointStructuredIQLModule.forward

            def _rank0_boom(self, *args, **kwargs):
                if rank == 0:
                    raise RuntimeError("rank0_injected_boom")
                return orig_fwd(self, *args, **kwargs)

            err_seen = False
            with mock.patch.object(JointStructuredIQLModule, "forward", _rank0_boom):
                try:
                    train_joint_iql_batches(mod_ddp, batches, opt, recipe=rec, device=dev, max_steps=1)
                except RuntimeError:
                    err_seen = True
            if not err_seen:
                return 2
            return 0

        if mode == "--ddp_uneven_seq":
            rl_p = out_dir / "ddp_u.rl.tsv"
            if rank == 0:
                rl_p.write_text("".join(_make_rl_game_lines(seat=0) * 4), encoding="utf-8")
            dist.barrier()
            mod = JointStructuredIQLModule(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=dev, dtype=torch.float32)
            mod_ddp = torch.nn.parallel.DistributedDataParallel(mod)
            opt = build_joint_iql_optimizer(mod, base_lr=1e-3, weight_decay=0.01)
            rec = build_joint_iql_recipe(mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            with StreamingIQLDataset(rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, rank=0, world_size=1) as ds:
                b0 = ds.next_batch()
                b1 = b0.clone(recurse=False)
            seq = [b0, b1] if rank == 0 else [b0]
            try:
                train_joint_iql_batches(mod_ddp, seq, opt, recipe=rec, device=dev, max_steps=None)
            except RuntimeError as exc:
                if "exhaustion mismatch" in str(exc):
                    return 0
                return 3
            return 4

        if mode == "--ddp_td_all_done":
            closed = {1: 1, 2: 1, 3: 1, 11: 1, 12: 1, 13: 1, 21: 1, 22: 1, 23: 1, 31: 3, 32: 1}
            sp = torch.tensor([_make_sparse(closed37=closed, zimo=32)], dtype=torch.int32)
            nu = torch.tensor([[0, 0, 25000, 25000, 25000, 25000]], dtype=torch.int32)
            pr = torch.tensor([_pad_prog([])], dtype=torch.int32)
            ca = torch.tensor([_pad_cands([4, 44, 84, 130])], dtype=torch.int32)
            td = TensorDict(
                {
                    "sparse": sp, "numeric": nu, "progression": pr, "candidates": ca,
                    "action": torch.tensor([0], dtype=torch.int64),
                    "next": {
                        "sparse": sp.clone(), "numeric": nu.clone(), "progression": pr.clone(), "candidates": ca.clone(),
                        "reward": torch.tensor([0.5]),
                        "discount": torch.tensor([1.0]),
                        "done": torch.tensor([True if rank == 0 else False]),
                    },
                },
                batch_size=[1],
            )
            from tensordict.nn import TensorDictModule

            class _SimpleQ(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w = nn.Parameter(torch.zeros((MAX_NUM_ACTION_CANDIDATES,)))

                def forward(self, candidates):
                    return self.w.unsqueeze(0).expand(candidates.shape[0], -1)

            q_mod = TensorDictModule(_SimpleQ(), in_keys=["candidates"], out_keys=["action_value"])
            q_ddp = torch.nn.parallel.DistributedDataParallel(q_mod)
            values, chosen, expected = td_components(q_ddp, q_mod, td, default_discount=1.0)
            assert values.shape == (1, MAX_NUM_ACTION_CANDIDATES) and chosen.shape == (1,) and expected.shape == (1,)
            return 0

        if mode == "--ddp_micro_len_mismatch":
            from kanachan.training.bc.trajectory_v2 import _sync_bc_microgroup_pull_and_denoms
            from kanachan.training.iql.joint_v2 import _sync_iql_microgroup_pull_and_denoms

            bc_p = out_dir / "ddp_ml.bc.tsv"
            rl_p = out_dir / "ddp_ml.rl.tsv"
            if rank == 0:
                bc_p.write_text("".join(_make_bc_tonpuusen_lines("ml-0") + _make_bc_tonpuusen_lines("ml-1")), encoding="utf-8")
                rl_p.write_text("".join(_make_rl_game_lines(seat=0) * 4), encoding="utf-8")
            dist.barrier()
            rds = parse_bc_rounds(bc_p)
            mb_bc = collate_round_batch(rds[:1])
            _, _, _, _, bc_mismatch = _sync_bc_microgroup_pull_and_denoms(
                [mb_bc, mb_bc] if rank == 0 else [mb_bc],
                local_pull_fatal=False, is_dist=True, world_size=world_size, device=dev,
            )
            assert bc_mismatch is True

            with StreamingIQLDataset(rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, rank=0, world_size=1) as ds:
                b0 = ds.next_batch()
            _, _, _, _, iql_mismatch = _sync_iql_microgroup_pull_and_denoms(
                [b0, b0] if rank == 0 else [b0],
                local_pull_fatal=False, is_dist=True, world_size=world_size, device=dev,
            )
            assert iql_mismatch is True

            mod = JointStructuredIQLModule(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=dev, dtype=torch.float32)
            mod_ddp = torch.nn.parallel.DistributedDataParallel(mod)
            opt = build_joint_iql_optimizer(mod, base_lr=1e-3, weight_decay=0.01)
            rec = build_joint_iql_recipe(mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            seq = [b0, b0.clone(recurse=False)] if rank == 0 else [b0]
            try:
                train_joint_iql_batches(mod, seq, opt, recipe=rec, device=dev, ddp_wrapped=mod_ddp, grad_accum_steps=2, max_steps=None)
            except RuntimeError:
                return 0
            return 6

        if mode == "--ddp_broadcast_buffers_guard":
            from kanachan.training.core.optimizers import adamw_parameter_groups, dummy_ddp_zero_loss

            ddp_fresh = torch.nn.parallel.DistributedDataParallel(nn.Linear(4, 2))
            dummy_ddp_zero_loss(ddp_fresh, dev, prepare_reducer=True).backward()

            bc_p = out_dir / "ddp_bb.bc.tsv"
            rl_p = out_dir / "ddp_bb.rl.tsv"
            if rank == 0:
                bc_p.write_text("".join(_make_bc_tonpuusen_lines("bb-0") + _make_bc_tonpuusen_lines("bb-1")), encoding="utf-8")
                rl_p.write_text("".join(_make_rl_game_lines(seat=0) * 4), encoding="utf-8")
            dist.barrier()
            rds = parse_bc_rounds(bc_p)
            bc_mod = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=dev, dtype=torch.float32)
            bc_ddp = torch.nn.parallel.DistributedDataParallel(bc_mod)
            bc_opt = torch.optim.AdamW(adamw_parameter_groups(bc_ddp, 0.01), lr=1e-3)
            seen_bc_bb: list[bool] = []
            h_bc = bc_ddp.register_forward_pre_hook(lambda m, _inp: seen_bc_bb.append(bool(m.broadcast_buffers)))
            try:
                train_trajectory_bc_steps(bc_ddp, rds, bc_opt, batch_size=2, max_steps=1, device=dev)
            finally:
                h_bc.remove()
            assert seen_bc_bb and all(not v for v in seen_bc_bb), seen_bc_bb
            assert bc_ddp.broadcast_buffers is True

            with StreamingIQLDataset(rl_p, batch_size=2, reservoir_size=16, warmup_transitions=1, rank=0, world_size=1) as ds:
                b0 = ds.next_batch()
            j_mod = JointStructuredIQLModule(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=dev, dtype=torch.float32)
            j_ddp = torch.nn.parallel.DistributedDataParallel(j_mod)
            j_opt = build_joint_iql_optimizer(j_mod, base_lr=1e-3, weight_decay=0.01)
            j_rec = build_joint_iql_recipe(j_mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            seen_iql_bb: list[bool] = []
            h_j = j_ddp.register_forward_pre_hook(lambda m, _inp: seen_iql_bb.append(bool(m.broadcast_buffers)))
            try:
                train_joint_iql_batches(j_mod, [b0], j_opt, recipe=j_rec, device=dev, ddp_wrapped=j_ddp, max_steps=1)
            finally:
                h_j.remove()
            assert seen_iql_bb and all(not v for v in seen_iql_bb), seen_iql_bb
            assert j_ddp.broadcast_buffers is True
            return 0

        if mode == "--ddp_bc_last_micro_backward_fail":
            import kanachan.training.bc.trajectory_v2 as bc_traj_mod
            from kanachan.training.core.optimizers import adamw_parameter_groups

            bc_p = out_dir / "ddp_bwf.bc.tsv"
            if rank == 0:
                bc_p.write_text("".join(_make_bc_tonpuusen_lines("bwf-0") + _make_bc_tonpuusen_lines("bwf-1")), encoding="utf-8")
            dist.barrier()
            rds = parse_bc_rounds(bc_p)
            bc_mod = TrajectoryBCModel(preset="v2_tiny", dimension=64, num_heads=4, dim_feedforward=128, device=dev, dtype=torch.float32)
            bc_ddp = torch.nn.parallel.DistributedDataParallel(bc_mod)
            bc_opt = torch.optim.AdamW(adamw_parameter_groups(bc_ddp, 0.01), lr=1e-3)

            def _fail_grad(loss, _step):
                def _boom(_g):
                    raise RuntimeError("mid_backward_boom")
                loss.register_hook(_boom)
                return loss

            with mock.patch.object(
                bc_traj_mod,
                "dummy_ddp_zero_loss",
                side_effect=AssertionError("dummy_ddp_zero_loss must not run during backward failure"),
            ):
                try:
                    train_trajectory_bc_steps(
                        bc_ddp, rds, bc_opt, batch_size=2, max_steps=1, device=dev, loss_transform=_fail_grad
                    )
                except RuntimeError as exc:
                    if "mid_backward_boom" in str(exc):
                        return 0
                    return 7
            return 8
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 5


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1].startswith("--ddp_"):
        raise SystemExit(_run_ddp_worker(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])))
    unittest.main()
