"""Targeted regression & integration tests for follow-up Structured V2 fixes:
1. Full optimizer-step detached metric accumulation & global DDP logging in Joint IQL.
2. Primary training exception preservation & diagnostic cleanup attachment across
   train_trajectory_bc_steps / train_joint_iql_batches with BoundedRoundPrefetcher / StreamingIQLDataset.
3. 2-rank DDP fatal-state synchronization across single-rank batch read failures and
   post-max_steps prefetcher.close() failures before final checkpoint collectives.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kanachan.constants import (
    MAX_LENGTH_OF_PROGRESSION_FEATURES,
    MAX_NUM_ACTION_CANDIDATES,
    MAX_NUM_ACTIVE_SPARSE_FEATURES,
    NUM_TYPES_OF_ACTIONS,
    NUM_TYPES_OF_PROGRESSION_FEATURES,
    NUM_TYPES_OF_SPARSE_FEATURES,
)
from kanachan.nn.structured_iql import JointStructuredIQLModule
from kanachan.structured_v2 import PAD_ACTION_ID
import kanachan.training.bc.streaming_v2 as bc_streaming_mod
from kanachan.training.bc.streaming_v2 import BoundedRoundPrefetcher, SpoolingRoundBCDataSource
from kanachan.training.bc.trajectory_v2 import (
    TrajectoryBCModel,
    save_trajectory_bc_checkpoint,
    train_trajectory_bc_steps,
)
from kanachan.training.core.optimizers import adamw_parameter_groups
from kanachan.training.core.test_env import (
    is_cuda_skipped,
    is_strict_acceptance,
    require_or_skip_cuda,
    require_or_skip_distributed,
)
from kanachan.training.iql.joint_v2 import (
    attach_structured_v2_transition_features,
    build_joint_iql_optimizer,
    build_joint_iql_recipe,
    save_joint_iql_checkpoint,
    train_joint_iql_batches,
)
from kanachan.training.iql.streaming_v2 import StreamingIQLDataset
from test.training.test_structured_v2_final_fixes import (
    _assert_state_close,
    _ddp_env,
    _free_port,
    _make_bc_file,
    _make_rl_file,
    _make_sparse_row,
)


def _init_gloo_with_status(
    rank: int, world_size: int, out_dir: Path, tag: str
) -> bool:
    """Initialize Gloo process group and record init failures separately from test assertions."""
    try:
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        return True
    except BaseException as exc:  # noqa: BLE001
        (out_dir / f"{tag}_init_err_r{rank}.txt").write_text(
            f"{type(exc).__name__}: {exc}", encoding="utf-8"
        )
        return False


def _run_2rank_workers(
    mode_arg: str,
    case_name: str,
    out_dir: Path,
    extra_args: list[str] | None = None,
    *,
    timeout_s: float = 45.0,
) -> tuple[int, str, str]:
    """Launch 2-rank Gloo workers with bounded timeout and distinguish Gloo init errors."""
    port = _free_port()
    extras = list(extra_args or [])
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                mode_arg,
                str(rank),
                "2",
                case_name,
                str(out_dir),
                *extras,
            ],
            cwd=REPO_ROOT,
            env=_ddp_env(rank, 2, port),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for rank in (0, 1)
    ]
    outputs: list[tuple[int, str, str]] = []
    for rank, proc in enumerate(procs):
        try:
            out, err = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            for other in procs:
                try:
                    other.kill()
                except OSError:
                    pass
            raise AssertionError(
                f"2-rank DDP case={case_name} rank={rank} timed out after {timeout_s}s (possible collective hang)."
            )
        outputs.append((proc.returncode, out, err))

    for rank in (0, 1):
        init_err_p = out_dir / f"{case_name}_init_err_r{rank}.txt"
        if init_err_p.is_file():
            msg = f"Gloo environment initialization failed on rank {rank}: {init_err_p.read_text(encoding='utf-8')}"
            if is_strict_acceptance():
                raise AssertionError(msg)
            raise unittest.SkipTest(msg)

    for rank, (rc, out, err) in enumerate(outputs):
        if rc != 0:
            raise AssertionError(
                f"2-rank DDP worker rank={rank} case={case_name} exited with rc={rc}.\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
    return 0, outputs[0][1], outputs[1][1]


def _make_custom_rl_batch(
    *,
    cands_list: list[list[int]],
    actions_list: list[int],
    seed: int,
    weight: float = 1.0,
    rewards_override: list[float] | None = None,
    eog_mask: list[bool] | None = None,
    use_results: bool = False,
) -> TensorDict:
    bsz = len(cands_list)
    sp = torch.full(
        (bsz, MAX_NUM_ACTIVE_SPARSE_FEATURES),
        NUM_TYPES_OF_SPARSE_FEATURES,
        dtype=torch.int32,
    )
    nsp = sp.clone()
    pr = torch.full(
        (bsz, MAX_LENGTH_OF_PROGRESSION_FEATURES),
        NUM_TYPES_OF_PROGRESSION_FEATURES,
        dtype=torch.int32,
    )
    npr = pr.clone()
    nu = torch.zeros((bsz, 6), dtype=torch.int32)
    nnu = torch.zeros_like(nu)
    ca = torch.full((bsz, MAX_NUM_ACTION_CANDIDATES), PAD_ACTION_ID, dtype=torch.int32)
    nca = ca.clone()

    for b in range(bsz):
        seat = (b + seed) % 4
        row = _make_sparse_row(seat=seat, chang=(b % 2), ju=((b + seed) % 4), left=60 - b)
        sp[b, : len(row)] = torch.tensor(row, dtype=torch.int32)
        nrow = _make_sparse_row(seat=seat, chang=(b % 2), ju=((b + seed) % 4), left=56 - b)
        nsp[b, : len(nrow)] = torch.tensor(nrow, dtype=torch.int32)
        nu[b, 2:] = torch.tensor([25000, 25000, 25000, 25000], dtype=torch.int32)
        nnu[b, 2:] = torch.tensor([26000, 24000, 25000, 25000], dtype=torch.int32)
        pr[b, 0] = 0
        npr[b, 0] = 0
        npr[b, 1] = 5 + seat * 148 + (4 * (1 + (b % 3)))
        c_row = cands_list[b]
        ca[b, : len(c_row)] = torch.tensor(c_row, dtype=torch.int32)
        nca[b, :4] = torch.tensor([4, 44, 84, 130], dtype=torch.int32)

    act = torch.tensor(actions_list, dtype=torch.long)
    if rewards_override is not None:
        reward = torch.tensor(rewards_override, dtype=torch.float32)
    else:
        reward = torch.linspace(-0.4, 0.9, steps=bsz, dtype=torch.float32) + 0.05 * (seed % 5)
    discount = torch.full((bsz,), 0.99, dtype=torch.float32)
    if eog_mask is None:
        done = torch.zeros((bsz,), dtype=torch.bool)
        done[0] = True
    else:
        done = torch.tensor(eog_mask, dtype=torch.bool)
    eog = done.clone()
    final_rank = torch.tensor([(b + seed) % 4 for b in range(bsz)], dtype=torch.long)

    nxt_map: dict[str, Tensor] = {
        "sparse": nsp,
        "numeric": nnu,
        "progression": npr,
        "candidates": nca,
        "reward": reward,
        "discount": discount,
        "done": done,
        "end_of_game": eog,
        "final_rank": final_rank,
    }
    if use_results:
        res = torch.zeros((bsz, 14), dtype=torch.int32)
        for b in range(bsz):
            if bool(eog[b]):
                res[b, 10:14] = torch.tensor([34000, 28000, 21000, 17000], dtype=torch.int32) + (
                    (b + seed) % 4
                ) * 100
        nxt_map["results"] = res

    td = TensorDict(
        {
            "sparse": sp,
            "numeric": nu,
            "progression": pr,
            "candidates": ca,
            "action": act,
            "batch_weight": torch.full((bsz,), float(weight), dtype=torch.float32),
            "next": nxt_map,
        },
        batch_size=[bsz],
    )
    return attach_structured_v2_transition_features(td)


def _cat_rl_batches(mbs: list[TensorDict]) -> TensorDict:
    max_ev = max(int(b["v2_events"].shape[1]) for b in mbs)
    max_nev = max(int(b["next", "v2_events"].shape[1]) for b in mbs)

    def _pad_ev(ev: Tensor, target_l: int) -> Tensor:
        cur_l = int(ev.shape[1])
        if cur_l == target_l:
            return ev
        pad = torch.zeros(
            (int(ev.shape[0]), target_l - cur_l, int(ev.shape[2])),
            dtype=ev.dtype,
            device=ev.device,
        )
        pad[:, :, 3:6] = 37
        return torch.cat([ev, pad], dim=1)

    merged_next = {
        k: torch.cat(
            [
                _pad_ev(b["next", k], max_nev) if k == "v2_events" else b["next", k]
                for b in mbs
            ],
            dim=0,
        )
        for k in mbs[0]["next"].keys()
    }
    merged_top: dict[str, Any] = {
        k: torch.cat(
            [
                _pad_ev(mb[k], max_ev) if k == "v2_events" else mb[k]
                for mb in mbs
            ],
            dim=0,
        )
        for k in mbs[0].keys()
        if k != "next"
    }
    merged_top["next"] = merged_next
    tot_b = sum(int(mb.batch_size[0]) for mb in mbs)
    return TensorDict(merged_top, batch_size=[tot_b])


def _make_uneven_metric_microbatches(*, use_results: bool = False) -> dict[str, TensorDict]:
    # Batch A: 1 choice (K=4) + 3 forced (K=1)
    mb_a = _make_custom_rl_batch(
        cands_list=[[4, 44, 84, 130], [4], [44], [84]],
        actions_list=[2, 0, 0, 0],
        seed=101,
        weight=1.0,
        rewards_override=[0.4, -0.2, 0.1, 0.3],
        eog_mask=[True, False, False, False],
        use_results=use_results,
    )
    # Batch B: 4 choices (K=4)
    mb_b = _make_custom_rl_batch(
        cands_list=[[4, 44, 84, 130], [8, 48, 88, 130], [12, 52, 92, 130], [4, 12, 48, 92]],
        actions_list=[1, 3, 0, 2],
        seed=202,
        weight=1.0,
        rewards_override=[-0.5, 0.7, 0.2, -0.3],
        eog_mask=[False, True, False, True],
        use_results=use_results,
    )
    # Batch C: all-forced (K=1)
    mb_c = _make_custom_rl_batch(
        cands_list=[[4], [44], [84], [130]],
        actions_list=[0, 0, 0, 0],
        seed=303,
        weight=1.0,
        rewards_override=[0.5, -0.4, 0.8, 0.1],
        eog_mask=[False, False, True, False],
        use_results=use_results,
    )
    # Batch C2: another all-forced (K=1) batch
    mb_c2 = _make_custom_rl_batch(
        cands_list=[[8], [48], [88], [130]],
        actions_list=[0, 0, 0, 0],
        seed=404,
        weight=1.0,
        rewards_override=[-0.6, 0.2, -0.1, 0.9],
        eog_mask=[True, False, False, False],
        use_results=use_results,
    )
    # Batch G: ghost batch (weight=0.0)
    mb_g = _make_custom_rl_batch(
        cands_list=[[4, 44, 84, 130], [8, 48, 92, 130], [4], [44]],
        actions_list=[3, 1, 0, 0],
        seed=505,
        weight=0.0,
        rewards_override=[9.0, -9.0, 5.0, -5.0],
        eog_mask=[True, True, False, False],
        use_results=use_results,
    )
    return {"A": mb_a, "B": mb_b, "C": mb_c, "C2": mb_c2, "G": mb_g}


def _build_iql_model(
    device: torch.device,
    *,
    use_cql: bool = True,
    awr_beta: float = 8.0,
    awr_max_weight: float = 1.5,
) -> JointStructuredIQLModule:
    torch.manual_seed(2026)
    mod = JointStructuredIQLModule(
        preset="v2_tiny",
        dimension=48,
        num_heads=4,
        dim_feedforward=96,
        n_d1_layers=1,
        n_d2_layers=1,
        discount_factor=0.99,
        expectile=0.7,
        # The fixed target weights below were calibrated against the legacy encoder.
        normalize_cand_branches=False,
        awr_inv_temp_beta=awr_beta,
        awr_max_weight=awr_max_weight,
        final_rank=True,
        final_rank_weight=0.15,
        kl_coef=0.2,
        keep_bc_anchor=True,
        use_cql_quantile_head=use_cql,
        num_quantiles=8,
        quantile_cql_alpha=1.0,
        cql_temperature=1.0,
        device=device,
        dtype=torch.float32,
    )
    assert mod.bc_anchor_head is not None and mod.bc_anchor_head.mlp is not None
    # Give Q targets varied initial values so AWR weights both clip & stay unclipped (0 < clip_frac < 1)
    # and make BC anchor differ from online policy so KL is strictly positive.
    with torch.no_grad():
        mod.bc_anchor_head.mlp[2].weight.add_(0.25)
        if mod.bc_anchor_head.mlp[2].bias is not None:
            mod.bc_anchor_head.mlp[2].bias.add_(-0.1)
        g = torch.Generator(device="cpu").manual_seed(999)
        for qh in (mod.q1_target_head, mod.q2_target_head):
            qh.v_fc2.weight.zero_()
            if qh.v_fc2.bias is not None:
                qh.v_fc2.bias.fill_(0.08)
            qh.a_fc1.weight.mul_(2.0)
            qh.a_fc2.weight.copy_(
                torch.randn(qh.a_fc2.weight.shape, generator=g, dtype=qh.a_fc2.weight.dtype) * 0.8
            )
    return mod


def _assert_metrics_close(
    actual: dict[str, float],
    expected: dict[str, float],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    label: str = "metrics",
) -> None:
    assert set(actual.keys()) == set(expected.keys()), (
        f"{label}: metric key mismatch: actual={sorted(actual.keys())} != expected={sorted(expected.keys())}"
    )
    for k in sorted(expected.keys()):
        a = float(actual[k])
        e = float(expected[k])
        tol = atol + rtol * abs(e)
        assert abs(a - e) <= tol, f"{label}[{k}]: actual={a!r} vs expected={e!r} (diff={abs(a - e):.3e} > tol={tol:.3e})"


def _assert_iql_state_close(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    path: str = "iql_state",
) -> None:
    nullspace_keys = {"q1_head.a_fc2.bias", "q2_head.a_fc2.bias", "policy_head.mlp.2.bias"}
    _assert_state_close(
        {k: v for k, v in actual.items() if k not in nullspace_keys},
        {k: v for k, v in expected.items() if k not in nullspace_keys},
        atol=atol,
        rtol=rtol,
        path=path,
    )
    for k in nullspace_keys:
        if k in actual and k in expected:
            _assert_state_close(actual[k], expected[k], atol=2e-3, rtol=1.0, path=f"{path}.{k}")


# ----------------------------------------------------------------------
# 2-rank DDP workers
# ----------------------------------------------------------------------


def _worker_iql_metrics_ddp(
    rank: int, world_size: int, case_name: str, out_dir_str: str
) -> None:
    out_dir = Path(out_dir_str)
    if not _init_gloo_with_status(rank, world_size, out_dir, case_name):
        return
    try:
        dev = torch.device("cpu")
        mbs = _make_uneven_metric_microbatches(use_results=True)
        if case_name == "uneven_rank0_ends_ghost":
            # Rank 0 ends on ghost! Must still reflect global A+B+C across both ranks.
            local = [mbs["A"], mbs["G"]] if rank == 0 else [mbs["B"], mbs["C"]]
            grad_accum = 2
        elif case_name == "ab_accum1_ddp":
            local = [mbs["A"]] if rank == 0 else [mbs["B"]]
            grad_accum = 1
        elif case_name == "rank0_all_ghost_rank1_real":
            # Rank 0 processes ONLY ghosts while Rank 1 processes A, B -> Rank 0 must log A+B!
            local = [mbs["G"], mbs["G"]] if rank == 0 else [mbs["A"], mbs["B"]]
            grad_accum = 2
        elif case_name == "ddp_forced_only":
            local = [mbs["C"]] if rank == 0 else [mbs["C2"]]
            grad_accum = 1
        elif case_name == "ddp_trailing_partial":
            # Step 0: [A, C] on rank0, [B, G] on rank1.
            # Step 1 (trailing partial, len < grad_accum=2): [B[:2]] on rank0, [G] on rank1.
            b_sub = mbs["B"][:2]
            if rank == 0:
                local = [mbs["A"], mbs["C"], b_sub]
            else:
                local = [mbs["B"], mbs["G"], mbs["G"]]
            grad_accum = 2
        else:
            raise ValueError(f"Unknown case_name: {case_name}")

        mod = _build_iql_model(dev, use_cql=True)
        wrap = DistributedDataParallel(mod)
        opt = build_joint_iql_optimizer(mod, base_lr=1e-3, weight_decay=0.01, device=dev)
        rec = build_joint_iql_recipe(mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)

        captured_grads: dict[str, Tensor] = {}

        def _cap(_m: Any, _o: Any, _step: int) -> None:
            captured_grads.update(
                {n: p.grad.detach().cpu().clone() for n, p in mod.named_parameters() if p.grad is not None}
            )

        res = train_joint_iql_batches(
            wrap,
            local,
            opt,
            recipe=rec,
            device=dev,
            grad_accum_steps=grad_accum,
            ddp_wrapped=wrap,
            post_backward_hook=_cap,
            max_grad_norm=1000.0,
        )
        assert res["skipped_steps"] == 0
        torch.save(
            {
                "step": res["step"],
                "optimizer_steps": res["optimizer_steps"],
                "grads": captured_grads,
                "state": {k: v.cpu() for k, v in mod.state_dict().items()},
                "metrics": res["metrics"],
            },
            out_dir / f"{case_name}_r{rank}.pt",
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _bc_worker_threads_alive() -> list[str]:
    return [
        t.name
        for t in threading.enumerate()
        if t.is_alive() and (t.name == "bc-v2-prefetch" or t.name.startswith("bc-v2-w"))
    ]


def _iql_worker_threads_alive() -> list[str]:
    return [t.name for t in threading.enumerate() if t.is_alive() and t.name == "iql-v2-prefetch"]


def _worker_fault_ddp(
    rank: int, world_size: int, case_name: str, out_dir_str: str
) -> None:
    out_dir = Path(out_dir_str)
    if not _init_gloo_with_status(rank, world_size, out_dir, case_name):
        return
    try:
        dev = torch.device("cpu")
        if case_name in ("bc_read_fail_rank1", "bc_direct_read_fail_rank1", "bc_close_fail_post_max_steps_rank1", "bc_normal_ghost_accum_ckpt"):
            bc_file = Path(sys.argv[6])
            torch.manual_seed(7001)
            bm = TrajectoryBCModel(
                preset="v2_tiny",
                dimension=48,
                num_heads=4,
                dim_feedforward=96,
                n_d1_layers=1,
                n_d2_layers=1,
                use_next_event_head=True,
                use_final_rank_head=True,
                final_rank_weight=0.1,
                device=dev,
                dtype=torch.float32,
            )
            ddp_bm = DistributedDataParallel(bm)
            opt = torch.optim.AdamW(adamw_parameter_groups(bm, 0.01), lr=1e-3)

            with SpoolingRoundBCDataSource(
                bc_file, cache_dir=out_dir / "bc_spool", num_hash_buckets=2
            ) as src:
                sampler = src.create_sampler(
                    batch_size=2,
                    seed=17,
                    bucket_mult=2,
                    rank=rank,
                    world_size=world_size,
                    drop_last=False,
                    schedule_dir=out_dir / "bc_sched",
                )
                ckpt_dir = out_dir / f"ckpt_{case_name}"
                try:
                    orig_get_rounds = src.get_rounds
                    orig_forward = bm.forward
                    forward_calls = 0
                    entered_final_ckpt = False
                    prefetch_holder: list[BoundedRoundPrefetcher] = []
                    RealPrefetcher = bc_streaming_mod.BoundedRoundPrefetcher

                    class _CapturingPrefetcher(RealPrefetcher):  # type: ignore[valid-type, misc]
                        def __init__(self, *a: Any, **kw: Any) -> None:
                            super().__init__(*a, **kw)
                            prefetch_holder.append(self)

                    def _count_fwd(*a: Any, **kw: Any) -> Any:
                        nonlocal forward_calls
                        forward_calls += 1
                        return orig_forward(*a, **kw)

                    bm.forward = _count_fwd  # type: ignore[method-assign]

                    raised_exc: BaseException | None = None
                    try:
                        if case_name in ("bc_read_fail_rank1", "bc_direct_read_fail_rank1"):
                            is_prefetch = case_name == "bc_read_fail_rank1"
                            if rank == 1:
                                src.get_rounds = mock.MagicMock(  # type: ignore[method-assign]
                                    side_effect=ValueError("rank1 corrupted round read")
                                )
                            with mock.patch.object(
                                bc_streaming_mod, "BoundedRoundPrefetcher", _CapturingPrefetcher
                            ):
                                res = train_trajectory_bc_steps(
                                    ddp_bm,  # type: ignore[arg-type]
                                    src,
                                    opt,
                                    batch_size=2,
                                    max_steps=2,
                                    device=dev,
                                    sampler=sampler,
                                    ckpt_dir=ckpt_dir,
                                    checkpoint_every=0,
                                    grad_accum_steps=2,
                                    prefetch_batches=(2 if is_prefetch else 0),
                                    prefetch_workers=1,
                                )
                        elif case_name == "bc_close_fail_post_max_steps_rank1":
                            get_calls = {"n": 0}

                            def _gated_close_fail(idxs: Any) -> Any:
                                get_calls["n"] += 1
                                if rank == 1 and get_calls["n"] == 2:
                                    # Wait until train_trajectory_bc_steps exits max_steps=1 & calls close().
                                    while not prefetch_holder:
                                        time.sleep(0.005)
                                    prefetch_holder[0]._stop.wait(timeout=15.0)
                                    raise OSError("rank1 close disk read error")
                                return orig_get_rounds(idxs)

                            with (
                                mock.patch.object(
                                    bc_streaming_mod, "BoundedRoundPrefetcher", _CapturingPrefetcher
                                ),
                                mock.patch.object(src, "get_rounds", side_effect=_gated_close_fail),
                            ):
                                res = train_trajectory_bc_steps(
                                    ddp_bm,  # type: ignore[arg-type]
                                    src,
                                    opt,
                                    batch_size=2,
                                    max_steps=1,
                                    device=dev,
                                    sampler=sampler,
                                    ckpt_dir=ckpt_dir,
                                    checkpoint_every=0,
                                    grad_accum_steps=1,
                                    prefetch_batches=2,
                                    prefetch_workers=2,
                                )
                        else:
                            # Normal sanity with ghost batch + grad_accum=2 + final ckpt
                            res = train_trajectory_bc_steps(
                                ddp_bm,  # type: ignore[arg-type]
                                src,
                                opt,
                                batch_size=2,
                                max_steps=2,
                                device=dev,
                                sampler=sampler,
                                ckpt_dir=ckpt_dir,
                                checkpoint_every=0,
                                grad_accum_steps=2,
                                prefetch_batches=2,
                                prefetch_workers=2,
                            )

                        # Final checkpoint collective (matches kanachan/training/bc/train.py)
                        entered_final_ckpt = True
                        need_final = [True]
                        dist.broadcast_object_list(need_final, src=0)
                        if need_final[0]:
                            final_recipe = bm.recipe(
                                data_sha256=src.data_sha256,
                                source_data_sha256=src.source_data_sha256,
                                preprocess_recipe_sha256=src.preprocess_recipe_sha256,
                                ordered_sample_sha256=src.ordered_sample_sha256,
                                lr=1e-3,
                                weight_decay=0.01,
                            )
                            save_trajectory_bc_checkpoint(
                                ckpt_dir,
                                bm,
                                opt,
                                sampler=sampler,
                                step=int(res["step"]),
                                recipe=final_recipe,
                            )
                    except BaseException as exc:  # noqa: BLE001
                        raised_exc = exc
                    finally:
                        bm.forward = orig_forward  # type: ignore[method-assign]
                        src.get_rounds = orig_get_rounds  # type: ignore[method-assign]

                    # Confirm DDP collective health AFTER exception handling / completion!
                    sync_t = torch.tensor([rank + 1], dtype=torch.int32)
                    dist.all_reduce(sync_t, op=dist.ReduceOp.SUM)
                    assert int(sync_t.item()) == 3, f"Post-exit all_reduce desync: {sync_t}"

                    time.sleep(0.05)
                    alive_pf = _bc_worker_threads_alive()
                    assert not alive_pf, f"Rank {rank} leaked BC prefetch threads: {alive_pf}"
                    if case_name != "bc_direct_read_fail_rank1":
                        assert len(src._all_handles) == 0, (
                            f"Rank {rank} leaked src handles: {len(src._all_handles)}"
                        )
                        assert len(sampler._all_handles) == 0, (
                            f"Rank {rank} leaked sampler handles: {len(sampler._all_handles)}"
                        )
                    (out_dir / f"{case_name}_res_r{rank}.json").write_text(
                        json.dumps(
                            {
                                "raised_type": type(raised_exc).__name__ if raised_exc else None,
                                "raised_msg": str(raised_exc) if raised_exc else None,
                                "forward_calls": forward_calls,
                                "entered_final_ckpt": entered_final_ckpt,
                            }
                        ),
                        encoding="utf-8",
                    )
                finally:
                    sampler.close()
            assert len(src._all_handles) == 0, f"Rank {rank} leaked src handles on exit: {len(src._all_handles)}"
            assert len(sampler._all_handles) == 0, (
                f"Rank {rank} leaked sampler handles on exit: {len(sampler._all_handles)}"
            )
        elif case_name in (
            "iql_stream_read_fail_rank1",
            "iql_stream_close_fail_post_max_steps_rank1",
            "iql_normal_ghost_accum_ckpt",
        ):
            rl_file = Path(sys.argv[6])
            torch.manual_seed(7002)
            mod = _build_iql_model(dev, use_cql=True)
            ddp_m = DistributedDataParallel(mod)
            opt = build_joint_iql_optimizer(mod, base_lr=1e-3, weight_decay=0.01, device=dev)
            with StreamingIQLDataset(
                rl_file,
                batch_size=2,
                reservoir_size=12,
                warmup_transitions=2,
                reward_scheme="placement",
                seed=71,
                rank=rank,
                world_size=world_size,
                drop_last=False,
                max_prefetch=2,
            ) as ds:
                rec = build_joint_iql_recipe(
                    mod,
                    base_lr=1e-3,
                    weight_decay=0.01,
                    decoder1_lr_scale=0.25,
                    data_sha256=ds.data_sha256,
                    source_data_sha256=ds.source_data_sha256,
                    preprocess_recipe_sha256=ds.preprocess_recipe_sha256,
                )
                ckpt_dir = out_dir / f"ckpt_{case_name}"
                orig_forward = mod.forward
                orig_build_td = ds._build_tensordict_batch
                forward_calls = 0
                entered_final_ckpt = False

                def _count_iql_fwd(*a: Any, **kw: Any) -> Any:
                    nonlocal forward_calls
                    forward_calls += 1
                    return orig_forward(*a, **kw)

                mod.forward = _count_iql_fwd  # type: ignore[method-assign]
                raised_exc = None
                try:
                    if case_name == "iql_stream_read_fail_rank1":
                        if rank == 1:
                            ds._produce_next_raw_with_rollback = mock.MagicMock(  # type: ignore[method-assign]
                                side_effect=ValueError("rank1 iql read failure")
                            )
                        res_i = train_joint_iql_batches(
                            ddp_m,  # type: ignore[arg-type]
                            ds,
                            opt,
                            recipe=rec,
                            device=dev,
                            ddp_wrapped=ddp_m,
                            ckpt_dir=ckpt_dir,
                            checkpoint_every=0,
                            max_steps=2,
                            grad_accum_steps=1,
                        )
                    elif case_name == "iql_stream_close_fail_post_max_steps_rank1":
                        build_calls = {"n": 0}

                        def _gated_iql_build(raw_b: dict[str, Tensor], *, batch_weight: float = 1.0) -> TensorDict:
                            build_calls["n"] += 1
                            if rank == 1 and build_calls["n"] == 2:
                                ev = ds._stop_event
                                assert ev is not None
                                ev.wait(timeout=15.0)
                                raise OSError("rank1 iql close error")
                            return orig_build_td(raw_b, batch_weight=batch_weight)

                        with mock.patch.object(ds, "_build_tensordict_batch", side_effect=_gated_iql_build):
                            res_i = train_joint_iql_batches(
                                ddp_m,  # type: ignore[arg-type]
                                ds,
                                opt,
                                recipe=rec,
                                device=dev,
                                ddp_wrapped=ddp_m,
                                ckpt_dir=ckpt_dir,
                                checkpoint_every=0,
                                max_steps=1,
                                grad_accum_steps=1,
                            )
                    else:
                        res_i = train_joint_iql_batches(
                            ddp_m,  # type: ignore[arg-type]
                            ds,
                            opt,
                            recipe=rec,
                            device=dev,
                            ddp_wrapped=ddp_m,
                            ckpt_dir=ckpt_dir,
                            checkpoint_every=0,
                            max_steps=2,
                            grad_accum_steps=2,
                        )

                    # Final checkpoint collective (matches kanachan/training/iql/train.py)
                    entered_final_ckpt = True
                    need_final = [True]
                    dist.broadcast_object_list(need_final, src=0)
                    if need_final[0]:
                        save_joint_iql_checkpoint(
                            ckpt_dir,
                            mod,
                            opt,
                            step=int(res_i["step"]),
                            cursor=int(res_i["cursor"]),
                            recipe=rec,
                            stream_state=ds.state_dict(),
                        )
                except BaseException as exc:  # noqa: BLE001
                    raised_exc = exc
                finally:
                    mod.forward = orig_forward  # type: ignore[method-assign]

                sync_t = torch.tensor([rank + 1], dtype=torch.int32)
                dist.all_reduce(sync_t, op=dist.ReduceOp.SUM)
                assert int(sync_t.item()) == 3, f"Post-exit IQL all_reduce desync: {sync_t}"
                time.sleep(0.05)
                alive_iql = _iql_worker_threads_alive()
                assert not alive_iql, f"Rank {rank} leaked IQL prefetch thread: {alive_iql}"
                (out_dir / f"{case_name}_res_r{rank}.json").write_text(
                    json.dumps(
                        {
                            "raised_type": type(raised_exc).__name__ if raised_exc else None,
                            "raised_msg": str(raised_exc) if raised_exc else None,
                            "forward_calls": forward_calls,
                            "entered_final_ckpt": entered_final_ckpt,
                        }
                    ),
                    encoding="utf-8",
                )
        else:
            raise ValueError(f"Unknown fault DDP case: {case_name}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ----------------------------------------------------------------------
# Main Test Suite
# ----------------------------------------------------------------------


class TestStructuredV2FollowupFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Fix #1 (follow-up): Joint IQL full-step metric aggregation
    # ------------------------------------------------------------------
    def test_01_iql_full_step_metrics_single_process_and_edge_cases(self):
        dev = torch.device("cpu")
        mbs = _make_uneven_metric_microbatches(use_results=True)
        full_ab = _cat_rl_batches([mbs["A"], mbs["B"]])
        full_abc = _cat_rl_batches([mbs["A"], mbs["B"], mbs["C"]])

        def _direct_full_ref(
            full_batch: TensorDict, *, use_cql: bool = True
        ) -> tuple[dict[str, Tensor], dict[str, Any], dict[str, float]]:
            m_ref = _build_iql_model(dev, use_cql=use_cql)
            o_ref = build_joint_iql_optimizer(m_ref, base_lr=1e-3, weight_decay=0.01, device=dev)
            r_ref = build_joint_iql_recipe(m_ref, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            cap: dict[str, Tensor] = {}
            res = train_joint_iql_batches(
                m_ref,
                [full_batch],
                o_ref,
                recipe=r_ref,
                device=dev,
                grad_accum_steps=1,
                post_backward_hook=lambda _m, _o, _s: cap.update(
                    {n: p.grad.detach().cpu().clone() for n, p in m_ref.named_parameters() if p.grad is not None}
                ),
                max_grad_norm=1000.0,
            )
            return cap, {k: v.cpu() for k, v in m_ref.state_dict().items()}, res["metrics"]

        ref_ab_grads, ref_ab_state, ref_ab_metrics = _direct_full_ref(full_ab, use_cql=True)
        ref_abc_grads, ref_abc_state, ref_abc_metrics = _direct_full_ref(full_abc, use_cql=True)

        # Ensure fixture actually tests non-trivial clipping (0 < clip_frac < 1) and ESS sensitivity!
        self.assertGreater(ref_ab_metrics["awr_clip_frac"], 0.0)
        self.assertLess(ref_ab_metrics["awr_clip_frac"], 1.0)
        self.assertEqual(ref_ab_metrics["num_choice_steps"], 5.0)
        m_probe = _build_iql_model(dev, use_cql=True)
        ess_a = float(m_probe(mbs["A"])["awr_ess_ratio"].item())
        ess_b = float(m_probe(mbs["B"])["awr_ess_ratio"].item())
        naive_ess_avg = 0.5 * (ess_a + ess_b)
        self.assertGreater(
            abs(naive_ess_avg - ref_ab_metrics["awr_ess_ratio"]),
            1e-3,
            "Fixture must distinguish true full-step ESS from average of local ESS values",
        )

        # Compare full A+B, split A/B, split A/B/G (last microbatch is ghost!), split A/B/C, trailing partial + ghost.
        for label, seq, grad_accum, exp_grads, exp_state, exp_metrics in (
            ("split_ab", [mbs["A"], mbs["B"]], 2, ref_ab_grads, ref_ab_state, ref_ab_metrics),
            ("split_abg", [mbs["A"], mbs["B"], mbs["G"]], 3, ref_ab_grads, ref_ab_state, ref_ab_metrics),
            ("split_abc", [mbs["A"], mbs["B"], mbs["C"]], 3, ref_abc_grads, ref_abc_state, ref_abc_metrics),
            (
                "trailing_partial_with_ghost",
                [mbs["C"], mbs["A"], mbs["B"], mbs["G"]],
                3,
                ref_ab_grads,
                ref_ab_state,
                ref_ab_metrics,
            ),
        ):
            mod = _build_iql_model(dev, use_cql=True)
            opt = build_joint_iql_optimizer(mod, base_lr=1e-3, weight_decay=0.01, device=dev)
            rec = build_joint_iql_recipe(mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            cap: dict[str, Tensor] = {}
            res = train_joint_iql_batches(
                mod,
                seq if label != "trailing_partial_with_ghost" else [mbs["C2"], mbs["A"], mbs["B"], mbs["G"]],
                opt,
                recipe=rec,
                device=dev,
                grad_accum_steps=3 if label == "trailing_partial_with_ghost" else grad_accum,
                log_interval=1,  # exercise per-step metrics for the trailing ghost
                post_backward_hook=lambda _m, _o, _s, d=cap, mdl=mod: d.update(
                    {n: p.grad.detach().cpu().clone() for n, p in mdl.named_parameters() if p.grad is not None}
                ),
                max_grad_norm=1000.0,
            )
            if label != "trailing_partial_with_ghost":
                self.assertEqual(res["optimizer_steps"], 1)
                _assert_state_close(cap, exp_grads, atol=1e-5, rtol=1e-5, path=f"{label}_grads")
                # AdamW (eps=1e-8, lr=1e-3) amplifies ~1e-9 FP32 reduction diffs on ~1e-8 grads to ~3e-5.
                _assert_iql_state_close(mod.state_dict(), exp_state, atol=1e-4, rtol=1e-4, path=f"{label}_state")
                _assert_metrics_close(res["metrics"], exp_metrics, atol=1e-5, rtol=1e-5, label=label)
            else:
                # For [C2, A, B, G] with grad_accum=3: step 0 = [C2, A, B], step 1 (trailing!) = [G] -> skipped empty window!
                self.assertEqual(res["optimizer_steps"], 1)
                self.assertEqual(res["empty_windows"], 1)
                self.assertEqual(res["metrics"]["num_choice_steps"], 0.0)
                self.assertEqual(res["metrics"]["loss"], 0.0)
                # Real trailing partial step: [C2, C2, C2, A, B] with grad_accum=3 -> step 1 = [A, B]!
                mod_t = _build_iql_model(dev, use_cql=True)
                opt_t = build_joint_iql_optimizer(mod_t, base_lr=1e-3, weight_decay=0.01, device=dev)
                res_t = train_joint_iql_batches(
                    mod_t,
                    [mbs["C2"], mbs["C2"], mbs["C2"], mbs["A"], mbs["B"], mbs["G"]],
                    opt_t,
                    recipe=rec,
                    device=dev,
                    grad_accum_steps=4,
                    max_grad_norm=1000.0,
                )
                # Step 0 consumes 4 batches [C2, C2, C2, A]; Step 1 (trailing partial!) consumes [B, G]!
                # Reference: run 2 steps of [full(C2,C2,C2,A), full(B)].
                mod_tr = _build_iql_model(dev, use_cql=True)
                opt_tr = build_joint_iql_optimizer(mod_tr, base_lr=1e-3, weight_decay=0.01, device=dev)
                res_tr = train_joint_iql_batches(
                    mod_tr,
                    [_cat_rl_batches([mbs["C2"], mbs["C2"], mbs["C2"], mbs["A"]]), mbs["B"]],
                    opt_tr,
                    recipe=rec,
                    device=dev,
                    grad_accum_steps=1,
                    max_grad_norm=1000.0,
                )
                _assert_metrics_close(res_t["metrics"], res_tr["metrics"], atol=1e-5, rtol=1e-5, label="trailing_bg")
                _assert_iql_state_close(mod_t.state_dict(), mod_tr.state_dict(), atol=1e-5, rtol=1e-5, path="trailing_bg_state")

        # No-QR mode still reports the AWR, KL and rank terms separately.
        _, _, ref_noqr_metrics = _direct_full_ref(full_ab, use_cql=False)
        mod_nq = _build_iql_model(dev, use_cql=False)
        opt_nq = build_joint_iql_optimizer(mod_nq, base_lr=1e-3, weight_decay=0.01, device=dev)
        rec_nq = build_joint_iql_recipe(mod_nq, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
        res_nq = train_joint_iql_batches(
            mod_nq, [mbs["A"], mbs["B"], mbs["G"]], opt_nq, recipe=rec_nq, device=dev, grad_accum_steps=3
        )
        self.assertTrue(
            {"loss_awr", "loss_kl", "awr_adv_mean", "awr_weight_mean", "loss_rank", "rank_den"}
            <= res_nq["metrics"].keys()
        )
        self.assertNotIn("qr_loss", res_nq["metrics"])
        _assert_metrics_close(res_nq["metrics"], ref_noqr_metrics, atol=1e-5, rtol=1e-5, label="no_qr_abg")

        # All-forced K=1: policy/CQL/clip_frac == 0, ess == 1, V/Q/QR > 0 & match full batch
        _, _, ref_forced_metrics = _direct_full_ref(mbs["C"], use_cql=True)
        mod_fc = _build_iql_model(dev, use_cql=True)
        opt_fc = build_joint_iql_optimizer(mod_fc, base_lr=1e-3, weight_decay=0.01, device=dev)
        rec_fc = build_joint_iql_recipe(mod_fc, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
        res_fc = train_joint_iql_batches(
            mod_fc, [mbs["C"], mbs["G"]], opt_fc, recipe=rec_fc, device=dev, grad_accum_steps=2
        )
        self.assertEqual(res_fc["metrics"]["num_choice_steps"], 0.0)
        self.assertEqual(res_fc["metrics"]["loss_pi"], 0.0)
        self.assertEqual(res_fc["metrics"]["cql_loss"], 0.0)
        self.assertEqual(res_fc["metrics"]["awr_clip_frac"], 0.0)
        self.assertEqual(res_fc["metrics"]["awr_ess_ratio"], 1.0)
        self.assertGreater(res_fc["metrics"]["loss_v"], 0.0)
        _assert_metrics_close(res_fc["metrics"], ref_forced_metrics, atol=1e-5, rtol=1e-5, label="forced_cg")

        # All-ghost [G, G]: all losses and counts == 0, ess == 1
        mod_gg = _build_iql_model(dev, use_cql=True)
        opt_gg = build_joint_iql_optimizer(mod_gg, base_lr=1e-3, weight_decay=0.01, device=dev)
        rec_gg = build_joint_iql_recipe(mod_gg, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
        res_gg = train_joint_iql_batches(
            mod_gg, [mbs["G"], mbs["G"]], opt_gg, recipe=rec_gg, device=dev, grad_accum_steps=2
        )
        self.assertEqual(res_gg["metrics"]["num_choice_steps"], 0.0)
        self.assertEqual(res_gg["metrics"]["loss"], 0.0)
        self.assertEqual(res_gg["metrics"]["loss_v"], 0.0)
        self.assertEqual(res_gg["metrics"]["loss_q"], 0.0)
        self.assertEqual(res_gg["metrics"]["loss_pi"], 0.0)
        self.assertEqual(res_gg["metrics"]["qr_loss"], 0.0)
        self.assertEqual(res_gg["metrics"]["cql_loss"], 0.0)
        self.assertEqual(res_gg["metrics"]["v_mean"], 0.0)
        self.assertEqual(res_gg["metrics"]["q_hat_mean"], 0.0)
        self.assertEqual(res_gg["metrics"]["q_mean_chosen"], 0.0)
        self.assertEqual(res_gg["metrics"]["awr_clip_frac"], 0.0)
        self.assertEqual(res_gg["metrics"]["awr_ess_ratio"], 1.0)

        # Single-GPU CUDA zero-sync + multi-microbatch metric flush parity when CUDA is available
        run_cuda = (not is_cuda_skipped() and torch.cuda.is_available()) or is_strict_acceptance()
        if run_cuda:
            cuda_dev = require_or_skip_cuda(self, context="Joint IQL zero-sync CUDA metric test")
            import warnings

            mod_cu = _build_iql_model(cuda_dev, use_cql=True)
            opt_cu = torch.optim.AdamW(
                mod_cu.parameter_groups(base_lr=1e-3, weight_decay=0.01),
                fused=True,
            )
            rec_cu = build_joint_iql_recipe(
                mod_cu, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25
            )
            # Warmup step 0
            train_joint_iql_batches(
                mod_cu, [mbs["C"]], opt_cu, recipe=rec_cu, device=cuda_dev, amp_dtype=torch.bfloat16
            )
            # Multi-step run (4 microbatches across 2 optimizer steps, log_interval=100 so only final step syncs)
            prev_det = torch.are_deterministic_algorithms_enabled()
            torch.use_deterministic_algorithms(False)
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode(1)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res_cu = train_joint_iql_batches(
                        mod_cu,
                        [mbs["A"], mbs["G"], mbs["B"], mbs["G"]],
                        opt_cu,
                        recipe=rec_cu,
                        device=cuda_dev,
                        amp_dtype=torch.bfloat16,
                        grad_accum_steps=2,
                        log_interval=100,
                        check_finite_interval=100,
                    )
                    torch.cuda.synchronize()
            finally:
                torch.cuda.set_sync_debug_mode(0)
                torch.use_deterministic_algorithms(prev_det)
            sync_warns = [w for w in caught if "synchronizing CUDA operation" in str(w.message)]
            self.assertLessEqual(len(sync_warns), 1, [str(w.message) for w in sync_warns])
            self.assertEqual(res_cu["metrics"]["num_choice_steps"], 5.0)

    def test_02_iql_full_step_metrics_2rank_ddp_uneven_and_rank0_ghost(self):
        require_or_skip_distributed(self, context="2-rank Joint IQL full-step metric aggregation")
        dev = torch.device("cpu")
        mbs = _make_uneven_metric_microbatches(use_results=True)

        def _full_ref_steps(step_batches: list[TensorDict]) -> tuple[dict[str, Tensor], dict[str, Any], dict[str, float]]:
            m_ref = _build_iql_model(dev, use_cql=True)
            o_ref = build_joint_iql_optimizer(m_ref, base_lr=1e-3, weight_decay=0.01, device=dev)
            r_ref = build_joint_iql_recipe(m_ref, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            cap: dict[str, Tensor] = {}
            res = train_joint_iql_batches(
                m_ref,
                step_batches,
                o_ref,
                recipe=r_ref,
                device=dev,
                grad_accum_steps=1,
                post_backward_hook=lambda _m, _o, _s: cap.update(
                    {n: p.grad.detach().cpu().clone() for n, p in m_ref.named_parameters() if p.grad is not None}
                ),
                max_grad_norm=1000.0,
            )
            return cap, {k: v.cpu() for k, v in m_ref.state_dict().items()}, res["metrics"]

        ref_ab_g, ref_ab_s, ref_ab_m = _full_ref_steps([_cat_rl_batches([mbs["A"], mbs["B"]])])
        ref_abc_g, ref_abc_s, ref_abc_m = _full_ref_steps([_cat_rl_batches([mbs["A"], mbs["B"], mbs["C"]])])
        ref_cc2_g, ref_cc2_s, ref_cc2_m = _full_ref_steps([_cat_rl_batches([mbs["C"], mbs["C2"]])])
        ref_trail_g, ref_trail_s, ref_trail_m = _full_ref_steps(
            [_cat_rl_batches([mbs["A"], mbs["C"], mbs["B"]]), mbs["B"][:2]]
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for case_name, exp_g, exp_s, exp_m in (
                ("uneven_rank0_ends_ghost", ref_abc_g, ref_abc_s, ref_abc_m),
                ("ab_accum1_ddp", ref_ab_g, ref_ab_s, ref_ab_m),
                ("rank0_all_ghost_rank1_real", ref_ab_g, ref_ab_s, ref_ab_m),
                ("ddp_forced_only", ref_cc2_g, ref_cc2_s, ref_cc2_m),
                ("ddp_trailing_partial", ref_trail_g, ref_trail_s, ref_trail_m),
            ):
                with self.subTest(case=case_name):
                    _run_2rank_workers("--worker-iql-metrics", case_name, root)
                    r0 = torch.load(root / f"{case_name}_r0.pt", map_location="cpu", weights_only=True)
                    r1 = torch.load(root / f"{case_name}_r1.pt", map_location="cpu", weights_only=True)
                    _assert_metrics_close(r0["metrics"], exp_m, atol=1e-5, rtol=1e-5, label=f"{case_name}_r0")
                    _assert_metrics_close(r1["metrics"], exp_m, atol=1e-5, rtol=1e-5, label=f"{case_name}_r1")
                    _assert_state_close(r0["grads"], exp_g, atol=1e-5, rtol=1e-5, path=f"{case_name}_r0_grads")
                    _assert_state_close(r1["grads"], exp_g, atol=1e-5, rtol=1e-5, path=f"{case_name}_r1_grads")
                    # AdamW (eps=1e-8, lr=1e-3) can amplify ~1e-9 FP32 reduction order diffs on ~1e-8 grads to ~3e-5.
                    _assert_iql_state_close(r0["state"], exp_s, atol=1e-4, rtol=1e-4, path=f"{case_name}_r0_state")

    # ------------------------------------------------------------------
    # Fix #2 (follow-up): BC/IQL trainer prefetcher close exception priority
    # ------------------------------------------------------------------
    def test_03_bc_trainer_prefetcher_close_exception_priority(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_file = _make_bc_file(root / "bc_prio.tsv.gz", num_games=2, steps_per_round=2)
            RealPrefetcher = bc_streaming_mod.BoundedRoundPrefetcher

            def _run_bc_case(case: str) -> None:
                torch.manual_seed(301)
                bm = TrajectoryBCModel(
                    preset="v2_tiny",
                    dimension=48,
                    num_heads=4,
                    dim_feedforward=96,
                    n_d1_layers=1,
                    n_d2_layers=1,
                    device=dev,
                    dtype=torch.float32,
                )
                opt = torch.optim.AdamW(adamw_parameter_groups(bm, 0.01), lr=1e-3)
                created_pfs: list[BoundedRoundPrefetcher] = []

                class _SpyPrefetcher(RealPrefetcher):  # type: ignore[valid-type, misc]
                    def __init__(self, *a: Any, **kw: Any) -> None:
                        super().__init__(*a, **kw)
                        created_pfs.append(self)

                with SpoolingRoundBCDataSource(bc_file, cache_dir=root / f"sp_{case}") as src:
                    samp = src.create_sampler(
                        batch_size=2, seed=19, bucket_mult=2, schedule_dir=root / f"sc_{case}"
                    )
                    try:
                        orig_get = src.get_rounds
                        calls = {"n": 0}

                        def _fail_on_close(idxs: Any) -> Any:
                            calls["n"] += 1
                            if calls["n"] == 2:
                                while not created_pfs:
                                    time.sleep(0.005)
                                created_pfs[0]._stop.wait(timeout=10.0)
                                raise RuntimeError(f"worker close boom ({case})")
                            return orig_get(idxs)

                        def _body_fail(loss: Tensor, _step: int) -> Tensor:
                            try:
                                raise KeyError("inner root missing")
                            except KeyError as inner:
                                raise ValueError(f"primary training failure ({case})") from inner

                        if case == "normal":
                            with mock.patch.object(bc_streaming_mod, "BoundedRoundPrefetcher", _SpyPrefetcher):
                                res = train_trajectory_bc_steps(
                                    bm,
                                    src,
                                    opt,
                                    batch_size=2,
                                    max_steps=2,
                                    device=dev,
                                    sampler=samp,
                                    prefetch_batches=2,
                                    prefetch_workers=2,
                                )
                            self.assertEqual(res["optimizer_steps"], 2)
                        elif case == "normal_end_worker_close_fail":
                            with (
                                mock.patch.object(bc_streaming_mod, "BoundedRoundPrefetcher", _SpyPrefetcher),
                                mock.patch.object(src, "get_rounds", side_effect=_fail_on_close),
                            ):
                                with self.assertRaisesRegex(RuntimeError, "worker close boom") as cm:
                                    train_trajectory_bc_steps(
                                        bm,
                                        src,
                                        opt,
                                        batch_size=2,
                                        max_steps=1,
                                        device=dev,
                                        sampler=samp,
                                        prefetch_batches=2,
                                        prefetch_workers=2,
                                    )
                                self.assertIn("normal_end_worker_close_fail", str(cm.exception))
                        elif case == "body_fail_normal_close":
                            with mock.patch.object(bc_streaming_mod, "BoundedRoundPrefetcher", _SpyPrefetcher):
                                with self.assertRaises(ValueError) as cm:
                                    train_trajectory_bc_steps(
                                        bm,
                                        src,
                                        opt,
                                        batch_size=2,
                                        max_steps=2,
                                        device=dev,
                                        sampler=samp,
                                        loss_transform=_body_fail,
                                        prefetch_batches=2,
                                        prefetch_workers=2,
                                    )
                            self.assertIn("primary training failure", str(cm.exception))
                            self.assertIsInstance(cm.exception.__cause__, KeyError)
                            self.assertFalse(getattr(cm.exception, "__suppressed_cleanup_errors__", ()))
                        elif case == "both_body_and_close_fail":
                            with (
                                mock.patch.object(bc_streaming_mod, "BoundedRoundPrefetcher", _SpyPrefetcher),
                                mock.patch.object(src, "get_rounds", side_effect=_fail_on_close),
                            ):
                                with self.assertRaises(ValueError) as cm:
                                    train_trajectory_bc_steps(
                                        bm,
                                        src,
                                        opt,
                                        batch_size=2,
                                        max_steps=2,
                                        device=dev,
                                        sampler=samp,
                                        loss_transform=_body_fail,
                                        prefetch_batches=2,
                                        prefetch_workers=2,
                                    )
                            exc = cm.exception
                            self.assertIn("primary training failure", str(exc))
                            self.assertIsInstance(exc.__cause__, KeyError)
                            sup = getattr(exc, "__suppressed_cleanup_errors__", ())
                            self.assertEqual(len(sup), 1)
                            self.assertIsInstance(sup[0], RuntimeError)
                            self.assertIn("worker close boom (both_body_and_close_fail)", str(sup[0]))
                            if hasattr(exc, "add_note"):
                                notes = getattr(exc, "__notes__", [])
                                self.assertTrue(
                                    any("worker close boom (both_body_and_close_fail)" in n for n in notes),
                                    notes,
                                )
                        else:
                            raise ValueError(case)

                        self.assertGreaterEqual(len(created_pfs), 1)
                        pf = created_pfs[0]
                        self.assertTrue(pf._closed)
                        self.assertFalse(pf._thread.is_alive())
                        # Repeated close on the same prefetcher must remain safe and idempotent.
                        pf.close()
                        self.assertEqual(_bc_worker_threads_alive(), [])
                        self.assertEqual(len(src._all_handles), 0)
                        self.assertEqual(len(samp._all_handles), 0)
                    finally:
                        samp.close()

            for c in (
                "normal",
                "normal_end_worker_close_fail",
                "body_fail_normal_close",
                "both_body_and_close_fail",
            ):
                with self.subTest(case=c):
                    _run_bc_case(c)

            # Also verify Joint IQL trainer preserves primary exception over StreamingIQLDataset close error
            rl_file = _make_rl_file(root / "iql_prio.tsv.gz", num_games=4, n_transitions=3)
            mod_i = _build_iql_model(dev, use_cql=True)
            opt_i = build_joint_iql_optimizer(mod_i, base_lr=1e-3, weight_decay=0.01, device=dev)
            with StreamingIQLDataset(
                rl_file, batch_size=2, reservoir_size=12, warmup_transitions=2, max_prefetch=2, seed=11
            ) as ds_i:
                rec_i = build_joint_iql_recipe(mod_i, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
                orig_td = ds_i._build_tensordict_batch
                b_cnt = {"n": 0}

                def _iql_close_fail(raw_b: dict[str, Tensor], *, batch_weight: float = 1.0) -> TensorDict:
                    b_cnt["n"] += 1
                    if b_cnt["n"] == 2:
                        ev = ds_i._stop_event
                        assert ev is not None
                        ev.wait(timeout=10.0)
                        raise OSError("iql close boom")
                    return orig_td(raw_b, batch_weight=batch_weight)

                def _iql_body_fail(loss: Tensor, _step: int) -> Tensor:
                    try:
                        raise KeyError("iql inner root")
                    except KeyError as inner:
                        raise ValueError("iql primary training failure") from inner

                with mock.patch.object(ds_i, "_build_tensordict_batch", side_effect=_iql_close_fail):
                    with self.assertRaises(ValueError) as cm_i:
                        train_joint_iql_batches(
                            mod_i,
                            ds_i,
                            opt_i,
                            recipe=rec_i,
                            device=dev,
                            max_steps=2,
                            loss_transform=_iql_body_fail,
                        )
                exc_i = cm_i.exception
                self.assertIn("iql primary training failure", str(exc_i))
                self.assertIsInstance(exc_i.__cause__, KeyError)
                sup_i = getattr(exc_i, "__suppressed_cleanup_errors__", ())
                self.assertEqual(len(sup_i), 1)
                self.assertIsInstance(sup_i[0], OSError)
                self.assertIn("iql close boom", str(sup_i[0]))
                self.assertEqual(_iql_worker_threads_alive(), [])

    # ------------------------------------------------------------------
    # Fix #3 (follow-up): 2-rank DDP fault injection (read fail & post-max_steps close fail)
    # ------------------------------------------------------------------
    def test_04_ddp_2rank_fault_injection_read_and_post_max_steps_close(self):
        require_or_skip_distributed(self, context="2-rank DDP read/close fault injection")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_file = _make_bc_file(root / "bc_ddp_fault.tsv.gz", num_games=2, steps_per_round=2)
            rl_file = _make_rl_file(root / "rl_ddp_fault.tsv.gz", num_games=3, n_transitions=3)

            # Warm caches on main process so both DDP ranks start deterministically cleanly.
            with SpoolingRoundBCDataSource(bc_file, cache_dir=root / "bc_spool", num_hash_buckets=2) as s0:
                sp0 = s0.create_sampler(
                    batch_size=2, seed=17, bucket_mult=2, rank=0, world_size=2, drop_last=False, schedule_dir=root / "bc_sched"
                )
                sp0.close()

            # Case 1 & 2: BC single-rank batch read failure (prefetch=2 and prefetch=0 direct)
            for bc_read_case in ("bc_read_fail_rank1", "bc_direct_read_fail_rank1"):
                with self.subTest(case=bc_read_case):
                    _run_2rank_workers("--worker-fault-ddp", bc_read_case, root, [str(bc_file)], timeout_s=45.0)
                    r0 = json.loads((root / f"{bc_read_case}_res_r0.json").read_text(encoding="utf-8"))
                    r1 = json.loads((root / f"{bc_read_case}_res_r1.json").read_text(encoding="utf-8"))
                    self.assertEqual(r0["forward_calls"], 0)
                    self.assertEqual(r1["forward_calls"], 0)
                    self.assertFalse(r0["entered_final_ckpt"])
                    self.assertFalse(r1["entered_final_ckpt"])
                    self.assertEqual(r1["raised_type"], "ValueError")
                    self.assertIn("rank1 corrupted round read", r1["raised_msg"])
                    self.assertEqual(r0["raised_type"], "RuntimeError")
                    self.assertIn("[propagated across DDP]", r0["raised_msg"])
                    self.assertIn("rank 1: ValueError: rank1 corrupted round read", r0["raised_msg"])

            # Case 3: BC single-rank prefetcher.close() failure after max_steps=1 (before final ckpt collective!)
            with self.subTest(case="bc_close_fail_post_max_steps_rank1"):
                _run_2rank_workers(
                    "--worker-fault-ddp", "bc_close_fail_post_max_steps_rank1", root, [str(bc_file)], timeout_s=45.0
                )
                r0 = json.loads((root / "bc_close_fail_post_max_steps_rank1_res_r0.json").read_text(encoding="utf-8"))
                r1 = json.loads((root / "bc_close_fail_post_max_steps_rank1_res_r1.json").read_text(encoding="utf-8"))
                self.assertGreater(r0["forward_calls"], 0)
                self.assertGreater(r1["forward_calls"], 0)
                self.assertFalse(r0["entered_final_ckpt"])
                self.assertFalse(r1["entered_final_ckpt"])
                self.assertEqual(r1["raised_type"], "OSError")
                self.assertIn("rank1 close disk read error", r1["raised_msg"])
                self.assertEqual(r0["raised_type"], "RuntimeError")
                self.assertIn("[propagated across DDP]", r0["raised_msg"])
                self.assertIn("rank 1: OSError: rank1 close disk read error", r0["raised_msg"])

            # Case 4 & 5: Joint IQL single-rank stream read fail & post-max_steps close fail
            for iql_case, exp_type, exp_sub in (
                ("iql_stream_read_fail_rank1", "ValueError", "rank1 iql read failure"),
                ("iql_stream_close_fail_post_max_steps_rank1", "OSError", "rank1 iql close error"),
            ):
                with self.subTest(case=iql_case):
                    _run_2rank_workers("--worker-fault-ddp", iql_case, root, [str(rl_file)], timeout_s=45.0)
                    r0 = json.loads((root / f"{iql_case}_res_r0.json").read_text(encoding="utf-8"))
                    r1 = json.loads((root / f"{iql_case}_res_r1.json").read_text(encoding="utf-8"))
                    if iql_case.endswith("read_fail_rank1"):
                        self.assertEqual(r0["forward_calls"], 0)
                        self.assertEqual(r1["forward_calls"], 0)
                    else:
                        self.assertGreater(r0["forward_calls"], 0)
                        self.assertGreater(r1["forward_calls"], 0)
                    self.assertFalse(r0["entered_final_ckpt"])
                    self.assertFalse(r1["entered_final_ckpt"])
                    self.assertEqual(r1["raised_type"], exp_type)
                    self.assertIn(exp_sub, r1["raised_msg"])
                    self.assertEqual(r0["raised_type"], "RuntimeError")
                    self.assertIn("[propagated across DDP]", r0["raised_msg"])
                    self.assertIn(f"rank 1: {exp_type}: {exp_sub}", r0["raised_msg"])

            # Case 6: Normal 2-rank BC + IQL with ghost batches, grad_accum=2, and final checkpoint save
            for ok_case, extra in (
                ("bc_normal_ghost_accum_ckpt", [str(bc_file)]),
                ("iql_normal_ghost_accum_ckpt", [str(rl_file)]),
            ):
                with self.subTest(case=ok_case):
                    _run_2rank_workers("--worker-fault-ddp", ok_case, root, extra, timeout_s=45.0)
                    r0 = json.loads((root / f"{ok_case}_res_r0.json").read_text(encoding="utf-8"))
                    r1 = json.loads((root / f"{ok_case}_res_r1.json").read_text(encoding="utf-8"))
                    self.assertIsNone(r0["raised_type"])
                    self.assertIsNone(r1["raised_type"])
                    self.assertTrue(r0["entered_final_ckpt"])
                    self.assertTrue(r1["entered_final_ckpt"])


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "--worker-iql-metrics":
        _worker_iql_metrics_ddp(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    elif len(sys.argv) >= 6 and sys.argv[1] == "--worker-fault-ddp":
        _worker_fault_ddp(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        unittest.main()
