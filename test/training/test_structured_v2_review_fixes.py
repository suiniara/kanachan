"""Targeted regression tests for the six Structured Dual-Decoder V2 fixes."""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch import Tensor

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
from kanachan.training.bc.streaming_v2 import (
    BoundedRoundPrefetcher,
    DiskLengthBucketBatchSampler,
    SpoolingRoundBCDataSource,
    UINT32_MAX,
    _INDEX_STRUCT,
    _UNSORTED_BATCH_DTYPE,
    _UNSORTED_INDEX_DTYPE,
    _external_merge_sorted_runs,
    _splitmix64_u64_vec,
    _validate_bc_round_capacity,
)
from kanachan.training.bc.trajectory_v2 import (
    TrajectoryBCModel,
    _expected_inactive_bc_param_ids,
    collate_round_batch,
)
from kanachan.training.core.optimizers import (
    adamw_parameter_groups,
    validate_optimizer_parameter_coverage,
)
from kanachan.training.core.test_env import require_or_skip_distributed
from kanachan.training.iql.joint_v2 import (
    attach_structured_v2_transition_features,
    build_joint_iql_optimizer,
    build_joint_iql_recipe,
    expected_inactive_iql_param_ids,
    load_joint_iql_checkpoint,
    train_joint_iql_batches,
)
from test.training.test_structured_v2_final_fixes import (
    _assert_state_close,
    _ddp_env,
    _free_port,
    _make_bc_file,
    _make_sparse_row,
    _wait_2rank_procs,
)


def _make_custom_rl_batch(
    *,
    cands_list: list[list[int]],
    actions_list: list[int],
    seed: int,
    weight: float = 1.0,
    eog_mask: list[bool] | None = None,
    use_results: bool = False,
) -> TensorDict:
    bsz = len(cands_list)
    rng = torch.Generator(device="cpu").manual_seed(seed)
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
                # Distinct scores per seat so ranks are deterministic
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
    del rng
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


def _make_uneven_iql_microbatches(*, use_results: bool = False) -> dict[str, TensorDict]:
    # Batch A: 1 choice (K=4) + 3 forced (K=1)
    mb_a = _make_custom_rl_batch(
        cands_list=[[4, 44, 84, 130], [4], [44], [84]],
        actions_list=[2, 0, 0, 0],
        seed=11,
        weight=1.0,
        eog_mask=[True, False, False, False],
        use_results=use_results,
    )
    # Batch B: 4 choices (K=4)
    mb_b = _make_custom_rl_batch(
        cands_list=[[4, 44, 84, 130], [8, 48, 88, 130], [12, 52, 92, 130], [4, 12, 48, 92]],
        actions_list=[1, 3, 0, 2],
        seed=22,
        weight=1.0,
        eog_mask=[False, True, False, True],
        use_results=use_results,
    )
    # Batch C: all-forced K=1 real microbatch
    mb_c = _make_custom_rl_batch(
        cands_list=[[4], [44], [84], [130]],
        actions_list=[0, 0, 0, 0],
        seed=33,
        weight=1.0,
        eog_mask=[False, False, True, False],
        use_results=use_results,
    )
    # Batch G: ghost microbatch (weight=0.0) with non-zero targets & mixed choices
    mb_g = _make_custom_rl_batch(
        cands_list=[[4, 44, 84, 130], [8, 48, 92, 130], [4], [44]],
        actions_list=[3, 1, 0, 0],
        seed=44,
        weight=0.0,
        eog_mask=[True, True, False, False],
        use_results=use_results,
    )
    return {"A": mb_a, "B": mb_b, "C": mb_c, "G": mb_g}


def _build_iql_with_kl_qr_fr(device: torch.device) -> JointStructuredIQLModule:
    torch.manual_seed(1234)
    mod = JointStructuredIQLModule(
        preset="v2_tiny",
        dimension=48,
        num_heads=4,
        dim_feedforward=96,
        n_d1_layers=1,
        n_d2_layers=1,
        discount_factor=0.99,
        expectile=0.7,
        final_rank=True,
        final_rank_weight=0.15,
        kl_coef=0.2,
        keep_bc_anchor=True,
        use_cql_quantile_head=True,
        num_quantiles=8,
        quantile_cql_alpha=1.0,
        cql_temperature=1.0,
        device=device,
        dtype=torch.float32,
    )
    # Perturb BC anchor so KL divergence & KL gradients are strictly non-zero.
    assert mod.bc_anchor_head is not None and mod.bc_anchor_head.mlp is not None
    with torch.no_grad():
        mod.bc_anchor_head.mlp[2].weight.add_(0.25)
        if mod.bc_anchor_head.mlp[2].bias is not None:
            mod.bc_anchor_head.mlp[2].bias.add_(-0.1)
    return mod


def _assert_iql_state_match(
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    path: str = "iql_state",
) -> None:
    # q1/q2_head.a_fc2.bias (dueling mean-subtraction) and policy_head.mlp.2.bias (softmax)
    # sit in exact shift-invariant nullspaces (true grad == 0), so float32 accumulation
    # rounding around ~1e-8 is amplified by AdamW eps=1e-8.
    nullspace_keys = {"q1_head.a_fc2.bias", "q2_head.a_fc2.bias", "policy_head.mlp.2.bias"}
    filtered_a = {k: v for k, v in actual.items() if k not in nullspace_keys}
    filtered_b = {k: v for k, v in expected.items() if k not in nullspace_keys}
    _assert_state_close(filtered_a, filtered_b, atol=atol, rtol=rtol, path=path)
    for k in nullspace_keys:
        if k in actual and k in expected:
            _assert_state_close(actual[k], expected[k], atol=2e-3, rtol=1.0, path=f"{path}.{k}")


def _worker_iql_ddp_norm(rank: int, world_size: int, case_name: str, out_dir: str) -> None:
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        dev = torch.device("cpu")
        out = Path(out_dir)
        mbs = _make_uneven_iql_microbatches(use_results=False)
        if case_name == "ab_accum1":
            local = [mbs["A"]] if rank == 0 else [mbs["B"]]
            grad_accum = 1
        elif case_name == "ab_accum2":
            # Split A and B evenly across 2 microbatches per rank
            a0 = mbs["A"][:2]
            a1 = mbs["A"][2:]
            b0 = mbs["B"][:2]
            b1 = mbs["B"][2:]
            local = [a0, a1] if rank == 0 else [b0, b1]
            grad_accum = 2
        elif case_name == "abcg_accum2":
            local = [mbs["A"], mbs["C"]] if rank == 0 else [mbs["B"], mbs["G"]]
            grad_accum = 2
        elif case_name == "abg_accum2":
            local = [mbs["A"], mbs["G"]] if rank == 0 else [mbs["B"], mbs["G"]]
            grad_accum = 2
        elif case_name == "forced_only":
            local = [mbs["C"]]
            grad_accum = 1
        else:
            raise ValueError(f"Unknown case {case_name}")

        mod = _build_iql_with_kl_qr_fr(dev)
        wrap = torch.nn.parallel.DistributedDataParallel(mod)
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
            max_grad_norm=1000.0,  # unclipped check for exact update parity
        )
        assert res["skipped_steps"] == 0
        if rank == 0:
            torch.save(
                {
                    "grads": captured_grads,
                    "state": {k: v.cpu() for k, v in mod.state_dict().items()},
                    "metrics": res["metrics"],
                },
                out / f"{case_name}_r0.pt",
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestStructuredV2ReviewFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Fix #1: External merge sort single-run record alignment
    # ------------------------------------------------------------------
    def test_01_external_sort_single_run_record_alignment_and_consumers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(2026)

            for label, dt, sort_fields, counts in (
                ("canon_72b", _UNSORTED_INDEX_DTYPE, ("first_line",), (0, 1, 910, 911, 8192, 8193)),
                ("sched_24b", _UNSORTED_BATCH_DTYPE, ("bkey", "id_offset"), (0, 1, 2730, 2731, 8192, 8193)),
            ):
                rec_size = dt.itemsize
                for n_rec in counts:
                    wd = root / f"{label}_{n_rec}"
                    wd.mkdir()
                    up = wd / "unsorted.bin"
                    arr = np.empty((n_rec,), dtype=dt)
                    if n_rec > 0:
                        if label == "canon_72b":
                            perm = rng.permutation(n_rec).astype("<u8")
                            arr["first_line"] = perm
                            arr["idx_bytes"] = rng.integers(0, 255, size=(n_rec, 32), dtype=np.uint8).tobytes()  # type: ignore[assignment]
                            arr_raw_idx = np.frombuffer(
                                rng.integers(0, 256, size=(n_rec * 32,), dtype=np.uint8).tobytes(),
                                dtype="V32",
                            )
                            arr_raw_sha = np.frombuffer(
                                rng.integers(0, 256, size=(n_rec * 32,), dtype=np.uint8).tobytes(),
                                dtype="V32",
                            )
                            arr["idx_bytes"] = arr_raw_idx
                            arr["rec_sha256"] = arr_raw_sha
                        else:
                            idx_u64 = np.arange(n_rec, dtype=np.uint64)
                            arr["bkey"] = _splitmix64_u64_vec(idx_u64 + np.uint64(7))
                            arr["id_offset"] = idx_u64.astype("<u8")
                            arr["count"] = np.uint32(4)
                            arr["pad"] = np.uint32(0)
                    arr.tofile(up)

                    chunks_seen: list[bytes] = []

                    def _emit_single(it: Any) -> None:
                        for ch in it:
                            self.assertGreater(len(ch), 0)
                            self.assertEqual(
                                len(ch) % rec_size,
                                0,
                                f"{label} n={n_rec} chunk len {len(ch)} not aligned to {rec_size}",
                            )
                            parsed = np.frombuffer(ch, dtype=dt)
                            self.assertEqual(int(parsed.shape[0]) * rec_size, len(ch))
                            chunks_seen.append(ch)

                    _external_merge_sorted_runs(
                        up,
                        wd,
                        dtype=dt,
                        sort_fields=sort_fields,
                        run_records=8192,
                        max_fan_in=16,
                        run_prefix=f"s_{label}",
                        emit_fn=_emit_single,
                    )
                    joined_single = b"".join(chunks_seen)
                    self.assertEqual(len(joined_single), n_rec * rec_size)
                    self.assertEqual([e.name for e in os.scandir(wd)], [])

                    # Verify strict sort & byte-exact parity against forced multi-run path
                    if n_rec in (911, 2731, 8192):
                        wd_m = root / f"{label}_{n_rec}_multi"
                        wd_m.mkdir()
                        up_m = wd_m / "unsorted.bin"
                        arr.tofile(up_m)
                        multi_chunks: list[bytes] = []

                        def _emit_multi(it: Any) -> None:
                            for ch in it:
                                self.assertGreater(len(ch), 0)
                                self.assertEqual(len(ch) % rec_size, 0)
                                np.frombuffer(ch, dtype=dt)
                                multi_chunks.append(ch)

                        _external_merge_sorted_runs(
                            up_m,
                            wd_m,
                            dtype=dt,
                            sort_fields=sort_fields,
                            run_records=256,
                            max_fan_in=4,
                            run_prefix=f"m_{label}",
                            emit_fn=_emit_multi,
                        )
                        joined_multi = b"".join(multi_chunks)
                        self.assertEqual(joined_single, joined_multi)
                        out_arr = np.frombuffer(joined_single, dtype=dt)
                        if len(sort_fields) == 1:
                            f0 = out_arr[sort_fields[0]]
                            self.assertTrue(bool(np.all(f0[1:] >= f0[:-1])))
                        else:
                            f0 = out_arr[sort_fields[0]]
                            f1 = out_arr[sort_fields[1]]
                            self.assertTrue(
                                bool(np.all((f0[1:] > f0[:-1]) | ((f0[1:] == f0[:-1]) & (f1[1:] >= f1[:-1]))))
                            )

                # Early stop & consumer exception cleanup in single-run path (n=8192)
                for stop_mode in ("early_stop", "raise"):
                    wd_c = root / f"{label}_{stop_mode}"
                    wd_c.mkdir()
                    up_c = wd_c / "unsorted.bin"
                    n_c = 8192
                    arr_c = np.zeros((n_c,), dtype=dt)
                    arr_c.tofile(up_c)

                    def _emit_abort(it: Any) -> None:
                        for ch in it:
                            np.frombuffer(ch, dtype=dt)
                            if stop_mode == "early_stop":
                                break
                            raise RuntimeError("consumer abort on single run")

                    if stop_mode == "raise":
                        with self.assertRaisesRegex(RuntimeError, "consumer abort on single run"):
                            _external_merge_sorted_runs(
                                up_c,
                                wd_c,
                                dtype=dt,
                                sort_fields=sort_fields,
                                run_records=8192,
                                max_fan_in=16,
                                run_prefix="c_run",
                                emit_fn=_emit_abort,
                            )
                    else:
                        _external_merge_sorted_runs(
                            up_c,
                            wd_c,
                            dtype=dt,
                            sort_fields=sort_fields,
                            run_records=8192,
                            max_fan_in=16,
                            run_prefix="c_run",
                            emit_fn=_emit_abort,
                        )
                    self.assertEqual([e.name for e in os.scandir(wd_c)], [])

            # Real consumer #1: DiskLengthBucketBatchSampler with 2731 & 8192 batches (single-run vs multi-run)
            for n_items in (2731, 8192):
                idx_p = root / f"sampler_{n_items}.index.bin"
                with idx_p.open("wb") as fp:
                    for i in range(n_items):
                        fp.write(_INDEX_STRUCT.pack(i * 100, 100, 10 + (i % 7), 10, 2, 0, i % 4))
                with DiskLengthBucketBatchSampler(
                    idx_p,
                    n_items,
                    batch_size=1,
                    seed=99,
                    bucket_mult=4,
                    window_items=16384,
                    schedule_dir=root / f"sched_single_{n_items}",
                ) as s_single, DiskLengthBucketBatchSampler(
                    idx_p,
                    n_items,
                    batch_size=1,
                    seed=99,
                    bucket_mult=4,
                    window_items=16384,
                    merge_run_batches=256,
                    schedule_dir=root / f"sched_multi_{n_items}",
                ) as s_multi:
                    self.assertEqual(s_single.total_batches, n_items)
                    self.assertEqual(
                        s_single._sched_path.read_bytes(),  # type: ignore[union-attr]
                        s_multi._sched_path.read_bytes(),  # type: ignore[union-attr]
                    )
                    self.assertEqual(
                        s_single._ids_path.read_bytes(),  # type: ignore[union-attr]
                        s_multi._ids_path.read_bytes(),  # type: ignore[union-attr]
                    )
                    self.assertEqual(sorted(s_single.assigned_sample_indices()), list(range(n_items)))

            # Real consumer #2: SpoolingRoundBCDataSource with 114 games (912 rounds > 910 single-run 72B boundary)
            bc_912 = _make_bc_file(root / "bc_912.tsv.gz", num_games=114, steps_per_round=2, seed=7)
            with SpoolingRoundBCDataSource(bc_912, cache_dir=root / "spool_single", num_hash_buckets=8) as ds_s:
                self.assertEqual(len(ds_s), 912)
                orig_merge = bc_streaming_mod._external_merge_sorted_runs

                def _force_multi_merge(*a: Any, **kw: Any) -> Any:
                    kw["run_records"] = 128
                    kw["max_fan_in"] = 4
                    return orig_merge(*a, **kw)

                with mock.patch.object(bc_streaming_mod, "_external_merge_sorted_runs", side_effect=_force_multi_merge):
                    with SpoolingRoundBCDataSource(
                        bc_912, cache_dir=root / "spool_multi", num_hash_buckets=8
                    ) as ds_m:
                        self.assertEqual(ds_s.ordered_sample_sha256, ds_m.ordered_sample_sha256)
                        self.assertEqual(ds_s.index_path.read_bytes(), ds_m.index_path.read_bytes())

    # ------------------------------------------------------------------
    # Fix #2: IQL normalization under gradient accumulation & DDP
    # ------------------------------------------------------------------
    def test_02_iql_effective_choice_normalization_accum_ddp_forced_ghost(self):
        dev = torch.device("cpu")
        mbs = _make_uneven_iql_microbatches(use_results=False)
        full_ab = _cat_rl_batches([mbs["A"], mbs["B"]])
        full_abc = _cat_rl_batches([mbs["A"], mbs["B"], mbs["C"]])

        def _direct_full_ref(full_batch: TensorDict) -> tuple[dict[str, Tensor], dict[str, Any], dict[str, Any]]:
            m_ref = _build_iql_with_kl_qr_fr(dev)
            o_ref = build_joint_iql_optimizer(m_ref, base_lr=1e-3, weight_decay=0.01, device=dev)
            o_ref.zero_grad(set_to_none=True)
            out_ref = m_ref(full_batch)
            out_ref["loss"].backward()
            grads_ref = {
                n: p.grad.detach().cpu().clone()
                for n, p in m_ref.named_parameters()
                if p.grad is not None
            }
            o_ref.step()
            m_ref.update_targets()
            return grads_ref, {k: v.cpu() for k, v in m_ref.state_dict().items()}, {
                k: float(v.detach().item()) for k, v in out_ref.items() if v.ndim == 0
            }

        ref_ab_grads, ref_ab_state, ref_ab_metrics = _direct_full_ref(full_ab)
        ref_abc_grads, ref_abc_state, _ = _direct_full_ref(full_abc)

        # Prove naive unweighted microbatch mean produces DIFFERENT policy/CQL gradients!
        m_naive = _build_iql_with_kl_qr_fr(dev)
        o_naive = build_joint_iql_optimizer(m_naive, base_lr=1e-3, weight_decay=0.01, device=dev)
        o_naive.zero_grad(set_to_none=True)
        (0.5 * m_naive(mbs["A"])["loss"]).backward()
        (0.5 * m_naive(mbs["B"])["loss"]).backward()
        pol_diff = (
            m_naive.policy_head.mlp[2].weight.grad - ref_ab_grads["policy_head.mlp.2.weight"]
        ).abs().max().item()
        cql_diff = (
            m_naive.quantile_q_head.fc2.weight.grad - ref_ab_grads["quantile_q_head.fc2.weight"]  # type: ignore[union-attr]
        ).abs().max().item()
        self.assertGreater(pol_diff, 1e-3, "Uneven choice counts should expose naive microbatch bias in policy")
        self.assertGreater(cql_diff, 5e-4, "Uneven choice counts should expose naive microbatch bias in CQL")

        # Single-process split cases via train_joint_iql_batches
        for label, seq_batches, grad_accum, exp_grads, exp_state in (
            ("split_ab", [mbs["A"], mbs["B"]], 2, ref_ab_grads, ref_ab_state),
            ("split_abc", [mbs["A"], mbs["B"], mbs["C"]], 3, ref_abc_grads, ref_abc_state),
            ("split_abg", [mbs["A"], mbs["B"], mbs["G"]], 3, ref_ab_grads, ref_ab_state),
        ):
            mod = _build_iql_with_kl_qr_fr(dev)
            opt = build_joint_iql_optimizer(mod, base_lr=1e-3, weight_decay=0.01, device=dev)
            rec = build_joint_iql_recipe(mod, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
            cap: dict[str, Tensor] = {}

            def _cap(_m: Any, _o: Any, _s: int, dst: dict[str, Tensor] = cap, mdl: JointStructuredIQLModule = mod) -> None:
                dst.update({n: p.grad.detach().cpu().clone() for n, p in mdl.named_parameters() if p.grad is not None})

            res = train_joint_iql_batches(
                mod,
                seq_batches,
                opt,
                recipe=rec,
                device=dev,
                grad_accum_steps=grad_accum,
                post_backward_hook=_cap,
                max_grad_norm=1000.0,
            )
            self.assertEqual(res["optimizer_steps"], 1)
            _assert_state_close(cap, exp_grads, atol=1e-5, rtol=1e-5, path=f"{label}_grads")
            # AdamW (eps=1e-8) amplifies ~1e-9 FP32 reduction order diffs on near-zero grads to ~1e-5.
            _assert_iql_state_match(mod.state_dict(), exp_state, atol=1e-4, rtol=1e-4, path=f"{label}_state")

        # Also verify exact ALL-parameter update parity (including nullspace biases) under SGD
        m_sgd_ref = _build_iql_with_kl_qr_fr(dev)
        o_sgd_ref = torch.optim.SGD([p for p in m_sgd_ref.parameters() if p.requires_grad], lr=1e-2)
        o_sgd_ref.zero_grad(set_to_none=True)
        m_sgd_ref(full_ab)["loss"].backward()
        o_sgd_ref.step()
        m_sgd_ref.update_targets()
        m_sgd_sp = _build_iql_with_kl_qr_fr(dev)
        o_sgd_sp = torch.optim.SGD([p for p in m_sgd_sp.parameters() if p.requires_grad], lr=1e-2)
        rec_sgd = build_joint_iql_recipe(m_sgd_sp, base_lr=1e-2, weight_decay=0.0, decoder1_lr_scale=1.0)
        train_joint_iql_batches(
            m_sgd_sp, [mbs["A"], mbs["B"]], o_sgd_sp, recipe=rec_sgd, device=dev, grad_accum_steps=2, max_grad_norm=1000.0
        )
        _assert_state_close(m_sgd_sp.state_dict(), m_sgd_ref.state_dict(), atol=1e-6, rtol=1e-6, path="sgd_all_params")

        # Global zero choices (all forced K=1): graph stays connected, policy/CQL zero, V/Q/QR update
        mod_f = _build_iql_with_kl_qr_fr(dev)
        # New critics start exactly at V=Q=0. Give the forced rows a known,
        # nonzero expectile target to test that V still learns from them.
        with torch.no_grad():
            mod_f.q1_target_head.v_fc2.bias.fill_(0.5)
            mod_f.q2_target_head.v_fc2.bias.fill_(0.75)
        opt_f = build_joint_iql_optimizer(mod_f, base_lr=1e-3, weight_decay=0.01, device=dev)
        rec_f = build_joint_iql_recipe(mod_f, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
        v_pre = mod_f.value_head.layers[2].weight.detach().clone()
        out_f = mod_f(mbs["C"])
        self.assertEqual(float(out_f["loss_pi"].item()), 0.0)
        self.assertEqual(float(out_f["cql_loss"].item()), 0.0)
        self.assertIsNotNone(out_f["loss"].grad_fn)
        res_f = train_joint_iql_batches(
            mod_f, [mbs["C"]], opt_f, recipe=rec_f, device=dev, grad_accum_steps=1
        )
        self.assertEqual(res_f["optimizer_steps"], 1)
        self.assertFalse(torch.equal(v_pre, mod_f.value_head.layers[2].weight))

        # Legacy next["results"] + sparse labels are valid only on EOG rows.
        mbs_res = _make_uneven_iql_microbatches(use_results=True)
        full_res_ab = _cat_rl_batches([mbs_res["A"], mbs_res["B"]])
        ref_res_grads, ref_res_state, _ = _direct_full_ref(full_res_ab)
        mod_r = _build_iql_with_kl_qr_fr(dev)
        opt_r = build_joint_iql_optimizer(mod_r, base_lr=1e-3, weight_decay=0.01, device=dev)
        rec_r = build_joint_iql_recipe(mod_r, base_lr=1e-3, weight_decay=0.01, decoder1_lr_scale=0.25)
        cap_r: dict[str, Tensor] = {}
        train_joint_iql_batches(
            mod_r,
            [mbs_res["A"], mbs_res["B"]],
            opt_r,
            recipe=rec_r,
            device=dev,
            grad_accum_steps=2,
            post_backward_hook=lambda _m, _o, _s: cap_r.update(
                {n: p.grad.detach().cpu().clone() for n, p in mod_r.named_parameters() if p.grad is not None}
            ),
            max_grad_norm=1000.0,
        )
        _assert_state_close(cap_r, ref_res_grads, atol=1e-5, rtol=1e-5, path="final_rank_results_grads")
        _assert_iql_state_match(mod_r.state_dict(), ref_res_state, atol=1e-5, rtol=1e-5, path="final_rank_results_state")

        # An unlabeled non-EOG row must leave the terminal rank gradient unchanged.
        eog_row = _make_custom_rl_batch(
            cands_list=[[4, 44]], actions_list=[0], seed=55, eog_mask=[True], use_results=True
        )
        non_eog_row = _make_custom_rl_batch(
            cands_list=[[4, 44]], actions_list=[1], seed=56, eog_mask=[False], use_results=True
        )
        m_fr1 = _build_iql_with_kl_qr_fr(dev)
        m_fr1.final_rank_weight = 1.0
        m_fr1(eog_row)["loss"].backward()
        g_fr_1 = m_fr1.value_head.final_rank.weight.grad.detach().clone()  # type: ignore[union-attr]
        m_fr2 = _build_iql_with_kl_qr_fr(dev)
        m_fr2.final_rank_weight = 1.0
        out_fr2 = m_fr2(_cat_rl_batches([eog_row, non_eog_row]))
        self.assertEqual(out_fr2["rank_den"].item(), 1.0)
        out_fr2["loss"].backward()
        g_fr_2 = m_fr2.value_head.final_rank.weight.grad.detach().clone()  # type: ignore[union-attr]
        self.assertGreater(float(g_fr_1.abs().sum()), 0.0)
        torch.testing.assert_close(g_fr_2, g_fr_1, atol=1e-6, rtol=1e-6)

        # 2-rank DDP verification across all scenarios
        require_or_skip_distributed(self, context="2-rank IQL choice-count normalization")
        with tempfile.TemporaryDirectory() as tmp:
            for case_name, exp_grads, exp_state in (
                ("ab_accum1", ref_ab_grads, ref_ab_state),
                ("ab_accum2", ref_ab_grads, ref_ab_state),
                ("abcg_accum2", ref_abc_grads, ref_abc_state),
                ("abg_accum2", ref_ab_grads, ref_ab_state),
            ):
                port = _free_port()
                procs = [
                    subprocess.Popen(
                        [sys.executable, "-B", __file__, "--worker-iql-ddp", str(rank), "2", case_name, tmp],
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
                _wait_2rank_procs(procs, label=f"iql_ddp_{case_name}")
                saved = torch.load(Path(tmp) / f"{case_name}_r0.pt", map_location="cpu", weights_only=True)
                _assert_state_close(saved["grads"], exp_grads, atol=1e-5, rtol=1e-5, path=f"ddp_{case_name}_grads")
                # AdamW (eps=1e-8) amplifies ~1e-9 FP32 reduction order diffs on near-zero grads to ~1e-5.
                _assert_iql_state_match(saved["state"], exp_state, atol=1e-4, rtol=1e-4, path=f"ddp_{case_name}_state")

            port_f = _free_port()
            procs_f = [
                subprocess.Popen(
                    [sys.executable, "-B", __file__, "--worker-iql-ddp", str(rank), "2", "forced_only", tmp],
                    cwd=REPO_ROOT,
                    env=_ddp_env(rank, 2, port_f),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                for rank in (0, 1)
            ]
            _wait_2rank_procs(procs_f, label="iql_ddp_forced_only")
            saved_f = torch.load(Path(tmp) / "forced_only_r0.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved_f["metrics"]["loss_pi"], 0.0)
            self.assertEqual(saved_f["metrics"]["cql_loss"], 0.0)
        del ref_ab_metrics

    # ------------------------------------------------------------------
    # Fix #3: flat546 action-value distinguishability in DuelingQHead & QuantileQHead
    # ------------------------------------------------------------------
    def test_03_flat546_q_heads_action_distinguishability_and_checkpoint_contract(self):
        dev = torch.device("cpu")
        torch.manual_seed(777)

        # Factorized heads remain untouched
        mod_fac = JointStructuredIQLModule(
            preset="v2_tiny",
            dimension=48,
            num_heads=4,
            dim_feedforward=96,
            n_d1_layers=1,
            n_d2_layers=1,
            head_type="factorized",
            use_cql_quantile_head=True,
            num_quantiles=8,
            device=dev,
            dtype=torch.float32,
        )
        self.assertEqual(mod_fac.q1_head.a_fc2.weight.shape[0], 1)
        self.assertEqual(mod_fac.quantile_q_head.fc1.in_features, 96)  # type: ignore[union-attr]
        rec_fac = build_joint_iql_recipe(mod_fac, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25)
        self.assertNotIn("q_head_mode", rec_fac["iql"])

        # flat546 module preserves backbone ablation (no candidate tokens / cand_dyn_router)
        mod = JointStructuredIQLModule(
            zero_init_critics=False,  # Exercise action-specific readouts before any update.
            preset="v2_tiny",
            dimension=48,
            num_heads=4,
            dim_feedforward=96,
            n_d1_layers=1,
            n_d2_layers=1,
            head_type="flat546",
            use_cql_quantile_head=True,
            num_quantiles=8,
            quantile_cql_alpha=0.1,
            device=dev,
            dtype=torch.float32,
        )
        self.assertIsNone(mod.backbone.decoder2.cand_dyn_router)
        self.assertIsNone(mod.backbone.decoder2.cand_proj)
        self.assertEqual(mod.q1_head.head_type, "flat546")
        self.assertEqual(mod.q1_head.a_fc2.out_features, NUM_TYPES_OF_ACTIONS)
        self.assertEqual(mod.q1_target_head.a_fc2.out_features, NUM_TYPES_OF_ACTIONS)
        self.assertEqual(mod.quantile_q_head.head_type, "flat546")  # type: ignore[union-attr]
        # Independent twin Q initialization
        self.assertFalse(torch.allclose(mod.q1_head.a_fc2.weight, mod.q2_head.a_fc2.weight))

        batch = _make_custom_rl_batch(
            cands_list=[[4, 44, 84], [4, 44, 84]],
            actions_list=[0, 1],
            seed=91,
        )
        cands = batch["candidates"]
        enc = mod.backbone.forward_structured(
            batch["v2_tile_feats"],
            batch["v2_events"],
            batch["v2_event_len"],
            batch["v2_global_feats"],
            batch["v2_player_feats"],
            batch["v2_cand_ids"],
            batch["v2_cand_mask"],
            batch["v2_cand_mode"],
            batch["v2_cand_dyn"],
        )
        # h_val invariant to cand_dyn modifications (flat ablation property)
        enc_dyn_zero = mod.backbone.forward_structured(
            batch["v2_tile_feats"],
            batch["v2_events"],
            batch["v2_event_len"],
            batch["v2_global_feats"],
            batch["v2_player_feats"],
            batch["v2_cand_ids"],
            batch["v2_cand_mask"],
            batch["v2_cand_mode"],
            torch.zeros_like(batch["v2_cand_dyn"]),
        )
        torch.testing.assert_close(enc[:, 0], enc_dyn_zero[:, 0], atol=0.0, rtol=0.0)

        # Distinct values for distinct legal actions in same state + PAD slots zero
        q1_init = mod.q1_head(cands, enc)
        q2_init = mod.q2_head(cands, enc)
        qq_init = mod.quantile_q_head(cands, enc)  # type: ignore[misc]
        self.assertNotAlmostEqual(float(q1_init[0, 0]), float(q1_init[0, 1]), places=5)
        self.assertNotAlmostEqual(float(q2_init[0, 0]), float(q2_init[0, 1]), places=5)
        self.assertFalse(torch.allclose(qq_init[0, 0], qq_init[0, 1]))
        self.assertTrue(bool((q1_init[:, 3:] == 0.0).all()))
        self.assertTrue(bool((qq_init[:, 3:] == 0.0).all()))

        # Candidate order permutation invariance when aligned by global action ID
        perm_cands = cands.clone()
        perm_cands[:, :3] = torch.tensor([84, 4, 44], dtype=torch.int32)
        q1_perm = mod.q1_head(perm_cands, enc)
        qq_perm = mod.quantile_q_head(perm_cands, enc)  # type: ignore[misc]
        torch.testing.assert_close(q1_perm[:, 0], q1_init[:, 2], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(q1_perm[:, 1], q1_init[:, 0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(q1_perm[:, 2], q1_init[:, 1], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(qq_perm[:, 0], qq_init[:, 2], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(qq_perm[:, 1], qq_init[:, 0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(qq_perm[:, 2], qq_init[:, 1], atol=1e-6, rtol=1e-6)

        # K=1 behavior
        cands_k1 = torch.full_like(cands, PAD_ACTION_ID)
        cands_k1[:, 0] = 44
        v_pred = mod.value_head(enc[:1])
        q1_k1 = mod.q1_head(cands_k1[:1], enc[:1])
        qq_k1 = mod.quantile_q_head(cands_k1[:1], enc[:1])  # type: ignore[misc]
        self.assertTrue(bool((q1_k1[:, 1:] == 0.0).all()))
        self.assertTrue(bool((qq_k1[:, 1:] == 0.0).all()))
        self.assertTrue(bool(torch.isfinite(q1_k1).all()))
        self.assertTrue(bool(torch.isfinite(qq_k1).all()))
        del v_pred

        # Supervised learning separates two legal actions & reverses gap when targets flip
        single_cands = torch.full((1, MAX_NUM_ACTION_CANDIDATES), PAD_ACTION_ID, dtype=torch.int32)
        single_cands[0, :2] = torch.tensor([4, 44], dtype=torch.int32)
        enc_fixed = enc[:1].detach()

        def _fit_targets(t0: float, t1: float) -> tuple[float, float, float, float]:
            q_opt = torch.optim.AdamW(
                [*mod.q1_head.parameters(), *mod.q2_head.parameters(), *mod.quantile_q_head.parameters()],  # type: ignore[union-attr]
                lr=2e-2,
            )
            tgt_2 = torch.tensor([[t0, t1]], dtype=torch.float32)
            for _ in range(40):
                q_opt.zero_grad()
                q1_p = mod.q1_head(single_cands, enc_fixed)[:, :2]
                q2_p = mod.q2_head(single_cands, enc_fixed)[:, :2]
                qq_p = mod.quantile_q_head(single_cands, enc_fixed)[:, :2].mean(dim=-1)  # type: ignore[misc]
                loss = (
                    (q1_p - tgt_2).square().mean()
                    + (q2_p - tgt_2).square().mean()
                    + (qq_p - tgt_2).square().mean()
                )
                loss.backward()
                q_opt.step()
            with torch.no_grad():
                q1_f = mod.q1_head(single_cands, enc_fixed)[0, :2]
                qq_f = mod.quantile_q_head(single_cands, enc_fixed)[0, :2].mean(dim=-1)  # type: ignore[misc]
            return float(q1_f[0]), float(q1_f[1]), float(qq_f[0]), float(qq_f[1])

        q1_a, q1_b, qq_a, qq_b = _fit_targets(+2.0, -2.0)
        self.assertGreater(q1_a - q1_b, 2.0)
        self.assertGreater(qq_a - qq_b, 2.0)
        q1_a2, q1_b2, qq_a2, qq_b2 = _fit_targets(-2.0, +2.0)
        self.assertLess(q1_a2 - q1_b2, -2.0)
        self.assertLess(qq_a2 - qq_b2, -2.0)

        # Target EMA update(valid=False / True) & checkpoint save/reload + fail-closed legacy rejection
        tgt_snap = mod.q1_target_head.a_fc2.weight.detach().clone()
        mod.update_targets(valid=False)
        torch.testing.assert_close(mod.q1_target_head.a_fc2.weight, tgt_snap, atol=0.0, rtol=0.0)
        mod.update_targets(tau=0.5, valid=True)
        self.assertFalse(torch.allclose(mod.q1_target_head.a_fc2.weight, tgt_snap))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            opt = build_joint_iql_optimizer(mod, base_lr=1e-4, weight_decay=0.01, device=dev)
            rec = build_joint_iql_recipe(mod, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25)
            self.assertEqual(rec["iql"]["q_head_mode"], "flat546_global")
            res = train_joint_iql_batches(
                mod,
                [batch],
                opt,
                recipe=rec,
                device=dev,
                ckpt_dir=root / "ckpt",
                checkpoint_every=1,
            )
            self.assertEqual(res["optimizer_steps"], 1)
            ckpt_p = root / "ckpt/joint-iql-1.pt"
            mod_reload = JointStructuredIQLModule(
                preset="v2_tiny",
                dimension=48,
                num_heads=4,
                dim_feedforward=96,
                n_d1_layers=1,
                n_d2_layers=1,
                head_type="flat546",
                use_cql_quantile_head=True,
                num_quantiles=8,
                quantile_cql_alpha=0.1,
                device=dev,
                dtype=torch.float32,
            )
            opt_reload = build_joint_iql_optimizer(
                mod_reload, base_lr=1e-4, weight_decay=0.01, device=dev
            )
            load_joint_iql_checkpoint(ckpt_p, mod_reload, opt_reload, expected_recipe=rec)
            _assert_state_close(mod.state_dict(), mod_reload.state_dict(), atol=0.0, rtol=0.0)

            # Tamper checkpoint to simulate legacy flat546 recipe (missing q_head_mode)
            legacy_payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            legacy_payload["recipe"]["iql"].pop("q_head_mode", None)
            legacy_ckpt = root / "legacy_recipe.pt"
            torch.save(legacy_payload, legacy_ckpt)
            with self.assertRaisesRegex(ValueError, "legacy flat546 Q-head"):
                load_joint_iql_checkpoint(legacy_ckpt, mod_reload, opt_reload, expected_recipe=rec)

            # Even if recipe matches, mismatched legacy Q-head shapes must raise RuntimeError (never drop)
            bad_w_payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            bad_w_payload["model"]["q1_head.a_fc2.weight"] = torch.zeros((1, 48), dtype=torch.float32)
            bad_w_ckpt = root / "legacy_shapes.pt"
            torch.save(bad_w_payload, bad_w_ckpt)
            with self.assertRaises(RuntimeError):
                load_joint_iql_checkpoint(bad_w_ckpt, mod_reload, opt_reload, expected_recipe=rec)

    # ------------------------------------------------------------------
    # Fix #4: spatial_only keeps shared suit_emb / rank_emb trainable
    # ------------------------------------------------------------------
    def test_04_spatial_only_shared_tile_embeddings_bc_and_iql(self):
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            bc_file = _make_bc_file(Path(tmp) / "sp_bc.tsv.gz", num_games=1, steps_per_round=2)
            with SpoolingRoundBCDataSource(bc_file, cache_dir=Path(tmp) / "sp_cache") as ds:
                rounds = [ds[i] for i in range(4)]
        bc_batch = collate_round_batch(rounds)
        rl_batch = _make_uneven_iql_microbatches()["B"]

        def _assert_opt_once(opt: torch.optim.Optimizer, params: list[torch.nn.Parameter], should_be_present: bool) -> None:
            all_opt_ids = [id(p) for g in opt.param_groups for p in g["params"]]
            for p in params:
                cnt = all_opt_ids.count(id(p))
                self.assertEqual(cnt, 1 if should_be_present else 0)

        # A. BC spatial_only: (1) no next-event head, (2) weight=0, (3) active next-event head
        for use_nev, nev_w in ((False, 0.0), (True, 0.0), (True, 0.2)):
            torch.manual_seed(501)
            bm = TrajectoryBCModel(
                preset="spatial_only",
                dimension=48,
                num_heads=4,
                dim_feedforward=96,
                n_d1_layers=0,
                n_d2_layers=1,
                use_next_event_head=use_nev,
                next_event_weight=nev_w,
                use_final_rank_head=False,
                device=dev,
                dtype=torch.float32,
            )
            suit_w = bm.backbone.tile_emb.suit_emb.weight
            rank_w = bm.backbone.tile_emb.rank_emb.weight
            red5_w = bm.backbone.tile_emb.red5_emb.weight
            d1_mem_w = bm.backbone.decoder1.disabled_d1_mem.weight  # type: ignore[union-attr]
            kind_w = bm.backbone.decoder1.kind_emb.weight
            no_ev_w = bm.backbone.decoder1.no_event_seat_emb.weight

            self.assertTrue(suit_w.requires_grad)
            self.assertTrue(rank_w.requires_grad)
            self.assertTrue(d1_mem_w.requires_grad)
            self.assertFalse(no_ev_w.requires_grad)
            expect_ev_active = use_nev and nev_w > 0.0
            self.assertEqual(red5_w.requires_grad, expect_ev_active)
            self.assertEqual(kind_w.requires_grad, expect_ev_active)

            opt_b = torch.optim.AdamW(adamw_parameter_groups(bm, 0.01), lr=5e-3)
            validate_optimizer_parameter_coverage(
                bm, opt_b, inactive_param_ids=_expected_inactive_bc_param_ids(bm), context="spatial_bc"
            )
            _assert_opt_once(opt_b, [suit_w, rank_w, d1_mem_w], True)
            _assert_opt_once(opt_b, [no_ev_w], False)
            _assert_opt_once(opt_b, [red5_w, kind_w], expect_ev_active)

            snap_suit = suit_w.detach().clone()
            snap_rank = rank_w.detach().clone()
            snap_red5 = red5_w.detach().clone()
            snap_kind = kind_w.detach().clone()
            snap_d1m = d1_mem_w.detach().clone()
            opt_b.zero_grad()
            loss_b = bm(bc_batch)["loss"]
            loss_b.backward()
            self.assertIsNotNone(suit_w.grad)
            self.assertIsNotNone(rank_w.grad)
            self.assertGreater(float(suit_w.grad.abs().sum()), 0.0)
            self.assertGreater(float(rank_w.grad.abs().sum()), 0.0)
            self.assertGreater(float(d1_mem_w.grad.abs().sum()), 0.0)  # type: ignore[union-attr]
            opt_b.step()
            self.assertFalse(torch.equal(suit_w, snap_suit))
            self.assertFalse(torch.equal(rank_w, snap_rank))
            self.assertFalse(torch.equal(d1_mem_w, snap_d1m))
            if expect_ev_active:
                self.assertGreater(float(red5_w.grad.abs().sum()), 0.0)  # type: ignore[union-attr]
                self.assertGreater(float(kind_w.grad.abs().sum()), 0.0)  # type: ignore[union-attr]
                self.assertFalse(torch.equal(red5_w, snap_red5))
                self.assertFalse(torch.equal(kind_w, snap_kind))
            else:
                self.assertIsNone(red5_w.grad)
                self.assertIsNone(kind_w.grad)
                torch.testing.assert_close(red5_w, snap_red5, atol=0.0, rtol=0.0)
                torch.testing.assert_close(kind_w, snap_kind, atol=0.0, rtol=0.0)

        # B. IQL spatial_only across freeze configs
        for frz_d1, frz_tile, expect_tile_train, expect_d1m_train in (
            (False, None, True, True),
            (False, False, True, True),
            (True, False, True, False),
            (False, True, False, True),
            (True, None, False, False),
        ):
            torch.manual_seed(502)
            im = JointStructuredIQLModule(
                preset="spatial_only",
                dimension=48,
                num_heads=4,
                dim_feedforward=96,
                n_d1_layers=0,
                n_d2_layers=1,
                freeze_decoder1=frz_d1,
                freeze_shared_tile_emb=frz_tile,
                device=dev,
                dtype=torch.float32,
            )
            suit_w = im.backbone.tile_emb.suit_emb.weight
            rank_w = im.backbone.tile_emb.rank_emb.weight
            red5_w = im.backbone.tile_emb.red5_emb.weight
            d1_mem_w = im.backbone.decoder1.disabled_d1_mem.weight  # type: ignore[union-attr]
            kind_w = im.backbone.decoder1.kind_emb.weight

            self.assertEqual(suit_w.requires_grad, expect_tile_train)
            self.assertEqual(rank_w.requires_grad, expect_tile_train)
            self.assertEqual(d1_mem_w.requires_grad, expect_d1m_train)
            self.assertFalse(red5_w.requires_grad)
            self.assertFalse(kind_w.requires_grad)

            opt_i = build_joint_iql_optimizer(im, base_lr=5e-3, weight_decay=0.01, device=dev)
            validate_optimizer_parameter_coverage(
                im, opt_i, inactive_param_ids=expected_inactive_iql_param_ids(im), context="spatial_iql"
            )
            _assert_opt_once(opt_i, [suit_w, rank_w], expect_tile_train)
            _assert_opt_once(opt_i, [d1_mem_w], expect_d1m_train)
            _assert_opt_once(opt_i, [red5_w, kind_w], False)

            snap_suit = suit_w.detach().clone()
            snap_rank = rank_w.detach().clone()
            snap_red5 = red5_w.detach().clone()
            snap_kind = kind_w.detach().clone()
            snap_d1m = d1_mem_w.detach().clone()
            opt_i.zero_grad()
            im(rl_batch)["loss"].backward()
            opt_i.step()

            torch.testing.assert_close(red5_w, snap_red5, atol=0.0, rtol=0.0)
            torch.testing.assert_close(kind_w, snap_kind, atol=0.0, rtol=0.0)
            if expect_tile_train:
                self.assertIsNotNone(suit_w.grad)
                self.assertIsNotNone(rank_w.grad)
                self.assertGreater(float(suit_w.grad.abs().sum()), 0.0)
                self.assertGreater(float(rank_w.grad.abs().sum()), 0.0)
                self.assertFalse(torch.equal(suit_w, snap_suit))
                self.assertFalse(torch.equal(rank_w, snap_rank))
            else:
                torch.testing.assert_close(suit_w, snap_suit, atol=0.0, rtol=0.0)
                torch.testing.assert_close(rank_w, snap_rank, atol=0.0, rtol=0.0)
            if expect_d1m_train:
                self.assertFalse(torch.equal(d1_mem_w, snap_d1m))
            else:
                torch.testing.assert_close(d1_mem_w, snap_d1m, atol=0.0, rtol=0.0)

    # ------------------------------------------------------------------
    # Fix #5: BoundedRoundPrefetcher preserves worker errors on early close
    # ------------------------------------------------------------------
    def test_05_prefetcher_worker_exception_on_early_close_races(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_file = _make_bc_file(root / "pf_race.tsv.gz", num_games=4, steps_per_round=2)
            with SpoolingRoundBCDataSource(bc_file, cache_dir=root / "spool") as src:
                with src.create_sampler(batch_size=2, seed=42, bucket_mult=2) as samp:
                    orig_get_rounds = src.get_rounds

                    # 1. Exact race: num_workers=2, task 0 blocked on Event, task 1 fails first;
                    #    verify task 1 future is done+failed BEFORE close(), WITHOUT waiting for _worker_error!
                    task0_started = threading.Event()
                    task0_release = threading.Event()
                    task1_future_done = threading.Event()
                    submitted_futs: list[concurrent.futures.Future[Any]] = []
                    RealPool = concurrent.futures.ThreadPoolExecutor

                    class _SpyPool(RealPool):
                        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                            fut = super().submit(fn, *args, **kwargs)
                            idx = len(submitted_futs)
                            submitted_futs.append(fut)
                            if idx == 1:
                                fut.add_done_callback(lambda _f: task1_future_done.set())
                            return fut

                    def _raced_get_rounds(idxs: Any) -> Any:
                        tid = getattr(_raced_get_rounds, "_call_id", 0)
                        _raced_get_rounds._call_id = tid + 1  # type: ignore[attr-defined]
                        if idxs == first_batch_idxs:
                            task0_started.set()
                            task0_release.wait(timeout=10.0)
                            return orig_get_rounds(idxs)
                        if idxs == second_batch_idxs:
                            raise RuntimeError("task1 deterministic boom")
                        return orig_get_rounds(idxs)

                    samp.reset_epoch(0)
                    all_b = list(samp.iter_pending_indexed_batches())
                    self.assertGreaterEqual(len(all_b), 4)
                    first_batch_idxs = all_b[0][1]
                    second_batch_idxs = all_b[1][1]

                    with (
                        mock.patch.object(concurrent.futures, "ThreadPoolExecutor", _SpyPool),
                        mock.patch.object(src, "get_rounds", side_effect=_raced_get_rounds),
                    ):
                        samp.reset_epoch(0)
                        pf = BoundedRoundPrefetcher(
                            src,
                            samp.iter_pending_indexed_batches(),
                            max_prefetch=4,
                            num_workers=2,
                            sampler=samp,
                        )
                        try:
                            self.assertTrue(task0_started.wait(timeout=10.0))
                            self.assertTrue(task1_future_done.wait(timeout=10.0))
                            self.assertTrue(submitted_futs[1].done())
                            self.assertIsInstance(submitted_futs[1].exception(), RuntimeError)
                            # Confirm _worker_error is STILL None right before close() (race window active!)
                            self.assertIsNone(pf._worker_error)

                            def _release_after_stop() -> None:
                                pf._stop.wait(timeout=10.0)
                                task0_release.set()

                            rel = threading.Thread(target=_release_after_stop, daemon=True)
                            rel.start()
                            with self.assertRaisesRegex(RuntimeError, "task1 deterministic boom"):
                                pf.close()
                            rel.join(timeout=5.0)
                            # Duplicate close() must NOT raise a second time
                            pf.close()
                        finally:
                            task0_release.set()
                            pf.close(raise_worker_error=False)

                    self.assertEqual(len(src._all_handles), 0)
                    self.assertEqual(len(samp._all_handles), 0)
                    self.assertFalse(
                        any(t.name.startswith("bc-v2") and t.is_alive() for t in threading.enumerate())
                    )

                    # 2. Single-worker failing while close() is stopping
                    single_entered = threading.Event()
                    pf1: BoundedRoundPrefetcher | None = None

                    def _single_fail_on_stop(idxs: Any) -> Any:
                        single_entered.set()
                        while pf1 is None or not pf1._stop.is_set():
                            time.sleep(0.01)
                        raise RuntimeError("single worker stop-race boom")

                    with mock.patch.object(src, "get_rounds", side_effect=_single_fail_on_stop):
                        samp.reset_epoch(0)
                        pf1 = BoundedRoundPrefetcher(
                            src, samp.iter_pending_indexed_batches(), max_prefetch=2, num_workers=1, sampler=samp
                        )
                        self.assertTrue(single_entered.wait(timeout=10.0))
                        with self.assertRaisesRegex(RuntimeError, "single worker stop-race boom"):
                            pf1.close()
                        pf1.close()
                    self.assertEqual(len(src._all_handles), 0)
                    self.assertEqual(len(samp._all_handles), 0)

                    # 3. True cancellation of unstarted queued tasks must NOT raise CancelledError
                    busy_lock = threading.Lock()
                    running_cnt = 0
                    two_running = threading.Event()
                    task0_rel_c = threading.Event()
                    workers_release = threading.Event()
                    cancel_futs: list[concurrent.futures.Future[Any]] = []
                    four_submitted = threading.Event()

                    class _TrackCancelPool(RealPool):
                        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                            fut = super().submit(fn, *args, **kwargs)
                            orig_cancel = fut.cancel

                            def _wrapped_cancel() -> bool:
                                res_c = orig_cancel()
                                if res_c:
                                    workers_release.set()
                                return res_c

                            fut.cancel = _wrapped_cancel  # type: ignore[method-assign]
                            cancel_futs.append(fut)
                            if len(cancel_futs) >= 4:
                                four_submitted.set()
                            return fut

                    def _block_two_workers(idxs: Any) -> Any:
                        nonlocal running_cnt
                        with busy_lock:
                            running_cnt += 1
                            my_id = running_cnt
                            if running_cnt >= 2:
                                two_running.set()
                        if my_id == 1:
                            task0_rel_c.wait(timeout=10.0)
                        else:
                            workers_release.wait(timeout=10.0)
                        return orig_get_rounds(idxs)

                    with (
                        mock.patch.object(concurrent.futures, "ThreadPoolExecutor", _TrackCancelPool),
                        mock.patch.object(src, "get_rounds", side_effect=_block_two_workers),
                    ):
                        samp.reset_epoch(0)
                        pf_c = BoundedRoundPrefetcher(
                            src, samp.iter_pending_indexed_batches(), max_prefetch=4, num_workers=2, sampler=samp
                        )
                        try:
                            self.assertTrue(two_running.wait(timeout=10.0))
                            self.assertTrue(four_submitted.wait(timeout=10.0))

                            def _rel_workers_after_stop() -> None:
                                pf_c._stop.wait(timeout=10.0)
                                task0_rel_c.set()

                            t_rel_c = threading.Thread(target=_rel_workers_after_stop, daemon=True)
                            t_rel_c.start()
                            pf_c.close()
                            t_rel_c.join(timeout=5.0)
                        finally:
                            task0_rel_c.set()
                            workers_release.set()
                    self.assertTrue(any(f.cancelled() for f in cancel_futs))
                    self.assertEqual(len(src._all_handles), 0)
                    self.assertEqual(len(samp._all_handles), 0)

                    # 4. Real CancelledError raised inside a running task propagates (unlike fut.cancel())
                    run_cancel_done = threading.Event()
                    task0_gate = threading.Event()
                    rc_futs: list[concurrent.futures.Future[Any]] = []

                    class _SpyPoolRC(RealPool):
                        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                            fut = super().submit(fn, *args, **kwargs)
                            idx = len(rc_futs)
                            rc_futs.append(fut)
                            if idx == 1:
                                fut.add_done_callback(lambda _f: run_cancel_done.set())
                            return fut

                    def _raise_explicit_cancelled(idxs: Any) -> Any:
                        if idxs == first_batch_idxs:
                            task0_gate.wait(timeout=10.0)
                            return orig_get_rounds(idxs)
                        if idxs == second_batch_idxs:
                            raise concurrent.futures.CancelledError("user CancelledError inside worker")
                        return orig_get_rounds(idxs)

                    with (
                        mock.patch.object(concurrent.futures, "ThreadPoolExecutor", _SpyPoolRC),
                        mock.patch.object(src, "get_rounds", side_effect=_raise_explicit_cancelled),
                    ):
                        samp.reset_epoch(0)
                        pf_rc = BoundedRoundPrefetcher(
                            src, samp.iter_pending_indexed_batches(), max_prefetch=4, num_workers=2, sampler=samp
                        )
                        try:
                            self.assertTrue(run_cancel_done.wait(timeout=10.0))
                            self.assertFalse(rc_futs[1].cancelled())

                            def _rel_rc() -> None:
                                pf_rc._stop.wait(timeout=10.0)
                                task0_gate.set()

                            t_rc = threading.Thread(target=_rel_rc, daemon=True)
                            t_rc.start()
                            with self.assertRaises(concurrent.futures.CancelledError):
                                pf_rc.close()
                            t_rc.join(timeout=5.0)
                        finally:
                            task0_gate.set()
                            pf_rc.close(raise_worker_error=False)

                    # 5. raise_worker_error=False and existing consumer exception preservation
                    def _always_err(_idxs: Any) -> Any:
                        raise RuntimeError("suppressed boom")

                    with mock.patch.object(src, "get_rounds", side_effect=_always_err):
                        samp.reset_epoch(0)
                        pf_sup = BoundedRoundPrefetcher(
                            src, samp.iter_pending_indexed_batches(), max_prefetch=2, num_workers=2, sampler=samp
                        )
                        time.sleep(0.05)
                        pf_sup.close(raise_worker_error=False)
                        self.assertEqual(len(src._all_handles), 0)

                        samp.reset_epoch(0)
                        with self.assertRaisesRegex(ValueError, "consumer exception wins"):
                            with BoundedRoundPrefetcher(
                                src, samp.iter_pending_indexed_batches(), max_prefetch=2, num_workers=2, sampler=samp
                            ):
                                time.sleep(0.05)
                                raise ValueError("consumer exception wins")
                        self.assertEqual(len(src._all_handles), 0)

    # ------------------------------------------------------------------
    # Fix #6: Strict BC capacity validation without float/string truncation
    # ------------------------------------------------------------------
    def test_06_strict_bc_round_capacity_validation(self):
        # Valid integers including NumPy integer scalars
        for val, exp in (
            (0, 0),
            (UINT32_MAX, UINT32_MAX),
            (np.int8(0), 0),
            (np.int32(42), 42),
            (np.int64(UINT32_MAX), UINT32_MAX),
            (np.uint32(UINT32_MAX), UINT32_MAX),
            (np.uint64(UINT32_MAX), UINT32_MAX),
        ):
            self.assertEqual(_validate_bc_round_capacity(val, context="cap_field"), exp)

        # Invalid non-integers & out-of-range values
        invalid_cases = [
            -1,
            UINT32_MAX + 1,
            np.int64(-1),
            np.uint64(UINT32_MAX + 1),
            True,
            False,
            np.bool_(True),
            np.bool_(False),
            0.0,
            1.0,
            1.5,
            float("nan"),
            float("inf"),
            float("-inf"),
            "0",
            "42",
            "3.14",
            None,
            np.array(5, dtype=np.int64),
        ]
        for bad in invalid_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}") as cm:
                _validate_bc_round_capacity(bad, context="test_cap")
            self.assertIn("test_cap", str(cm.exception))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bc_file = _make_bc_file(root / "cap.tsv.gz", num_games=1, steps_per_round=2)

            for bad_arg in (True, False, 1.0, 1.5, "4"):
                with self.assertRaisesRegex(ValueError, "max_rounds"):
                    SpoolingRoundBCDataSource(bc_file, cache_dir=root / "sp_bad", max_rounds=bad_arg)  # type: ignore[arg-type]

            idx_p = root / "idx.bin"
            idx_p.write_bytes(b"\x00" * 32)
            for bad_arg in (True, False, 1.0, 1.5, "1"):
                with self.assertRaisesRegex(ValueError, "num_items"):
                    DiskLengthBucketBatchSampler(
                        idx_p,
                        bad_arg,  # type: ignore[arg-type]
                        batch_size=1,
                        schedule_dir=root / "sched_bad",
                        index_sha256="dummy",
                    )

            # Cached meta.json must pass raw JSON field directly without int(...) coercion
            with SpoolingRoundBCDataSource(bc_file, cache_dir=root / "sp_meta") as ds:
                meta_p = Path(ds.cache_dir) / "meta.json"
                orig_meta = json.loads(meta_p.read_text(encoding="utf-8"))

            for bad_json_val in (8.0, 1.5, "8", True, False, None, -1, UINT32_MAX + 1):
                tampered = dict(orig_meta)
                tampered["num_rounds"] = bad_json_val
                meta_p.write_text(json.dumps(tampered), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "cached meta num_rounds") as cm:
                    SpoolingRoundBCDataSource(bc_file, cache_dir=root / "sp_meta", reuse_cache=True)
                self.assertIn(repr(bad_json_val), str(cm.exception))

            for bad_max_val in (True, 1.0, 1.5, "4", -1, UINT32_MAX + 1):
                tampered = dict(orig_meta)
                tampered["max_rounds"] = bad_max_val
                meta_p.write_text(json.dumps(tampered), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "cached meta max_rounds"):
                    SpoolingRoundBCDataSource(bc_file, cache_dir=root / "sp_meta", reuse_cache=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker-iql-ddp":
        _worker_iql_ddp_norm(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        unittest.main()
