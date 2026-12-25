"""Optimizer-step reductions for Joint IQL, using precomputed CPU features."""

import math
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.nn.parallel import DistributedDataParallel

from kanachan.nn.structured_iql import JointStructuredIQLModule
from kanachan.training.core.test_env import require_or_skip_distributed
from kanachan.training.iql.joint_v2 import (
    _compute_iql_microgroup_denoms,
    build_joint_iql_optimizer,
    build_joint_iql_recipe,
    derive_next_structured_v2_batch,
    train_joint_iql_batches,
)

CPU = torch.device("cpu")


def _batch() -> TensorDict:
    # Two games, one forced action, one ghost. The short batch carries
    # different fractions of the policy, value and final-rank denominators.
    features = derive_next_structured_v2_batch(
        {}, torch.ones(4, dtype=torch.bool)
    )
    features["v2_cand_ids"][[0, 2, 3], 1] = 4
    features["v2_cand_mask"][[0, 2, 3], 1] = True
    return TensorDict(
        {
            **features,
            "candidates": features["v2_cand_ids"],
            "action": torch.tensor([0, 0, 1, 0]),
            "batch_weight": torch.tensor([1.0, 1.0, 2.0, 0.0]),
            "mc_return": torch.tensor([1.5, 1.5, -0.5, -0.5]),
            "next": {
                "done": torch.tensor([False, True, False, True]),
                "reward": torch.tensor([0.0, 1.5, 0.0, -0.5]),
                "final_rank": torch.tensor([0, 0, 2, 2]),
                "final_rank_weight": torch.tensor([0.5, 0.5, 0.25, 0.25]),
            },
        },
        batch_size=[4],
    )


def _model(**options) -> JointStructuredIQLModule:
    return JointStructuredIQLModule(
        preset="v2_tiny",
        dimension=16,
        num_heads=2,
        dim_feedforward=32,
        n_d1_layers=1,
        n_d2_layers=1,
        discount_factor=0.0,
        device=CPU,
        dtype=torch.float32,
        **options,
    )


def _recipe(model):
    return build_joint_iql_recipe(
        model, base_lr=1e-4, weight_decay=0.0, decoder1_lr_scale=0.25
    )


def _train(model, batch, **options):
    optimizer = build_joint_iql_optimizer(
        model, base_lr=1e-4, weight_decay=0.0
    )
    return train_joint_iql_batches(
        model,
        [batch[:1], batch[1:]],
        optimizer,
        recipe=_recipe(model),
        grad_accum_steps=2,
        device=CPU,
        **options,
    )


def _check_quantile_metrics(rank=None):
    with torch.random.fork_rng(devices=[]):
        batch = _batch()
        reference = None
        for count in (16, 32):
            torch.manual_seed(901)
            model = _model(
                final_rank=True,
                final_rank_weight=0.2,
                mc_value_weight=0.4,
                use_cql_quantile_head=True,
                num_quantiles=count,
                qr_loss_weight=1 / count,
                quantile_cql_alpha=0.3,
            )
            model.quantile_q_head.zero_output()
            wrapped = (
                DistributedDataParallel(model) if rank is not None else None
            )
            with torch.no_grad():
                expected = {k: v.item() for k, v in model(batch).items()}
            # Rank 0 has a forced action. Rank 1 has a ghost row.
            local = batch if rank is None else batch[rank * 2 : rank * 2 + 2]
            metrics = _train(model, local, ddp_wrapped=wrapped)["metrics"]
            torch.testing.assert_close(metrics, expected, atol=1e-6, rtol=1e-6)
            # The only nonzero weighted TD error is 1.5 on one of four
            # transitions. The mean Huber quantile loss is 1 * 0.5 / 4.
            torch.testing.assert_close(metrics["qr_loss"], count / 8)
            torch.testing.assert_close(
                metrics["loss_qr_cql"],
                0.125 + 0.3 * math.log(2),
                atol=1e-6,
                rtol=1e-6,
            )
            del metrics["qr_loss"]
            if reference is not None:
                torch.testing.assert_close(
                    metrics, reference, atol=1e-6, rtol=1e-6
                )
            reference = metrics

        # Mask all of rank 0's choices, retaining its forced transition for Q and V.
        batch["overridden_skip"] = torch.tensor([True, False, False, False])
        model = _model(keep_bc_anchor=True, kl_coef=0.0)
        # Regression target 1 on the forced row, 2 on the two weighted
        # choices. Only the unmasked choice (weight 2) contributes to V.
        for head in (model.q1_target_head, model.q2_target_head):
            head.register_forward_hook(
                lambda m, args, out: torch.ones_like(out) + (args[0][:, 1:2] == 4).float()
            )
        wrapped = DistributedDataParallel(model) if rank is not None else None
        with torch.no_grad():
            expected = {k: v.item() for k, v in model(batch).items()}
        local = batch if rank is None else batch[rank * 2 : rank * 2 + 2]
        actual = _train(model, local, ddp_wrapped=wrapped)["metrics"]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(actual["loss_v"], model.expectile * (1 + 2 * 4) / 3, atol=1e-6, rtol=1e-6)


def _ddp_worker(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        _check_quantile_metrics(rank)
    finally:
        dist.destroy_process_group()


class TestJointIqlMetrics(unittest.TestCase):
    def test_full_step_metrics_across_quantile_counts(self):
        _check_quantile_metrics()

    def test_ddp_full_step_metrics_across_quantile_counts(self):
        require_or_skip_distributed(self, context="Joint IQL auxiliary losses")
        with tempfile.TemporaryDirectory() as tmp:
            store = (Path(tmp) / "store").as_uri()
            torch.multiprocessing.spawn(_ddp_worker, (store,), nprocs=2)

    def test_rank_den_dense_legacy_and_missing(self):
        batch = _batch()

        def denoms():
            return _compute_iql_microgroup_denoms(
                [batch[:1], batch[1:]], is_dist=False, world_size=1, device=CPU
            )

        self.assertEqual(
            denoms(), {"trans_den": 4, "choice_den": 3, "rank_den": 1.5, "q_den": 4, "v_den": 4, "kl_den": 3}
        )

        del batch["next", "final_rank_weight"]
        self.assertEqual(denoms()["rank_den"], 1)
        batch["next", "end_of_game"] = torch.tensor(
            [False, False, True, False]
        )
        self.assertEqual(denoms()["rank_den"], 2)
        del batch["next", "final_rank"]
        self.assertEqual(denoms()["rank_den"], 0)
        batch["sparse"] = torch.zeros((4, 10), dtype=torch.int32)
        batch["next", "results"] = torch.zeros((4, 14), dtype=torch.int32)
        self.assertEqual(denoms()["rank_den"], 2)

    def test_legacy_rank_loss_has_only_one_supervised_label_then_none(self):
        batch = _batch()
        del batch["next", "final_rank_weight"]
        model = _model(final_rank=True, final_rank_weight=0.2)
        with torch.no_grad():
            model.value_head.final_rank.weight.zero_()
            model.value_head.final_rank.bias.zero_()
        metrics = _train(model, batch)["metrics"]
        self.assertEqual(metrics["rank_den"], 1)
        self.assertAlmostEqual(metrics["loss_rank"], math.log(4), places=6)
        batch["next", "done"].zero_()
        batch["next", "final_rank"].fill_(-1)
        metrics = _train(model, batch)["metrics"]
        self.assertEqual(metrics["rank_den"], 0)
        self.assertEqual(metrics["loss_rank"], 0)
        self.assertTrue(math.isfinite(metrics["loss"]))

    def test_weighted_rank_gradient_and_decomposed_loss(self):
        batch = _batch()
        model = _model(
            final_rank=True,
            final_rank_weight=0.2,
            mc_value_weight=0.4,
            kl_coef=0.5,
            awr_warmup_steps=2,
            use_cql_quantile_head=True,
            num_quantiles=4,
            qr_loss_weight=0.25,
            quantile_cql_alpha=0.3,
        )
        cfg = _recipe(model)["iql"]
        self.assertEqual(cfg["final_rank_supervision"], "weighted_labels_v2")
        self.assertEqual(cfg["mc_value_weight"], 0.4)
        self.assertEqual(cfg["qr_loss_weight"], 0.25)
        self.assertEqual(cfg["awr_warmup_steps"], 2)
        rank = model.value_head.final_rank
        logits = torch.tensor([0.0, 0.5, 1.0, 1.5])
        with torch.no_grad():
            rank.weight.zero_()
            rank.bias.copy_(logits)
            full_loss = model(batch, awr_beta_scale=0.0)["loss"].item()
        gradients = []
        result = _train(
            model,
            batch,
            post_backward_hook=lambda *_: gradients.append(
                rank.bias.grad.clone()
            ),
        )
        metrics = result["metrics"]
        target = torch.tensor([2 / 3, 0.0, 1 / 3, 0.0])
        torch.testing.assert_close(
            gradients[0], 0.2 * (logits.softmax(0) - target)
        )
        self.assertEqual(metrics["rank_den"], 1.5)
        self.assertAlmostEqual(
            metrics["loss_rank"],
            -(logits.log_softmax(0) @ target).item(),
            places=6,
        )
        self.assertEqual(metrics["num_transitions"], 4)
        self.assertEqual(metrics["num_choice_steps"], 3)
        self.assertEqual(metrics["awr_weight_mean"], 1.0)
        self.assertAlmostEqual(
            metrics["loss_pi"],
            metrics["loss_awr"] + 0.5 * metrics["loss_kl"],
            places=6,
        )
        self.assertAlmostEqual(
            metrics["loss_qr_cql"],
            0.25 * metrics["qr_loss"] + 0.3 * metrics["cql_loss"],
            places=6,
        )
        self.assertAlmostEqual(metrics["loss"], full_loss, places=5)
        self.assertAlmostEqual(
            metrics["loss"],
            metrics["loss_v"]
            + metrics["loss_q"]
            + metrics["loss_pi"]
            + 0.2 * metrics["loss_rank"]
            + 0.4 * metrics["loss_mc"]
            + metrics["loss_qr_cql"],
            places=6,
        )

    def test_beta_warmup_skips_and_resume_count_optimizer_updates(self):
        model, batch = _model(awr_warmup_steps=2), _batch()
        scales = []

        def capture(module, args, kwargs):
            scales.append(float(kwargs["awr_beta_scale"]))

        with (
            tempfile.TemporaryDirectory() as tmp,
            model.register_forward_pre_hook(capture, with_kwargs=True),
        ):
            # One skipped update and one real update before the checkpoint.
            path = Path(tmp)
            result = _train(
                model,
                batch,
                ckpt_dir=path,
                checkpoint_every=2,
                max_steps=2,
                loss_transform=lambda loss, step: (
                    loss * float("nan") if step == 0 else loss
                ),
            )
            self.assertEqual(result["optimizer_steps"], 1)
            _train(
                model, batch, resume_from=path / "joint-iql-2.pt", max_steps=4
            )
        self.assertEqual(scales, [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
