"""Regression checks spanning episode labelling, sampling and IQL gradients."""

from pathlib import Path
import tempfile
import unittest

import torch

from kanachan.nn.structured_iql import JointStructuredIQLModule
from kanachan.training.iql.config import JointV2Config
from kanachan.training.iql.joint_v2 import (
    build_joint_iql_optimizer,
    build_joint_iql_recipe,
    train_joint_iql_batches,
)
from kanachan.training.iql.streaming_v2 import StreamingIQLDataset, _episode_returns
from test.training.test_structured_v2_readiness import _make_complete_rl_game_lines


CPU = torch.device("cpu")


def _small_model(**kwargs):
    return JointStructuredIQLModule(
        preset="v2_tiny", dimension=32, dim_feedforward=64, num_heads=4,
        n_d1_layers=1, n_d2_layers=1, device=CPU, dtype=torch.float32, **kwargs,
    )


class TestIqlTrainingSignal(unittest.TestCase):
    def test_complete_pass_reaches_backward_exactly_once(self):
        # Four 3-row games. The buffer cannot hold a full game, the final
        # batch is partial and the second optimizer step has one microbatch.
        self.assertEqual(JointV2Config.sampling_mode, "shuffle")
        model = _small_model(final_rank=True, final_rank_weight=0.1, mc_value_weight=0.05)
        optimizer = build_joint_iql_optimizer(model, base_lr=1e-4, weight_decay=0.0)
        recipe = build_joint_iql_recipe(
            model, base_lr=1e-4, weight_decay=0.0, decoder1_lr_scale=0.25
        )
        gradient_rows = []
        batch_ids = []

        def check_labels(_model, args):
            batch = args[0]
            seats = batch["sparse"][:, 6].long() - 71
            actions = batch["action"].long()
            batch_ids[:] = list(zip(seats.tolist(), actions.tolist(), strict=True))
            torch.testing.assert_close(batch["next", "final_rank"], seats)
            torch.testing.assert_close(
                batch["next", "final_rank_weight"], torch.full((len(batch),), 1 / 3)
            )
            torch.testing.assert_close(batch["mc_return"], 1.5 - seats.float())

        def track_logits(_head, _args, logits):
            ids = batch_ids.copy()

            def track_gradient(grad):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertTrue((grad.abs().sum(-1) > 0).all())
                gradient_rows.extend(ids)

            logits.register_hook(track_gradient)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "train.rl.tsv"
            source.write_text("".join(
                line for s in range(4)
                for line in _make_complete_rl_game_lines(seat=s, uuid=f"g{s}")
            ), encoding="utf-8")
            with (
                StreamingIQLDataset(
                    source, batch_size=5, reservoir_size=2, max_prefetch=2,
                    sampling_mode=JointV2Config.sampling_mode,
                ) as stream,
                model.register_forward_pre_hook(check_labels),
                model.policy_head.register_forward_hook(track_logits),
            ):
                result = train_joint_iql_batches(
                    model, stream, optimizer, recipe=recipe, grad_accum_steps=2, device=CPU
                )
        self.assertEqual(result["optimizer_steps"], 2)
        self.assertEqual(result["metrics"]["num_transitions"], 12)
        self.assertEqual(result["metrics"]["num_choice_steps"], 12)
        self.assertCountEqual(gradient_rows, [(s, a) for s in range(4) for a in range(3)])

    def test_discounted_mc_returns_respect_plugin_boundaries(self):
        returns = _episode_returns(
            torch.tensor([2., 4., 1., 4., -2.]),
            torch.tensor([0.5, 0.7, 0., 0.25, 1.]),
            torch.tensor([False, True, False, False, True]),
        )
        torch.testing.assert_close(returns, torch.tensor([4., 4., 1., 3.5, -2.]))

    def test_zero_initial_advantage_and_independent_hidden_layers(self):
        for head_type in ("flat546", "factorized"):
            model = _small_model(head_type=head_type, use_cql_quantile_head=True)
            self.assertFalse(torch.equal(model.q1_head.a_fc1.weight, model.q2_head.a_fc1.weight))
            self.assertFalse(torch.equal(model.q1_head.v_fc1.weight, model.q2_head.v_fc1.weight))
            for head, target in model._target_pairs():
                for p, q in zip(head.parameters(), target.parameters(), strict=True):
                    self.assertTrue(torch.equal(p, q))
                if head is model.backbone:
                    continue
                for output in ([head.fc2] if head is model.quantile_q_head else [head.a_fc2, head.v_fc2]):
                    self.assertEqual(output.weight.count_nonzero(), 0)
                    self.assertEqual(output.bias.count_nonzero(), 0)

    def test_transfer_preserves_global_token_for_new_payoffs(self):
        bc = _small_model()
        iql = _small_model(reward_weights=(3.0, 1.0, -1.0, -3.0), kl_coef=0.05)
        iql.init_from_bc(bc.backbone, bc.policy_head)
        features = torch.randn(5, 48)
        features[:, 44:] = torch.tensor(bc.backbone.reward_weights)
        before = bc.backbone.decoder2.global_proj(features)
        torch.testing.assert_close(iql.bc_anchor_backbone.decoder2.global_proj(features), before)
        features[:, 44:] = torch.tensor(iql.backbone.reward_weights)
        torch.testing.assert_close(iql.backbone.decoder2.global_proj(features), before)
