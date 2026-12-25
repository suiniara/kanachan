"""Stage 2 signal, target, replay and startup regressions."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from kanachan.data.validation import validate_rl_terminals
from kanachan.training.iql.joint_v2 import (
    _compute_iql_microgroup_denoms, build_joint_iql_optimizer, train_joint_iql_batches,
)
from kanachan.training.iql.streaming_v2 import StreamingIQLDataset, _overridden_skips
from kanachan.training.iql.train import _validate_payoff_scale, _validate_stage2_start
from test.training.test_iql_v2_metrics import CPU, _batch, _model, _recipe
from test.training.test_structured_v2_readiness import _make_complete_rl_game_lines


class TestIQLSignals(unittest.TestCase):
    def test_ema_backbone_transfer_and_both_target_encodings(self):
        model = _model(use_cql_quantile_head=True, num_quantiles=16)
        self.assertEqual(model.qr_loss_weight, 1 / 16)
        self.assertTrue(_recipe(model)["iql"]["ema_backbone"])
        self.assertIsNone(_model(ema_backbone=False).backbone_target)
        model.train()
        target = model.backbone_target
        self.assertFalse(target.training)
        self.assertFalse(any(p.requires_grad for p in target.parameters()))
        live = model.backbone.decoder2.global_proj.bias
        lagged = target.decoder2.global_proj.bias
        before = lagged.detach().clone()
        with torch.no_grad():
            live.add_(2)
        model.update_targets(0.25, valid=torch.tensor(False))
        torch.testing.assert_close(lagged, before)
        model.update_targets(0.25)
        torch.testing.assert_close(lagged, before + 0.5)

        batch = _batch()
        batch["next", "discount"] = torch.ones(4)
        for key in batch.keys():
            if key.startswith("v2_"):
                batch["next", key] = batch[key].clone()
        calls = []
        target.decoder2.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled()))
        model(batch)
        self.assertEqual(calls, [False, False])  # current twin Q and next QR
        clone = _model(use_cql_quantile_head=True, num_quantiles=16)
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(clone.backbone_target.state_dict(), target.state_dict())

    def test_prebuilt_anchor_zero_kl_coefficient_and_stale_payoffs(self):
        bc = _model()
        payoffs = (1.0, 0.25, -0.25, -1.0)
        model = _model(keep_bc_anchor=True, kl_coef=0.0, reward_weights=payoffs)
        model.init_from_bc(bc.backbone, bc.policy_head)
        torch.testing.assert_close(bc.backbone.state_dict(), model.bc_anchor_backbone.state_dict())
        torch.testing.assert_close(bc.policy_head.state_dict(), model.bc_anchor_head.state_dict())
        torch.testing.assert_close(model.backbone.state_dict(), model.backbone_target.state_dict())
        batch = _batch()
        batch["next", "discount"] = torch.ones(4)
        for key in batch.keys():
            if key.startswith("v2_"):
                batch["next", key] = batch[key].clone()
        batch["v2_global_feats"][:, 44:48] = 100
        batch["next", "v2_global_feats"][:, 44:48] = -100
        seen = []
        model.backbone.decoder2.global_proj.register_forward_pre_hook(
            lambda m, args: seen.append(args[0][..., 44:48].clone())
        )
        metrics = model(batch)
        self.assertAlmostEqual(metrics["anchor_kl"].item(), 0, places=5)
        self.assertEqual(len(seen), 2)
        for values in seen:
            torch.testing.assert_close(values[0], torch.tensor(payoffs))
        self.assertTrue((batch["v2_global_feats"][:, 44:48] == 100).all())
        self.assertTrue((batch["next", "v2_global_feats"][:, 44:48] == -100).all())
        model.bc_anchor_head.register_forward_hook(
            lambda m, args, output: output + 4.0 * (args[0] == 4)
        )
        out = model(batch)
        self.assertGreater(out["anchor_kl"].item(), 0.1)
        torch.testing.assert_close(out["loss_pi"], out["loss_awr"])
        self.assertFalse(out["anchor_kl"].requires_grad)
        opt = build_joint_iql_optimizer(model, base_lr=1e-4, weight_decay=0.0)
        with self.assertRaisesRegex(ValueError, "initial anchor_kl"):
            train_joint_iql_batches(
                model, [batch], opt, recipe=_recipe(model), device=CPU, verify_initial_anchor=True,
            )
        self.assertFalse(opt.state)

    def test_auxiliary_mc_gradients_and_zero_lr(self):
        model = _model(mc_value_weight=1.0)
        self.assertIsNone(_model().mc_value_head)
        groups = model.parameter_groups(base_lr=0.01, weight_decay=0.1, decoder1_lr_scale=0)
        active = {id(p) for group in groups for p in group["params"]}
        for p in [*model.backbone.tile_emb.parameters(), *model.backbone.decoder1.parameters()]:
            self.assertFalse(p.requires_grad)
            self.assertNotIn(id(p), active)
        model(_batch())["loss"].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mc_value_head.parameters()))
        self.assertTrue(all(p.grad is None or not p.grad.any() for p in model.value_head.parameters()))
        other = _model()
        groups = other.parameter_groups(
            base_lr=1, weight_decay=0, decoder1_lr_scale=0.1, shared_tile_emb_lr_scale=0.5,
        )
        lr = {id(p): g["lr"] for g in groups for p in g["params"]}
        self.assertEqual({lr[id(p)] for p in other.backbone.tile_emb.parameters()}, {0.5})

    def test_override_mask_preserves_v_rank_and_kl_denominators(self):
        sp = torch.zeros(4, 10, dtype=torch.long)
        sp[:, 6] = 72
        pr = torch.tensor([[0, 25, 2165]] * 4)
        npr = torch.tensor([[0, 25, 1437 + 2 * 111 + 37 + 5]] * 4)
        mask = _overridden_skips(
            sp, pr, torch.tensor([[221, 222], [221, 312], [221, 432], [545, 222]]),
            torch.zeros(4, dtype=torch.long), npr, torch.tensor([0, 0, 1, 1]),
            torch.tensor([[10]] * 4),
        )
        self.assertEqual(mask.tolist(), [True, False, True, False])
        batch = _batch()
        batch["overridden_skip"] = mask
        den = _compute_iql_microgroup_denoms(
            [batch[:2], batch[2:]], is_dist=False, world_size=1, device=CPU,
        )
        self.assertEqual(den["trans_den"], 4.0)
        self.assertEqual(den["q_den"], 1.0)
        self.assertEqual(den["kl_den"], 3.0)
        self.assertEqual(den["choice_den"], 0.0)
        masked = _model()(batch)
        self.assertEqual(masked["loss_q"].item(), 2.25)
        self.assertEqual(masked["loss_awr"].item(), 0.0)
        ordinary = _model(mask_overridden_skips=False)(batch)
        self.assertEqual(ordinary["num_choice_steps"].item(), 3)
        self.assertEqual(ordinary["loss_q"].item(), 2.25 / 4)

    def test_logging_interval_resume_and_reset(self):
        batch = _batch()
        batches = [batch[:1], batch[1:], batch[:1]]

        def run(model, **kwargs):
            opt = build_joint_iql_optimizer(model, base_lr=1e-4, weight_decay=0.0)
            writer = Mock()
            train_joint_iql_batches(
                model, batches, opt, recipe=_recipe(model), device=CPU, summary_writer=writer,
                log_interval=2, check_finite_interval=1, **kwargs,
            )
            return {(c.args[2], c.args[0]): c.args[1] for c in writer.add_scalar.call_args_list}

        with tempfile.TemporaryDirectory() as tmp:
            model = _model()
            full = run(model, ckpt_dir=Path(tmp), checkpoint_every=1)
            restored = _model()
            resumed = run(restored, resume_from=Path(tmp) / "joint-iql-1.pt")
            self.assertEqual(full[2, "iql_v2/num_transitions"], 4)
            self.assertEqual(full[2, "iql_v2/terminal_count"], 1)
            self.assertEqual(full[3, "iql_v2/num_transitions"], 1)
            for key in ("loss_v", "loss_q", "loss_pi", "loss_awr", "loss_kl", "awr_ess_ratio",
                        "awr_adv_mean", "awr_adv_std", "awr_weight_mean", "awr_clip_frac", "td_abs_mean"):
                name = (2, "iql_v2/" + key)
                self.assertAlmostEqual(full[name], resumed[name])
            torch.testing.assert_close(model.state_dict(), restored.state_dict(), rtol=0, atol=0)

    def test_cli_guards(self):
        cfg = SimpleNamespace(
            bc_initial_model=None, resume_from=None, batch_size=8,
            warmup_transitions=1, replay_buffer_size=32,
        )
        with self.assertRaisesRegex(ValueError, "bc_initial_model"):
            _validate_stage2_start(cfg)
        cfg.allow_from_scratch = True
        with self.assertLogs(level="WARNING"):
            _validate_stage2_start(cfg)
        cfg.allow_from_scratch = False
        cfg.resume_from = Path("joint-iql-1.pt")
        cfg.warmup_transitions = 8
        _validate_stage2_start(cfg)
        with self.assertRaisesRegex(ValueError, "AWR"):
            _validate_payoff_scale((50, 10, -10, -50), allow_unscaled_payoffs=False)
        _validate_payoff_scale((50, 10, -10, -50), allow_unscaled_payoffs=True)

    def test_reward_validation_and_multifile_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.rl.tsv" for i in range(6)]
            for i, path in enumerate(paths):
                lines = _make_complete_rl_game_lines(seat=i % 4, uuid=f"game{i}")
                path.write_text("".join(lines), encoding="utf-8")
            opts = dict(seed=123, max_prefetch=0, batch_size=2, reservoir_size=3)
            with StreamingIQLDataset(paths, **opts) as ds, StreamingIQLDataset(paths, **opts) as other:
                first = ds.state_dict()["file_order"]
                self.assertEqual(first, other.state_dict()["file_order"])
                ds.reset_pass()
                next(iter(ds))
                state = ds.state_dict()
                self.assertNotEqual(first, state["file_order"])
                other.load_state_dict(state)
                for a, b in zip(ds, other, strict=True):
                    torch.testing.assert_close(a.to_dict(), b.to_dict(), rtol=0, atol=0)
                rows = [ds._parse_line(line.rstrip()) for line in lines]
                for key, value, message in (
                    ("done", torch.ones(3), "boolean"),
                    ("done", torch.zeros(3, dtype=torch.bool), "end_of_game"),
                    ("discount", torch.full((3,), -0.1), "discount"),
                    ("discount", torch.full((3,), 1.1), "discount"),
                    ("reward", torch.full((3,), 3.0e38), "mc_return"),
                ):
                    def invalid(episode, training):
                        episode["next", "reward"] = torch.ones(3)
                        episode["next", key] = value

                    ds.reward_fn = invalid
                    with self.assertRaisesRegex(RuntimeError, message):
                        ds._finalize_game(rows)

    def test_nonadjacent_terminal_audit(self):
        a = _make_complete_rl_game_lines(uuid="a")
        b = _make_complete_rl_game_lines(uuid="b")
        second = _make_complete_rl_game_lines(uuid="a", seat=1)
        self.assertEqual(validate_rl_terminals(a + b + second), 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_rl_terminals(a + b + a)
        fields = second[-1].split("\t")
        scores = fields[-1].strip().split(",")
        scores[10], scores[11] = scores[11], scores[10]
        fields[-1] = ",".join(scores)
        with self.assertRaisesRegex(ValueError, "cross-seat"):
            validate_rl_terminals(a + b + ["\t".join(fields)])
        second[-1] = "\t".join(fields) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.rl.tsv"
            path.write_text("".join(a + second), encoding="utf-8")
            with StreamingIQLDataset(path, max_prefetch=0) as ds:
                with self.assertRaisesRegex(RuntimeError, "cross-seat"):
                    list(ds)
