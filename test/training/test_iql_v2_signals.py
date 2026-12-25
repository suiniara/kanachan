"""Stage 2 signal, target, replay and startup regressions."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from kanachan.data.validation import validate_rl_terminals
from kanachan.structured_v2 import CHI_ENCODE_MAP
from kanachan.training.iql.joint_v2 import (
    _compute_iql_microgroup_denoms, build_joint_iql_optimizer, train_joint_iql_batches,
)
from kanachan.training.iql.streaming_v2 import StreamingIQLDataset, _overridden_skips
from kanachan.training.iql.train import _validate_payoff_scale, _validate_stage2_start
from test.training.test_iql_v2_metrics import CPU, _batch, _model, _recipe
from test.training.test_structured_v2_readiness import _make_complete_rl_game_lines


def _observer_rows(uuid, seat, *, following=(), summary=10, terminal_skip=False):
    """Seat 1 can chi the 3m discarded by seat 0. Seat 2 can see later play."""
    rows = [line.rstrip().split("\t") for line in _make_complete_rl_game_lines(seat=seat, uuid=uuid)]
    first, second, last = rows
    trigger = 5 + 4 * 3
    second[3] = ",".join(map(str, (0, trigger, *(following if seat == 2 else ()))))
    second[-2] = str(summary)
    if seat == 1:
        second[4:6] = [f"221,{222 + CHI_ENCODE_MAP[1, 2, 3]}", "0"]
        if terminal_skip:
            last[3:6] = second[3:6]
            last[-2] = "10"
    first[6:10] = second[1:5]
    second[6:10] = last[1:5]
    return ["\t".join(row) + "\n" for row in rows]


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

    def test_transfer_check_defers_until_informative_window(self):
        batch = _batch()
        for accum in (1, 2):
            model = _model(keep_bc_anchor=True, kl_coef=0.0)
            bc = _model()
            model.init_from_bc(bc.backbone, bc.policy_head)
            model.bc_anchor_head.register_forward_hook(
                lambda m, args, output: output + 8.0 * (args[0] == 4)
            )
            opt = build_joint_iql_optimizer(model, base_lr=1e-4, weight_decay=0.0)
            with self.assertRaisesRegex(ValueError, "initial anchor_kl"):
                train_joint_iql_batches(
                    model, [batch[1:2], batch[:1]], opt, recipe=_recipe(model), device=CPU,
                    verify_initial_anchor=True, grad_accum_steps=accum,
                )
            self.assertEqual(bool(opt.state), accum == 1)

    def test_pending_transfer_check_survives_checkpoint(self):
        batch = _batch()
        batches = [batch[1:2], batch[:1]]
        with tempfile.TemporaryDirectory() as tmp:
            model = _model(keep_bc_anchor=True)
            opt = build_joint_iql_optimizer(model, base_lr=1e-4, weight_decay=0.0)
            result = train_joint_iql_batches(
                model, batches, opt, recipe=_recipe(model), device=CPU, verify_initial_anchor=True,
                max_steps=1, ckpt_dir=Path(tmp), checkpoint_every=1,
            )
            self.assertTrue(result["anchor_pending"])
            model.bc_anchor_head.register_forward_hook(
                lambda m, args, output: output + 8.0 * (args[0] == 4)
            )
            with self.assertRaisesRegex(ValueError, "initial anchor_kl"):
                train_joint_iql_batches(
                    model, batches, opt, recipe=_recipe(model), device=CPU,
                    resume_from=Path(tmp) / "joint-iql-1.pt",
                )

    def test_override_mask_shares_trusted_v_q_denominator_and_preserves_rank_kl(self):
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
        self.assertEqual(den["v_den"], 1.0)
        self.assertEqual(den["kl_den"], 3.0)
        self.assertEqual(den["choice_den"], 0.0)
        masked = _model()(batch)
        self.assertEqual(masked["loss_q"].item(), 2.25)
        self.assertEqual(masked["loss_awr"].item(), 0.0)
        ordinary = _model(mask_overridden_skips=False)(batch)
        self.assertEqual(ordinary["num_choice_steps"].item(), 3)
        self.assertEqual(ordinary["loss_q"].item(), 2.25 / 4)
        model = _model(final_rank=True, final_rank_weight=0.2, mc_value_weight=0.1)
        # Large fake q_hat on ambiguous choices, unit q_hat on the trusted forced action.
        for head in (model.q1_target_head, model.q2_target_head):
            head.register_forward_hook(
                lambda m, args, output: torch.ones_like(output) + 9 * (args[0][:, 1:2] == 4)
            )
        expected = model(batch)
        self.assertAlmostEqual(expected["loss_v"].item(), model.expectile, places=6)
        self.assertEqual(expected["rank_den"].item(), 1.5)
        self.assertGreater(expected["loss_mc"].item(), 0)
        opt = build_joint_iql_optimizer(model, base_lr=1e-4, weight_decay=0.0)
        metrics = train_joint_iql_batches(
            model, [batch[:2], batch[2:]], opt, recipe=_recipe(model), device=CPU, grad_accum_steps=2,
        )["metrics"]
        self.assertAlmostEqual(metrics["loss_v"], model.expectile, places=6)
        self.assertEqual(metrics["rank_den"], 1.5)
        self.assertAlmostEqual(metrics["loss_mc"], expected["loss_mc"].item())

    def test_terminal_run_bridges_td_after_computing_original_mc_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bridge.rl.tsv"
            path.write_text("".join(_observer_rows("a", 1, terminal_skip=True)), encoding="utf-8")
            with StreamingIQLDataset(path, max_prefetch=0) as ds:
                game = ds._read_next_owned_game()
                self.assertEqual(game["overridden_skip"].tolist(), [False, True, True])
                self.assertEqual(game["reward"][0], 0.5)
                self.assertEqual(game["mc_return"].tolist(), [0.5] * 3)
                self.assertTrue(game["done"][0] and game["eog"][0])
                for key in ("nsp", "nnu", "npr", "nca"):
                    torch.testing.assert_close(game[key][0], game[key][-1])

                def plugin(episode, training):
                    episode["next", "reward"] = torch.tensor([1.0, 2.0, 8.0])
                    episode["next", "discount"] = torch.tensor([0.5, 0.25, 0.5])

                ds.reset_pass()
                ds.reward_fn = plugin
                folded = ds._read_next_owned_game()
                self.assertEqual(folded["mc_return"].tolist(), [3.0, 4.0, 8.0])
                self.assertEqual(folded["reward"].tolist(), [3.0, 2.0, 8.0])
                self.assertEqual(float(folded["discount"][0]), 0.0625)
                state = ds.state_dict()
            with StreamingIQLDataset(path, max_prefetch=0, mask_overridden_skips=False) as ds:
                with self.assertRaisesRegex(ValueError, "preprocess_recipe"):
                    ds.load_state_dict(state)
                original = ds._read_next_owned_game()
                self.assertEqual(original["reward"].tolist(), [0, 0, 0.5])
                self.assertEqual(original["done"].tolist(), [False, False, True])

    def test_cross_seat_public_response_and_cursor_rollback(self):
        # The same observer EOR skip can be followed by a higher-priority open
        # kan, or by a normal discard and a much later ron off the same seat.
        dmk = 1437 + 2 * 111 + 37 + 3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "four.rl.tsv"
            lines = [
                line for uuid, following, summary in (
                    ("kan", (dmk,), 2), ("later", (5 + 148 + 4 * 9, 5 + 4 * 8), 10),
                )
                for seat in range(4)
                for line in _observer_rows(uuid, seat, following=following, summary=summary)
            ]
            path.write_text("".join(lines), encoding="utf-8")
            opts = dict(batch_size=2, reservoir_size=3, max_prefetch=0)
            with StreamingIQLDataset(path, **opts) as ds:
                for expected in (True, False):
                    game = ds._read_next_owned_game()
                    self.assertEqual(len(game["act"]), 12)
                    self.assertEqual(bool(game["overridden_skip"][4]), expected)
                    self.assertEqual(int(game["overridden_skip"].sum()), int(expected))
                    if expected:
                        self.assertFalse(game["done"][3])
                        for key in ("sp", "nu", "pr", "ca"):
                            torch.testing.assert_close(game["n" + key][3], game[key][5])
                        self.assertEqual(ds.state_dict()["line_in_file"], 12)
                self.assertIsNone(ds._read_next_owned_game())
                ds.reset_pass()
                first, snap = ds._produce_next_raw_with_rollback()
                ds._rollback_snapshot(snap)
                retry, _ = ds._produce_next_raw_with_rollback()
                torch.testing.assert_close(first, retry, rtol=0, atol=0)
                state = ds.state_dict()
                self.assertIsNotNone(state["pending_game"])
                with StreamingIQLDataset(path, **opts) as resumed:
                    resumed.load_state_dict(state)
                    while True:
                        a, _ = ds._produce_next_raw_with_rollback()
                        b, _ = resumed._produce_next_raw_with_rollback()
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                        if a is None:
                            break
            for rank in (0, 1):
                with StreamingIQLDataset(path, rank=rank, world_size=2, **opts) as ds:
                    game = ds._read_next_owned_game()
                    self.assertEqual(game["sp"][:, 6].tolist(), [71] * 3 + [72] * 3 + [73] * 3 + [74] * 3)
                    self.assertIsNone(ds._read_next_owned_game())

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

    def test_empty_supervision_window_skips_update_and_multifile_rank_not_starved(self):
        # P1-1: An all-overridden-SKIP IQL window must skip optimizer, scheduler, and EMA.
        torch.manual_seed(91)
        model = _model(final_rank_weight=0.0, mc_value_weight=0.0, kl_coef=0.0)
        opt = build_joint_iql_optimizer(model, base_lr=1e-4, weight_decay=0.0, device=CPU)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        rec = _recipe(model)
        b_ambig = _batch().clone()
        b_ambig["overridden_skip"] = torch.ones(4, dtype=torch.bool)
        b_real = _batch().clone()
        b_real["overridden_skip"] = torch.zeros(4, dtype=torch.bool)
        pre_sd = {k: v.clone() for k, v in model.state_dict().items()}

        res_empty = train_joint_iql_batches(
            model, [b_ambig], opt, recipe=rec, device=CPU, scheduler=sched,
            require_optimizer_progress=False,
        )
        self.assertEqual(res_empty["empty_windows"], 1)
        self.assertEqual(res_empty["optimizer_steps"], 0)
        self.assertEqual(sched.last_epoch, 0)
        for k, v in pre_sd.items():
            torch.testing.assert_close(model.state_dict()[k], v, rtol=0, atol=0)

        # Followed by a real window: updates cleanly once.
        res_mix = train_joint_iql_batches(
            model, [b_ambig, b_real], opt, recipe=rec, device=CPU, scheduler=sched,
            require_optimizer_progress=True,
        )
        self.assertEqual(res_mix["empty_windows"], 1)
        self.assertEqual(res_mix["optimizer_steps"], 1)
        self.assertEqual(sched.last_epoch, 1)

        # P1-2: Multi-file reshuffling must NOT permanently starve a rank whose first pass had 0 groups.
        with tempfile.TemporaryDirectory() as tmp:
            p0 = Path(tmp) / "f0.rl.tsv"
            p1 = Path(tmp) / "f1.rl.tsv"
            p2 = Path(tmp) / "f2.rl.tsv"
            p0.write_text("".join(_make_complete_rl_game_lines(seat=0, uuid="A")), encoding="utf-8")
            p1.write_text("".join(_make_complete_rl_game_lines(seat=1, uuid="A")), encoding="utf-8")
            p2.write_text("".join(_make_complete_rl_game_lines(seat=0, uuid="B")), encoding="utf-8")
            with StreamingIQLDataset(
                [p0, p1, p2], batch_size=1, reservoir_size=4, seed=1,
                rank=0, world_size=3, max_prefetch=0,
            ) as ds:
                seen_per_pass = []
                for _ in range(3):
                    batches = list(ds)
                    seen_per_pass.append(len(batches))
                    ds.reset_pass()
                # Pass 2 reshuffles into [0, 2, 1] -> 3 groups -> rank 0 gets group 2!
                self.assertGreater(max(seen_per_pass), 0)

    def test_critic_lr_scale_grouping_recipe_scheduler_resume_and_telemetry(self):
        from kanachan.training.core.config.optimizer import AdamWOptimizerConfig, build_scheduler
        from kanachan.training.iql.joint_v2 import build_joint_iql_recipe

        model = _model(
            final_rank=True,
            final_rank_weight=0.1,
            mc_value_weight=0.2,
            use_cql_quantile_head=True,
            num_quantiles=8,
        )
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "critic_lr_scale"):
                model.parameter_groups(base_lr=1e-4, weight_decay=0.01, critic_lr_scale=bad)
            with self.assertRaisesRegex(ValueError, "critic_lr_scale"):
                build_joint_iql_recipe(
                    model, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=bad
                )

        groups = model.parameter_groups(
            base_lr=1e-4,
            weight_decay=0.01,
            decoder1_lr_scale=0.25,
            shared_tile_emb_lr_scale=0.5,
            critic_lr_scale=5.0,
        )
        lr_by_id = {id(p): g["lr"] for g in groups for p in g["params"]}
        wd_by_id = {id(p): g["weight_decay"] for g in groups for p in g["params"]}

        critic_mods = (
            model.value_head,
            model.q1_head,
            model.q2_head,
            model.mc_value_head,
            model.quantile_q_head,
        )
        for mod in critic_mods:
            for p in mod.parameters():
                self.assertAlmostEqual(lr_by_id[id(p)], 5e-4, places=12)
                if p.ndim < 2:
                    self.assertEqual(wd_by_id[id(p)], 0.0)
        self.assertEqual(wd_by_id[id(model.q1_head.v_norm.weight)], 0.0)
        self.assertEqual(wd_by_id[id(model.q1_head.v_fc1.weight)], 0.01)
        for p in model.policy_head.parameters():
            self.assertAlmostEqual(lr_by_id[id(p)], 1e-4, places=12)
        for p in model.backbone.tile_emb.parameters():
            self.assertAlmostEqual(lr_by_id[id(p)], 5e-5, places=12)

        rec_default = build_joint_iql_recipe(
            model, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=1.0
        )
        self.assertNotIn("critic_lr_scale", rec_default["iql"])
        rec_scaled = build_joint_iql_recipe(
            model, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=5.0
        )
        self.assertEqual(rec_scaled["iql"]["critic_lr_scale"], 5.0)

        # Scheduler ratio preservation, telemetry logging, and fail-closed resume.
        batch = _batch()
        opt_cfg = AdamWOptimizerConfig(
            learning_rate=1e-4,
            warmup_start_lr=2e-5,
            warmup_steps=2,
            annealing_steps=4,
            annealing_schedule="cosine",
            min_lr_ratio=0.1,
            weight_decay=0.01,
        )
        with tempfile.TemporaryDirectory() as tmp:
            m1 = _model()
            opt1 = build_joint_iql_optimizer(
                m1, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=5.0
            )
            sched1 = build_scheduler(opt1, opt_cfg)
            rec1 = build_joint_iql_recipe(
                m1, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=5.0
            )
            writer = Mock()
            train_joint_iql_batches(
                m1,
                [batch, batch, batch],
                opt1,
                recipe=rec1,
                scheduler=sched1,
                device=CPU,
                log_interval=1,
                ckpt_dir=Path(tmp),
                checkpoint_every=1,
                summary_writer=writer,
            )
            scalars = {(c.args[2], c.args[0]): c.args[1] for c in writer.add_scalar.call_args_list}
            for step in (1, 2, 3):
                self.assertAlmostEqual(
                    scalars[step, "iql_v2/critic_lr"],
                    5.0 * scalars[step, "iql_v2/lr"],
                    places=12,
                )
            # Step 1 was logged after 1 warmup step: 2e-5 -> 6e-5.
            self.assertAlmostEqual(scalars[1, "iql_v2/lr"], 6e-5, places=10)
            self.assertAlmostEqual(scalars[2, "iql_v2/lr"], 1e-4, places=10)

            # Fail-closed resume rejects mismatched critic_lr_scale.
            m_bad = _model()
            opt_bad = build_joint_iql_optimizer(
                m_bad, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=1.0
            )
            sched_bad = build_scheduler(opt_bad, opt_cfg)
            rec_bad = build_joint_iql_recipe(
                m_bad, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=1.0
            )
            with self.assertRaisesRegex(ValueError, "recipe"):
                train_joint_iql_batches(
                    m_bad,
                    [batch, batch, batch],
                    opt_bad,
                    recipe=rec_bad,
                    scheduler=sched_bad,
                    device=CPU,
                    resume_from=Path(tmp) / "joint-iql-1.pt",
                )

            # Matching resume reproduces step-3 weights bit-for-bit.
            m2 = _model()
            opt2 = build_joint_iql_optimizer(
                m2, base_lr=1e-4, weight_decay=0.01, decoder1_lr_scale=0.25, critic_lr_scale=5.0
            )
            sched2 = build_scheduler(opt2, opt_cfg)
            train_joint_iql_batches(
                m2,
                [batch, batch, batch],
                opt2,
                recipe=rec1,
                scheduler=sched2,
                device=CPU,
                resume_from=Path(tmp) / "joint-iql-1.pt",
            )
            torch.testing.assert_close(m1.state_dict(), m2.state_dict(), rtol=0, atol=0)

    def test_simulation_run_rejects_low_concurrency_before_loading_models(self):
        from unittest.mock import patch
        from kanachan.simulation import run as sim_run

        argv = [
            "run.py",
            "--baseline-model", "nonexistent_a.kanachan",
            "--baseline-grade", "12",
            "--proposed-model", "nonexistent_b.kanachan",
            "--proposed-grade", "12",
            "--room", "jade",
            "--batch-size", "4",
            "--concurrency", "4",
        ]
        with patch("sys.argv", argv):
            with self.assertRaisesRegex(ValueError, "concurrency"):
                sim_run._main()
