"""Stage 1 supervision, validation and schedule regressions."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from kanachan.model_loader import load_model_state
from kanachan.structured_v2 import CHI_TABLE, DEFAULT_REWARD_WEIGHTS, OFFSETS_136, PON_TABLE
from kanachan.training.bc.evaluate import evaluate
from kanachan.training.bc.streaming_v2 import (
    DiskLengthBucketBatchSampler, SpoolingRoundBCDataSource, _INDEX_STRUCT,
)
from kanachan.training.bc.trajectory_v2 import (
    LengthBucketBatchSampler, RoundTrajectory, TrajectoryBCModel, _check_public_action,
    _bc_reference_denoms, _policy_reference, _validate_games_completeness,
    collate_round_batch, evaluate_9_action_families, parse_bc_rounds,
    train_trajectory_bc_steps,
)
from kanachan.training.core.config.optimizer import build_scheduler
from kanachan.training.core.public_actions import decode_public_action, override_limit
from kanachan.training.iql.joint_v2 import derive_next_structured_v2_batch
from test.training.test_structured_v2_readiness import (
    _make_complete_tonpuusen_bc_lines, _make_sparse_row,
)

CPU = torch.device("cpu")


def _round(n=1, ids=(0, 4), grade=0, limit=0):
    fields = derive_next_structured_v2_batch({}, torch.ones(n, dtype=torch.bool))
    fields["v2_global_feats"][:, 44:48] = torch.tensor(DEFAULT_REWARD_WEIGHTS)
    fields["v2_cand_ids"][:, :len(ids)] = torch.tensor(ids)
    fields["v2_cand_mask"][:, :len(ids)] = True
    return RoundTrajectory(
        round_events=fields.pop("v2_events")[0], round_event_len=1,
        decision_event_len=fields.pop("v2_event_len"),
        candidates=fields["v2_cand_ids"], action_idx=torch.zeros(n, dtype=torch.long),
        observer_grade=grade, override_limits=torch.full((n,), limit),
        **fields,
    )


def _model(**kwargs):
    options = {"use_next_event_head": False, "final_rank_weight": 0.0, **kwargs}
    model = TrajectoryBCModel(
        preset="v2_tiny", dimension=16, num_heads=2, dim_feedforward=32,
        n_d1_layers=1, n_d2_layers=1, head_type="factorized",
        device=CPU, dtype=torch.float32, **options,
    )
    with torch.no_grad():
        for p in model.policy_head.parameters():
            p.zero_()
    return model


class TestBCSignals(unittest.TestCase):
    def test_fixed_choice_reference_and_periodic_best(self):
        rounds = [_round(1), _round(4)]
        model = _model()
        self.assertEqual(_policy_reference(rounds, model, 1), 2.5)
        denoms = []

        def capture(module, args, kwargs):
            denoms.append(float(kwargs["denom_overrides"]["policy_den"]))

        model.register_forward_pre_hook(capture, with_kwargs=True)
        with tempfile.TemporaryDirectory() as tmp:
            result = train_trajectory_bc_steps(
                model, rounds, torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=1e-4),
                batch_size=1, device=CPU, validation_rounds=rounds, allow_overlapping_validation=True,
                validation_interval=1, ckpt_dir=Path(tmp), checkpoint_every=1,
            )
            self.assertEqual(denoms, [2.5, 2.5])
            self.assertAlmostEqual(result["best_validation_nll"], math.log(2), places=5)
            best = torch.load(Path(tmp) / "model.best.kanachan", map_location="cpu", weights_only=False)
            load_model_state(best, map_location=CPU)
            self.assertTrue(model.backbone.training)
            checkpoint = torch.load(Path(tmp) / "traj-bc-2.pt", weights_only=True)
            self.assertEqual(checkpoint["best_validation_nll"], result["best_validation_nll"])
            self.assertIn("validation_sha256", checkpoint["recipe"]["training_config"])

    def test_empty_supervision_rejected_and_empty_windows_do_not_update(self):
        with self.assertRaisesRegex(ValueError, "grade_weights"):
            _model(grade_weights=[0.0] * 16)
        model = _model(min_observer_grade=3)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
        epoch = scheduler.last_epoch
        empty = [_round(), _round(ids=(221, 222), grade=3, limit=312), _round(ids=(4,), grade=3)]
        self.assertEqual(_policy_reference(empty, model, 3), 0)
        self.assertEqual(model(collate_round_batch(empty))["policy_den"].item(), 0)
        with self.assertRaisesRegex(ValueError, "zero effective policy"):
            train_trajectory_bc_steps(model, empty, opt, batch_size=1, device=CPU)
        self.assertFalse(opt.state)

        rounds = [_round(grade=3), *empty]
        result = train_trajectory_bc_steps(
            model, rounds, opt, scheduler=scheduler, batch_size=1, grad_accum_steps=2, device=CPU,
        )
        self.assertEqual(result["step"], 2)
        self.assertEqual(result["empty_windows"], 1)
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertEqual(result["skipped_steps"], 0)
        self.assertEqual(scheduler.last_epoch, epoch + 1)
        self.assertEqual({int(state["step"]) for state in opt.state.values()}, {1})
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_fixed_aux_references_and_scaled_objective(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "game.bc.tsv"
            path.write_text("".join(_make_complete_tonpuusen_bc_lines("game")), encoding="utf-8")
            rounds = parse_bc_rounds(path, max_rounds=5)
            model = _model(use_next_event_head=True, next_event_weight=0.25,
                           use_final_rank_head=True, final_rank_weight=0.1)
            ref = _bc_reference_denoms(rounds, model, 2)
            self.assertEqual(ref, {"policy_den": 2, "ev_den": 0.8, "td_den": 0.8, "fr_den": 10})
            for _ in range(2):
                with SpoolingRoundBCDataSource(path, max_rounds=5, cache_dir=Path(tmp) / "cache") as ds:
                    self.assertEqual(_bc_reference_denoms(ds, model, 2), ref)
            seen = []
            model.register_forward_hook(
                lambda m, args, kwargs, out: seen.append((dict(kwargs["denom_overrides"]), out["loss"].item())),
                with_kwargs=True,
            )
            opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0)
            result = train_trajectory_bc_steps(model, rounds, opt, batch_size=1, grad_accum_steps=2, device=CPU)
            self.assertEqual([d for d, _ in seen], [ref] * 5)
            metrics = result["metrics"]
            self.assertAlmostEqual(metrics["loss_opt"], seen[-1][1])
            self.assertAlmostEqual(metrics["loss_policy_opt"], metrics["nll_policy"] / 2)
            self.assertEqual(metrics["policy_den"], 1)
            self.assertEqual(metrics["num_choice_steps"], 1)

    def test_aux_only_windows_and_unweighted_nll(self):
        for event, rank in ((True, False), (False, True)):
            model = _model(use_next_event_head=event, use_final_rank_head=rank,
                           final_rank_weight=float(rank), min_observer_grade=1)
            rounds = [_round(grade=1), _round(grade=0)]
            for r in rounds:
                r.final_rank = torch.zeros(1, dtype=torch.long)
            rounds[1].round_events = rounds[1].round_events.repeat(2, 1)
            rounds[1].round_events[1, 0] = 3
            rounds[1].round_event_len = 2
            opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0)
            result = train_trajectory_bc_steps(model, rounds, opt, batch_size=1, device=CPU)
            self.assertEqual(result["optimizer_steps"], 2)

        model = _model(grade_weights=[1.0, 3.0] + [1.0] * 14)
        rounds = [_round(), _round(grade=1, ids=(0, 4, 8, 12))]
        opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0)
        metrics = train_trajectory_bc_steps(model, rounds, opt, batch_size=2, device=CPU)["metrics"]
        self.assertAlmostEqual(metrics["loss_policy"], 1.5 * math.log(2), places=6)
        self.assertAlmostEqual(metrics["loss_policy_opt"], 1.75 * math.log(2), places=6)
        self.assertEqual(metrics["policy_den"], 4)
        self.assertEqual(metrics["num_choice_steps"], 2)

    def test_reject_validation_overlap(self):
        model = _model()
        opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0)

        def check(train, val, message):
            with self.assertRaisesRegex(ValueError, message):
                train_trajectory_bc_steps(model, train, opt, validation_rounds=val, device=CPU)

        train, val = _round(), _round()
        train.uuid = val.uuid = "shared"
        check([train], [val], "game UUID")
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.bc.tsv" for i in range(3)]
            for p, uid in zip(paths, ("a", "b", "a"), strict=True):
                p.write_text("".join(_make_complete_tonpuusen_bc_lines(uid)), encoding="utf-8")
            with SpoolingRoundBCDataSource(paths[:2]) as data:
                check(data, parse_bc_rounds(paths[1]), "shared source file")
                check(data, parse_bc_rounds(paths[2], max_rounds=2), "identical file contents")
            check(parse_bc_rounds(paths[0]), parse_bc_rounds(paths[2]), "source_data_sha256")

    def test_random_tail_and_ddp_resume_disk_and_memory(self):
        lengths = list(range(10, 21))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rounds.idx"
            path.write_bytes(b"".join(
                _INDEX_STRUCT.pack(i * 100, 100, n, 10, 2, 0, i % 4)
                for i, n in enumerate(lengths)
            ))
            for disk in (False, True):
                def sampler(rank):
                    opts = dict(batch_size=2, seed=17, drop_last=True, rank=rank, world_size=2)
                    if disk:
                        sampler = DiskLengthBucketBatchSampler(path, len(lengths), **opts)
                        self.addCleanup(sampler.close)
                        return sampler
                    return LengthBucketBatchSampler(lengths, **opts)

                a, b = sampler(0), sampler(1)
                tails = set()
                for epoch in range(6):
                    a.reset_epoch(epoch)
                    b.reset_epoch(epoch)
                    assigned = a.assigned_sample_indices() + b.assigned_sample_indices()
                    self.assertEqual(len(set(assigned)), 8)
                    tails.add(tuple(sorted(set(range(11)) - set(assigned))))
                self.assertGreater(len(tails), 1)
                self.assertTrue(any(10 not in tail for tail in tails))
                next(iter(a))
                restored = sampler(0)
                restored.reset_epoch(5)
                restored.load_state_dict(a.state_dict())
                self.assertEqual(list(restored), list(a))

    def test_calibration_and_legacy_actor(self):
        model = _model()
        decoder = model.backbone.decoder2
        self.assertEqual(len(decoder.cand_branch_norms), 8)
        gains = [*decoder.cand_branch_norms.parameters(), decoder.cand_dyn_router.norm.weight]
        self.assertEqual(len(gains), 8)
        self.assertTrue(all(p.requires_grad for p in gains))
        captured = []
        decoder.cand_proj.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach()))
        r = _round(ids=(5, 4))
        r.v2_cand_dyn.fill_(1.0)
        model(collate_round_batch([r]))
        branches = captured[0][0, 0].split([16, 16, 16, 16, 32, 64, 4, 4])
        for index in (0, 4, 5, 6, 7):
            self.assertAlmostEqual(float(branches[index].square().mean().sqrt()), 1.0, delta=0.03)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.kanachan"
            _model(normalize_cand_branches=False).dump_actor(path)
            state = torch.load(path, weights_only=False, map_location="cpu")
            kwargs = state["args"][0]["args"][0]["kwargs"]
            kwargs.pop("normalize_cand_branches")
            kwargs["schema"].pop("normalize_cand_branches")
            actor = load_model_state(state, map_location=CPU)
            self.assertFalse(actor[0].module.normalize_cand_branches)

    def test_priority_compatibility_and_grade_weights(self):
        trigger = 5 + 4 * 5
        dmk = 1437 + 2 * 111 + 37 + 5
        self.assertEqual(override_limit(1, trigger, dmk), 312)
        self.assertEqual(override_limit(2, trigger, dmk), 0)
        self.assertEqual(override_limit(1, trigger, None, [10]), 543)
        self.assertEqual(override_limit(1, trigger, 5, [10]), 0)
        self.assertEqual(override_limit(1, trigger, None, [11]), 0)
        r = _round(ids=(221, 222, 312, 543), grade=9, limit=312)
        batch = collate_round_batch([r])
        self.assertEqual(batch["compat_mask"][0, 0, :4].tolist(), [True, True, False, False])
        self.assertTrue(batch["overridden_skip"].item())
        self.assertAlmostEqual(_model()(batch)["loss_policy"].item(), math.log(2))
        self.assertEqual(_model(handle_overridden_skips="mask")(batch)["policy_den"].item(), 0)
        self.assertAlmostEqual(_model(handle_overridden_skips="none")(batch)["loss_policy"].item(), math.log(4))
        all_calls = _round(ids=(221, 222, 312, 432), limit=543)
        self.assertEqual(_model()(collate_round_batch([all_calls]))["loss_policy"].item(), 0)
        weights = [1.0] * 16
        weights[9] = 2.5
        model = _model(grade_weights=weights, min_observer_grade=5)
        rounds = [_round(4), r]
        self.assertEqual(_policy_reference(rounds, model, 2), 2.5)
        self.assertEqual(model(collate_round_batch(rounds))["policy_den"].item(), 2.5)
        del batch["compat_mask"], batch["overridden_skip"]
        self.assertAlmostEqual(model(batch)["loss_policy"].item(), math.log(4))

    def test_cross_seat_ron_spool_grade_and_exact_winning_source(self):
        lines = _make_complete_tonpuusen_bc_lines("game")
        row = lines[1].split("\t")
        # A second responder can pon the discarded 32, but seat 1 takes ron.
        sp = _make_sparse_row(seat=2, chang=0, ju=0, zimo=37)
        sp[4] += 8
        sp.remove(337 + OFFSETS_136[31] + 2)
        sp.append(337 + OFFSETS_136[32] + 1)
        row[1] = ",".join(map(str, sp))
        row[4] = f"221,{352 + PON_TABLE.index((32, 32, 32))}"
        row[5] = "0"
        lines.insert(2, "\t".join(row))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.bc.tsv"
            path.write_text("".join(lines), encoding="utf-8")
            rounds = parse_bc_rounds(path)
            self.assertEqual(rounds[2].observer_grade, 8)
            self.assertTrue(collate_round_batch([rounds[2]])["overridden_skip"].item())
            mask = _model(handle_overridden_skips="mask", min_observer_grade=8)
            for _ in range(2):
                with SpoolingRoundBCDataSource(path, cache_dir=Path(tmp) / "cache") as ds:
                    self.assertEqual(ds.choices_by_grade[8], 1)
                    self.assertEqual(ds.ambiguous_by_grade[8], 1)
                    self.assertEqual(ds.all_legal_by_grade[8], 1)
                    self.assertEqual(_policy_reference(ds, _model(min_observer_grade=8), 4), 0.0)
                    self.assertEqual(_policy_reference(ds, mask, 4), 0.0)
                    self.assertTrue(collate_round_batch(ds.get_rounds([2]))["overridden_skip"].item())
            for index, field, new in ((0, 5, "1"), (1, 4, "221,544")):
                corrupt = lines.copy()
                fields = corrupt[index].split("\t")
                fields[field] = new
                corrupt[index] = "\t".join(fields)
                path.write_text("".join(corrupt), encoding="utf-8")
                with self.assertRaises(ValueError):
                    parse_bc_rounds(path)

    def test_exact_actions_and_sources(self):
        def check(token, chosen, prev=0, opening=False):
            _check_public_action(token, prev, {chosen}, dealer=0, opening=opening, ctx="test")

        check(5 + 20, 22, opening=True)
        for wrong in (0, 21, 22, 23):
            with self.assertRaises(ValueError):
                check(5 + 20, wrong)
        for token, action, prev in (
            (597 + 90, 222, 5 + 4 * CHI_TABLE[0][2]),
            (957 + 2 * 120 + 40, 352, 5 + 4 * PON_TABLE[0][2]),
            (1437 + 2 * 111 + 37 + 5, 474, 25),
            (1881 + 34 + 5, 153, 0), (2017 + 37, 182, 0),
        ):
            self.assertEqual(decode_public_action(token)[2], action)
            check(token, action, prev)
            with self.assertRaises(ValueError):
                check(token, action + 1, prev)
            if prev:
                with self.assertRaises(ValueError):
                    check(token, action, prev + 148)

    def test_validation_ignores_ghosts_and_forced_decisions(self):
        model = _model()
        rounds = [_round(), _round(2, ids=(4,)), _round(4)]
        rounds[2].action_idx.fill_(1)
        batch = collate_round_batch(rounds)
        batch["batch_weight"] = torch.tensor([2.0, 1.0, 0.0])
        metrics = evaluate_9_action_families(
            model.backbone, model.policy_head, [batch], device=CPU,
        )["overall"]
        self.assertEqual(metrics["count"], 2)
        self.assertEqual(metrics["top1_acc"], 1.0)
        self.assertAlmostEqual(metrics["nll"], math.log(2))

        class Predictor(torch.nn.Module):
            def forward(self, data):
                data["log_probs"] = torch.tensor([[0.0, -torch.inf], [0.0, 1.0]]).log_softmax(-1)

        td = TensorDict({
            "candidates": torch.tensor([[0, 546], [0, 4]]), "action": torch.zeros(2, dtype=torch.long),
            **{name: torch.zeros(2) for name in ("sparse", "numeric", "progression")},
        }, batch_size=[2])
        scores = evaluate(Predictor(), [td], CPU)
        self.assertEqual(scores["action_accuracy"], 0.5)
        self.assertEqual(scores["choice_action_accuracy"], 0)
        self.assertEqual(scores["num_choice_steps"], 1)
        self.assertAlmostEqual(scores["choice_negative_log_likelihood"], math.log1p(math.e), places=6)

    def test_schedule_holds_floor_and_legacy_restarts(self):
        for mode in ("cosine", "warm_restarts"):
            cfg = SimpleNamespace(
                learning_rate=1.0, warmup_steps=2, warmup_start_lr=0.1,
                annealing_steps=3, annealing_steps_factor=1, annealing_schedule=mode,
                min_lr_ratio=0.05,
            )
            opt = torch.optim.SGD([
                {"params": [torch.nn.Parameter(torch.ones(()))], "lr": base}
                for base in (1.0, 0.25)
            ])
            sched = build_scheduler(opt, cfg)
            for step in range(1, 10):
                if step == 4:
                    saved_opt, saved_sched = opt.state_dict(), sched.state_dict()
                    sched = build_scheduler(opt, cfg)
                    opt.load_state_dict(saved_opt)
                    sched.load_state_dict(saved_sched)
                opt.step()
                sched.step()
                if step == 2 or (mode == "warm_restarts" and step == 5):
                    self.assertEqual(sched.get_last_lr(), [1.0, 0.25])
                if mode == "cosine" and step >= 5:
                    self.assertEqual(sched.get_last_lr(), [0.05, 0.0125])

    def test_post_riichi_recorded_discard_is_verified(self):
        # Dealer declares riichi on 5m, then automatically discards a drawn 5m.
        history = (0, 26, 27)
        scores = (-1000, 51000, 25000, 25000)
        actions = {(0, (0,)): {21}, (1, history): {219}}
        info = dict(all_prs=[history], seat_prs={0: {(0,)}, 1: {history}}, seat_pr_actions=actions,
                    rs_raw=(1,), results=(0, 0, 0, 0, 0, 0, *scores, *scores),
                    init_nu=(0, 0, 25000, 25000, 25000, 25000))

        def validate():
            _validate_games_completeness({"g": (2, 5)}, {("g", 0, 0, 0): info})

        validate()
        info["seat_prs"][0].add(history[:2])
        # Skipping an opponent discard (SKIP=221) before auto-tsumogiri is also valid.
        actions[0, history[:2]] = {221}
        validate()
        actions[0, history[:2]] = {22}
        validate()
        for wrong in (20, 148, 219):
            actions[0, history[:2]] = {wrong}
            with self.assertRaisesRegex(ValueError, "expected exact action"):
                validate()

    def test_legacy_abortive_draw_missing_riichi_stick_recovery(self):
        from kanachan.training.grp import _try_reconstruct_round_start_numeric_ints

        # Mirrors real Jade game 210206-70a28952-a066-4979-8eb1-c5d6766cdf95:
        # seat 2 declared riichi on abortive draw; old C++ annotator wrote next_liq=0.
        rec = _try_reconstruct_round_start_numeric_ints(
            0, [0, 0, -1000, 0, 1, 0, 19200, 42400, 21400, 16000, 19200, 42400, 21400, 16000]
        )
        self.assertEqual(rec, [0, 0, 19200, 42400, 22400, 16000])
        self.assertIsNone(_try_reconstruct_round_start_numeric_ints(
            0, [0, -1000, -1000, 0, 1, 0, 25000, 24000, 24000, 25000],
        ))
        final = (-1000, 51000, 25000, 25000)
        for missing in (1, 2):
            post = (25000, 24000, 26000 - 1000 * missing, 25000)
            base = dict(all_prs=[(0,)], seat_prs={0: {(0,)}}, seat_pr_actions={(0, (0,)): {219}})
            rounds = {
                ("g", 0, 0, 0): dict(base, rs_raw=(28,), init_nu=(0, 0, 25000, 25000, 25000, 25000),
                                     results=(0, -1000, post[2] - 25000, 0, 1, 0, *post, *final)),
                ("g", 0, 0, 1): dict(base, rs_raw=(0,), init_nu=(1, missing, *post),
                                     results=(0, 0, 0, 0, 0, 0, *final, *final)),
            }
            if missing == 1:
                _validate_games_completeness({"g": (2, 5)}, rounds)
            else:
                with self.assertRaisesRegex(ValueError, "carryover mismatch"):
                    _validate_games_completeness({"g": (2, 5)}, rounds)
        # Genuine non-riichi score corruption must still be rejected.
        self.assertIsNone(
            _try_reconstruct_round_start_numeric_ints(
                0, [1000, -2000, 0, 0, 1, 0, 19200, 42400, 21400, 16000, 19200, 42400, 21400, 16000]
            )
        )

    def test_max_rounds_zero_and_best_export_respects_progress_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            bc_p = Path(tmp) / "one.bc.tsv"
            bc_p.write_text("".join(_make_complete_tonpuusen_bc_lines("g0")), encoding="utf-8")
            self.assertEqual(len(parse_bc_rounds(bc_p, max_rounds=0)), 0)
            # An empty first window must not export an untrained model.best.kanachan.
            rounds = [_round(1, grade=0), _round(1, grade=1)]
            val_rounds = [_round(1, grade=1)]
            # Pick a seed whose first sampled round is deterministically index 0 (grade=0, empty).
            seed = next(
                s for s in range(50)
                if next(iter(LengthBucketBatchSampler([1, 1], batch_size=1, seed=s))) == [0]
            )
            out_dir = Path(tmp) / "ckpt"
            out_dir.mkdir()
            model = _model(min_observer_grade=1)
            opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=1e-4)
            with self.assertRaisesRegex(RuntimeError, "zero effective optimizer updates"):
                train_trajectory_bc_steps(
                    model, rounds, opt, batch_size=1, max_steps=1, sampler_seed=seed, device=CPU,
                    validation_rounds=val_rounds, validation_interval=1,
                    ckpt_dir=out_dir, checkpoint_every=0,
                    require_optimizer_progress=True, allow_overlapping_validation=True,
                )
            self.assertFalse((out_dir / "model.best.kanachan").exists())
            self.assertEqual(model.best_validation_nll, math.inf)
