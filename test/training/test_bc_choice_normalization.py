"""Single-step BC choice weighting and trajectory evaluation tie-breaks."""

from datetime import timedelta
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
from tensordict import TensorDict

from kanachan.constants import MAX_NUM_ACTION_CANDIDATES, NUM_TYPES_OF_ACTIONS
from kanachan.nn.decode_converter import DecodeConverter
from kanachan.training.bc.train import _training
from kanachan.training.bc.trajectory_v2 import evaluate_9_action_families
from kanachan.training.core.test_env import require_or_skip_distributed


class _Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.converter = DecodeConverter("log_probs")

    def forward(self, data):
        candidates = data["candidates"]
        logits = self.weight * data["x"][:, None] * (candidates == 1)
        data["log_probs"] = self.converter(candidates, logits)
        return data


def _batch(*values):
    # Positive x chooses action 1 among {0, 1}. Zero x forces action 0.
    x = torch.tensor(values, dtype=torch.float32)
    candidates = torch.full(
        (len(values), MAX_NUM_ACTION_CANDIDATES),
        NUM_TYPES_OF_ACTIONS, dtype=torch.int32,
    )
    candidates[:, 0] = 0
    candidates[x > 0, 1] = 1
    return TensorDict(
        {"x": x, "action": (x > 0).int(), "candidates": candidates},
        batch_size=[len(values)],
    )


def _train(model, batches, accumulation):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    writer, snapshot = Mock(), Mock()
    scaler = torch.amp.GradScaler("cpu", init_scale=128.0, growth_interval=1)
    with patch("kanachan.training.bc.train.GradScaler", return_value=scaler):
        _training(
            device=torch.device("cpu"), dtype=torch.float32,
            amp_dtype=torch.float32, training_data=Path("unused"),
            rewrite_rooms=None, rewrite_grades=None, num_workers=0,
            num_samples=0, network_tdm=model, batch_size=4,
            gradient_accumulation_steps=accumulation, max_gradient_norm=10.0,
            optimizer=optimizer, scheduler=scheduler, snapshot_interval=0,
            summary_writer=writer, snapshot_writer=snapshot,
            data_loader_factory=lambda **kwargs: batches,
        )
    # Each test has exactly one optimizer window with a real choice.
    assert scaler.get_scale() == 256.0
    assert scheduler.last_epoch == 1
    return writer, snapshot


def _ddp_worker(rank, store):
    os.environ["LOCAL_RANK"] = str(rank)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=store, world_size=2, rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        # Exact validation reduction with unequal choices and one zero-weight replica.
        from test.training.test_bc_v2_signals import _model, _round, collate_round_batch

        val = _model()
        row = _round(1 if rank == 0 else 3)
        row.action_idx.fill_(rank)
        scores = evaluate_9_action_families(
            val.backbone, val.policy_head,
            [collate_round_batch([row]), collate_round_batch([row], batch_weight=0.0)],
            device=torch.device("cpu"), distributed=True,
        )["overall"]
        assert scores["count"] == 4 and scores["top1_acc"] == 0.25
        model = torch.nn.parallel.DistributedDataParallel(_Policy())
        forced = _batch(0, 0, 0, 0)
        choices = (
            [_batch(2, 0, 0, 0), forced] if rank == 0
            else [_batch(3, 4, 5, 6), _batch(7, 0, 0, 0)]
        )
        _, snapshot = _train(model, [forced, forced, *choices], 2)
        # At weight=0, dNLL/dw = -x/2. The six choices average to x=4.5.
        torch.testing.assert_close(model.module.weight, torch.tensor(0.225))
        if rank == 0:
            assert snapshot.call_args.kwargs["optimizer_steps"] == 1
            assert snapshot.call_args.kwargs["resume_num_samples"] == 32
    finally:
        dist.destroy_process_group()


class TestBCChoiceNormalization(unittest.TestCase):
    def test_unequal_choices_and_partial_accumulation(self):
        model = _Policy()
        first = _batch(2, 0, 0, 0)
        first["candidates"][0, 2:4] = torch.tensor([2, 3])
        writer, snapshot = _train(
            model, [first, _batch(3, 4, 5)], 4
        )
        # dNLL/dw is -3x/4 for the K=4 choice and -x/2 for each K=2 choice.
        self.assertAlmostEqual(model.weight.item(), 0.1875)
        self.assertEqual(snapshot.call_args.kwargs["resume_num_samples"], 7)
        losses = [
            call.args[1] for call in writer.add_scalar.call_args_list
            if call.args[0] == "Loss"
        ]
        self.assertAlmostEqual(losses[-1], (math.log(4) + 3 * math.log(2)) / 4)

    def test_forced_window_skips_momentum_and_scheduler(self):
        model = _Policy()
        _, snapshot = _train(model, [_batch(2, 0, 0, 0), _batch(0, 0)], 1)
        self.assertAlmostEqual(model.weight.item(), 0.1)
        self.assertEqual(snapshot.call_args.kwargs["optimizer_steps"], 1)
        self.assertEqual(snapshot.call_args.kwargs["resume_num_samples"], 6)

    def test_unequal_choices_across_ranks(self):
        require_or_skip_distributed(self, context="single-step BC choice counts")
        with tempfile.TemporaryDirectory() as directory:
            store = (Path(directory) / "store").as_uri()
            torch.multiprocessing.spawn(_ddp_worker, (store,), nprocs=2)

    def test_eval_ties_use_smallest_legal_id_for_top1_and_top2(self):
        candidates = torch.full(
            (2, MAX_NUM_ACTION_CANDIDATES), NUM_TYPES_OF_ACTIONS,
            dtype=torch.int32,
        )
        candidates[:, :3] = torch.tensor([[4, 2, 1], [2, 4, 1]])
        logits = torch.zeros_like(candidates, dtype=torch.float32)
        batch = {
            name: torch.empty(0)
            for name in (
                "round_events", "round_event_len", "decision_event_len",
                "v2_tile_feats", "v2_global_feats", "v2_player_feats",
                "v2_cand_ids", "v2_cand_mask", "v2_cand_mode", "v2_cand_dyn",
            )
        }
        # Both rows rank global IDs 1 then 2. Labels are ID 1 and ID 2.
        batch["decision_mask"] = torch.ones((1, 2), dtype=torch.bool)
        batch["candidates"] = candidates.unsqueeze(0)
        batch["action"] = torch.tensor([[2, 0]])
        backbone = Mock()
        backbone.forward_round_trajectory.return_value = {"encode": logits}
        result = evaluate_9_action_families(
            backbone, Mock(return_value=logits), [batch], device=torch.device("cpu")
        )
        self.assertEqual(result["DISCARD_RIICHI"]["top1_acc"], 1.0)
        self.assertEqual(result["DISCARD_DAMA"]["top1_acc"], 0.0)
        self.assertEqual(result["overall"]["top2_acc"], 1.0)
