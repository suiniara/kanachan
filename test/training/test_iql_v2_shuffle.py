"""Coverage, DDP ownership and exact resume of the streaming IQL shuffle."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from kanachan.training.iql.streaming_v2 import StreamingIQLDataset
from test.training.test_structured_v2_streaming_integrity import _make_rl_game_lines


class TestStreamingShuffle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "games.rl.tsv"
        # The fixture's (seat, round wind, hand number, tiles left) identifies
        # each individual row, including those inside a game larger than M.
        lines = [
            line
            for seat, length in enumerate((23, 1, 5, 12))
            for line in _make_rl_game_lines(seat=seat, n_transitions=length, uuid=f"g{seat}")
        ]
        self.source.write_text("".join(lines), encoding="utf-8")
        self.expected = [tuple(map(int, line.split("\t")[1].split(",")[6:10])) for line in lines]
        self.assertEqual(len(set(self.expected)), len(lines))

    def _dataset(self, **kwargs):
        params = dict(reservoir_size=7, batch_size=4, max_prefetch=0)
        return StreamingIQLDataset(self.source, **{**params, **kwargs})

    @staticmethod
    def _ids(batches):
        return [tuple(row) for b in batches for row in b["sparse"][:, 6:10].tolist()]

    def _assert_batches_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a.to_dict(), b.to_dict(), rtol=0, atol=0)

    def test_complete_pass_coverage_and_short_tail(self):
        for capacity, batch, warmup in ((1, 9, None), (3, 7, 0), (8, 4, None), (100, 6, 2), (70, 64, None)):
            for drop in (False, True):
                with self.subTest(capacity=capacity, batch=batch, drop_last=drop), self._dataset(
                    reservoir_size=capacity, batch_size=batch, warmup_transitions=warmup, drop_last=drop,
                ) as ds:
                    for p in range(2):
                        if p:
                            ds.reset_pass()
                        batches = list(ds)
                        ids = self._ids(batches)
                        full, extra = divmod(len(self.expected), batch)
                        sizes = [batch] * full + ([extra] if extra and not drop else [])
                        self.assertEqual([len(b) for b in batches], sizes)
                        self.assertEqual(len(set(ids)), len(ids))
                        if drop:
                            self.assertTrue(set(ids) <= set(self.expected))
                        else:
                            self.assertCountEqual(ids, self.expected)
                        self.assertLessEqual(ds._reservoir.cap, capacity)
                        self.assertEqual(ds._reservoir.length, 0)
                        self.assertEqual(ds.pass_target_batches, len(batches))
                        # A rank with no complete batch skips rescanning on subsequent passes.
                        rows = len(self.expected)
                        self.assertEqual(ds.pass_transitions_seen, rows if p == 0 or sizes else 0)
                        self.assertEqual(ds._reservoir.total_seen, (p + 1 if sizes else 1) * rows)

    def test_exact_pop_replace_order_and_new_pass_rng(self):
        rng = torch.Generator()
        with self._dataset() as ds:
            rng.set_state(ds._sample_rng.get_state())
            previous = None
            for _ in range(2):
                window = self.expected[:7]
                expected = []
                for row in self.expected[7:]:
                    i = int(torch.randint(len(window), (), generator=rng).item())
                    expected.append(window[i])
                    window[i] = row
                while window:
                    i = int(torch.randint(len(window), (), generator=rng).item())
                    expected.append(window[i])
                    window[i] = window[-1]
                    window.pop()
                actual = self._ids(ds)
                self.assertEqual(actual, expected)
                self.assertNotEqual(actual, previous)
                previous = actual
                ds.reset_pass()

    def test_rollback_prefetch_and_resume_mid_game_and_drain(self):
        opts = dict(suit_augmentation=True, warmup_transitions=2, reservoir_size=13)
        with self._dataset(**opts) as reference:
            baseline = list(reference)
        for steps in (1, 5, 8, 10, 11):
            with self.subTest(steps=steps), self._dataset(**opts, max_prefetch=3) as ds:
                self._assert_batches_equal([ds.next_batch() for _ in range(steps)], baseline[:steps])
                state = ds.state_dict()
                if steps == 1:
                    self.assertIsNotNone(state["pending_game"])
                if steps == 8:
                    self.assertTrue(state["eof"])
                self._assert_batches_equal(list(ds), baseline[steps:])
                with self._dataset(**opts, max_prefetch=1) as resumed:
                    resumed.load_state_dict(state)
                    self._assert_batches_equal(list(resumed), baseline[steps:])

    def test_build_failure_does_not_consume_a_transition(self):
        with self._dataset() as ds, self._dataset() as reference:
            baseline = list(reference)
            first = ds.next_batch()
            with patch.object(ds, "_build_tensordict_batch", side_effect=RuntimeError("failed batch")):
                with self.assertRaisesRegex(RuntimeError, "failed batch"):
                    ds.next_batch()
            self._assert_batches_equal([first, *ds], baseline)

    def test_rank_partition_including_empty_shard(self):
        all_ids = []
        empty = 0
        for rank in range(5):
            with self._dataset(rank=rank, world_size=5, max_prefetch=2) as ds:
                ids = self._ids(ds)
                all_ids.extend(ids)
                if not ids:
                    empty += 1
                    self.assertFalse(ds.ghost_batch()["batch_weight"].any())
                ds.reset_pass()
                self.assertCountEqual(self._ids(ds), ids)
        self.assertEqual(empty, 1)
        self.assertCountEqual(all_ids, self.expected)

    def test_max_batches_and_legacy_prefill(self):
        with self._dataset(max_batches=3) as ds:
            self.assertEqual(len(list(ds)), 3)
            ds.reset_pass()
            self.assertIsNone(ds.next_batch())
        with self._dataset() as shuffle, self._dataset(sampling_mode="reservoir") as replay:
            self.assertEqual(shuffle.sampling_mode, "shuffle")
            self.assertNotEqual(shuffle.preprocess_recipe_sha256, replay.preprocess_recipe_sha256)
            replay.next_batch()
            legacy = replay.state_dict()
            del legacy["sampling_mode"], legacy["pending_game"]
            with self.assertRaisesRegex(ValueError, "sampling_mode"):
                shuffle.load_state_dict(legacy)
            with self._dataset(sampling_mode="reservoir") as resumed:
                resumed.load_state_dict(legacy)
                self._assert_batches_equal(list(resumed), list(replay))
        with self._dataset(prefill_full_pass=True) as ds:
            self.assertEqual(ds.sampling_mode, "reservoir")
            self.assertEqual([len(b) for b in ds], [4, 3])

    def test_max_games_finishes_pending_suffix_before_eof(self):
        for drop in (True, False):
            with self.subTest(drop_last=drop), self._dataset(max_games=1, drop_last=drop) as ds:
                first = ds.next_batch()
                state = ds.state_dict()
                self.assertFalse(state["eof"])
                self.assertEqual(len(state["pending_game"]["act"]), 23 - 7 - 4)
                rest = list(ds)
                actual = self._ids([first, *rest])
                self.assertEqual(len(set(actual)), 20 if drop else 23)
                self.assertTrue(set(actual) <= set(self.expected[:23]))
                self.assertEqual(ds.pass_transitions_seen, 23)
                self.assertTrue(ds._eof)
                with self._dataset(max_games=1, drop_last=drop, max_prefetch=2) as resumed:
                    resumed.load_state_dict(state)
                    self._assert_batches_equal(list(resumed), rest)
