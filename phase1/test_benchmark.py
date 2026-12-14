"""CPU checks for the disposable batch comparison."""
import unittest

import numpy as np
import torch

from benchmark_batch import LENGTHS, SIZES, blocks, learning_plan, probes, validate
from .language import TOKENS, TOKEN_IDS, value
from .pilot import BATCH, batches


class BenchmarkTests(unittest.TestCase):
    def test_large_timing_rounds_reuse_only_after_exhaustion(self):
        lengths = np.repeat(LENGTHS, [20001, 26000, 34000, 140000, 29000])
        work = blocks(lengths, 10, max(SIZES))
        self.assertEqual(len(work), 10)
        for i, length in enumerate(LENGTHS):
            rows = np.concatenate([group[i][1] for group in work])
            self.assertEqual(len(rows), 10 * max(SIZES))
            self.assertTrue(np.all(lengths[rows] == length))
            bucket = np.flatnonzero(lengths == length)
            np.testing.assert_array_equal(np.sort(rows[:len(bucket)]), bucket)

    def test_epoch_matches_pilot_and_visits_every_row_once(self):
        lengths = np.repeat(LENGTHS, [1, 256, 131, BATCH, 2 * BATCH + 1])
        expected = batches(lengths, 3)
        for size in SIZES:
            plan = learning_plan(lengths, size, 3)
            ids = np.concatenate([rows for _, rows in plan])
            np.testing.assert_array_equal(np.sort(ids), np.arange(len(lengths)))
            for length, rows in plan:
                self.assertLessEqual(len(rows), size)
                self.assertTrue(np.all(lengths[rows] == length))
            if size == BATCH:
                self.assertEqual(len(expected), len(plan))
                for (n, a), (m, b) in zip(expected, plan):
                    self.assertEqual(n, m)
                    np.testing.assert_array_equal(a, b)

    def test_probe_groups_and_complete_answer_scoring(self):
        prompts = probes()
        self.assertEqual(prompts.shape, (2048, 16))
        self.assertTrue((prompts[:, -1] == TOKEN_IDS["="]).all())
        terms = [" ".join(TOKENS[i] for i in row[:-1]) for row in prompts.tolist()]
        self.assertEqual(len(set(terms)), 2048)
        for i, term in enumerate(terms):
            self.assertEqual(value(term), int(i >= 1024))
            self.assertEqual(term.endswith("&& 0"), i < 512)

        class AlwaysOne(torch.nn.Module):
            def forward(self, inputs):
                # First bit has tied logits. Only the EOS score favours a one.
                logits = torch.zeros(*inputs.shape, len(TOKENS))
                logits[:, -1, TOKEN_IDS["<EOS>"]] = inputs[:, -1]
                return logits

        scores = validate(AlwaysOne(), prompts, torch.device("cpu"))
        self.assertEqual(scores[1:], [0.5, 0., 0., 1.])
