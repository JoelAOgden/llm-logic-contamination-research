"""Check eight-model independence against the ordinary single-model trainer."""
import unittest

import numpy as np
import torch

from benchmark_eight import COUNT
from .parallel import Group, Run, grouped_step
from .pilot import jobs
from .records import step

CPU = torch.device("cpu")


class EightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.queue = jobs()[:COUNT]
        # Distinct bits and operators in each stream, including shared initial prefixes.
        self.ids = np.arange(5)
        self.datasets = []
        for i in range(COUNT):
            rows = np.array([[i % 2, 2 + i % 3, (i // 2) % 2, 5, i // 4, 6]] * 5,
                            dtype=np.uint8)
            self.datasets.append(rows)

    def test_individual_updates_and_statistics(self):
        serial = [Run(job, CPU) for job in self.queue]
        packed = [Run(job, CPU) for job in self.queue]
        group = Group(packed)
        for ids in (self.ids, self.ids[:2]):
            visits, stats, keys = grouped_step(group, packed, self.datasets, ids, 5, CPU)
            for i, (a, b) in enumerate(zip(serial, packed)):
                info, rows, values, names = step(a.model, a.opt, a.scaler, self.datasets[i],
                                                ids, 5, a.state, CPU)
                self.assertEqual(list(keys), list(names))
                for field in rows.dtype.names:
                    np.testing.assert_allclose(visits[i][field], rows[field], atol=1e-5)
                np.testing.assert_allclose(stats[i], values, rtol=1e-4, atol=1e-5)
                self.assertEqual(a.state["updates"], b.state["updates"])
                for p, q in zip(a.model.parameters(), b.model.parameters()):
                    torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-6)
                    for key in a.opt.state[p]:
                        torch.testing.assert_close(a.opt.state[p][key], b.opt.state[q][key],
                                                   rtol=1e-4, atol=1e-6)
        self.assertFalse(torch.equal(packed[0].model.output.weight, packed[1].model.output.weight))

    def test_one_overflow_does_not_skip_other_models(self):
        packed = [Run(job, CPU) for job in self.queue]
        scales = [2.**(i+5) for i in range(COUNT)]
        for run, scale in zip(packed, scales):
            run.scaler = torch.amp.GradScaler("cpu", init_scale=scale)
        group = Group(packed)
        before = packed[0].model.output.weight.detach().clone()
        packed[0].model.output.weight.register_hook(lambda grad: torch.full_like(grad, torch.inf))
        grouped_step(group, packed, self.datasets, self.ids, 5, CPU)
        self.assertEqual([r.state["updates"] for r in packed], [0] + [1]*7)
        self.assertEqual([r.scaler.get_scale() for r in packed], [16] + scales[1:])
        self.assertTrue(torch.equal(before, packed[0].model.output.weight))
        for run in packed[1:]:
            self.assertFalse(torch.equal(before, run.model.output.weight))
            self.assertTrue(torch.isfinite(run.model.output.weight).all())
