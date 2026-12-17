"""Mixed attention windows, interrupted grouped saves and automatic fallback."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import checkpoints as cp
from .parallel import Group, Run, grouped_step
from .pilot import BATCH, jobs
from .records import Records, step
from .test_pilot import sample
from .trainer import audit, train, train_group

CPU = torch.device("cpu")


class ParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.queue = jobs()[::13]
        self.data, self.lengths, _ = sample()
        self.items = [(j, self.root / j.name, self.data) for j in self.queue]
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_mixed_windows_and_cache_gradients(self):
        # Cross all three window boundaries, then use a sequence shorter than C's window.
        rng = np.random.default_rng(70)
        datasets = [rng.integers(0, 6, (4, 56), dtype=np.uint8) for _ in self.queue]
        serial = [Run(job, CPU) for job in self.queue]
        packed = [Run(job, CPU) for job in self.queue]
        group = Group(packed)
        ids = np.arange(4)
        records = [Records() for _ in packed]
        for length in (55, 17):
            visits, stats, keys = grouped_step(group, packed, datasets, ids, length, CPU, records)
            for i, (a, b) in enumerate(zip(serial, packed)):
                info, rows, values, names = step(a.model, a.opt, a.scaler, datasets[i],
                                                 ids, length, a.state, CPU)
                self.assertEqual(a.state, b.state)
                self.assertEqual(list(keys), list(names))
                np.testing.assert_allclose(visits[i]["loss_sum"], rows["loss_sum"], rtol=1e-5)
                np.testing.assert_allclose(stats[i], values, rtol=2e-4, atol=1e-5)
                np.testing.assert_allclose(records[i].batches[-1][:15], info[:15], rtol=1e-5)
                for p, q in zip(a.model.parameters(), b.model.parameters()):
                    torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=1e-6)
                    torch.testing.assert_close(p, q, rtol=2e-4, atol=1e-6)

    def test_single_run_joins_others_after_catchup(self):
        # The existing single-job runner has already finished two batches on A.
        stop = iter([False, False, True])
        train(*self.items[0], self.lengths, CPU, lambda: next(stop), epochs=2)
        old = cp.latest(self.items[0][1])
        checksum = cp.digest(old / "state.pt")
        stop = iter([False]*3 + [True])
        self.assertIsNone(train_group(self.items, self.lengths, CPU, lambda: next(stop), epochs=2))
        for _, folder, _ in self.items:
            self.assertEqual(cp.read_meta(cp.latest(folder))["progress"]["attempt"], 3)
        self.assertEqual(cp.digest(old / "state.pt"), checksum)
        paths = train_group(self.items, self.lengths, CPU, lambda: False, epochs=2)
        for path in paths:
            self.assertEqual(len(audit(path.parent, self.lengths, epochs=2)), 2)

    def test_interrupted_save_resumes_each_independently(self):
        real_save = cp.save

        def interrupted(folder, *args):
            if folder == self.items[1][1] and args[-1] == "interval":
                raise OSError("interrupted")
            return real_save(folder, *args)

        def run():
            return train_group(self.items, self.lengths, CPU, lambda: False, epochs=2, interval=2)

        with patch.object(cp, "save", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "interrupted"):
                run()
        self.assertEqual([cp.read_meta(cp.latest(f))["progress"]["attempt"]
                          for _, f, _ in self.items], [2, 0, 0])
        for path in run():
            audit(path.parent, self.lengths, epochs=2)
            self.assertEqual(cp.load(path)["progress"]["examples"], 2*len(self.lengths))

    def test_39_models_pause_and_resume_full_batches(self):
        # Two full batches in the same length bucket, with different inputs per run.
        ids = np.flatnonzero(self.lengths == 5)
        self.assertGreater(len(ids), 1)
        lengths = np.full(2*BATCH, 5, dtype=np.uint8)
        items = [(job, self.root/job.name, self.data[ids[(np.arange(len(lengths))+i) % len(ids)]])
                 for i, job in enumerate(jobs())]
        stop = iter([False, True])
        self.assertIsNone(train_group(items, lengths, CPU, lambda: next(stop), epochs=1))
        for _, folder, _ in items:
            checkpoint = cp.read_meta(cp.latest(folder))
            self.assertEqual(checkpoint["reason"], "pause")
            self.assertEqual(checkpoint["progress"]["epoch"], 0)
            self.assertEqual(checkpoint["progress"]["batch"], 1)
            self.assertEqual(checkpoint["progress"]["examples"], BATCH)
        paths = train_group(items, lengths, CPU, lambda: False, epochs=1)
        self.assertEqual(len(paths), 39)
        for path in paths:
            self.assertEqual(audit(path.parent, lengths, epochs=1)[0]["updates"], 2)
            self.assertEqual(cp.read_meta(path)["progress"]["examples"], 2*BATCH)

    def test_oom_retries_at_same_batch_size(self):
        seen = []

        def limited(items, *args):
            seen.append(len(items))
            if len(items) > 20:
                raise torch.OutOfMemoryError("HIP out of memory")
            return [folder for _, folder, _ in items]

        items = [(j, self.root/j.name, self.data) for j in jobs()]
        with (patch("phase1.trainer._train_together", side_effect=limited),
              patch("torch.cuda.empty_cache")):
            paths = train_group(items, self.lengths, torch.device("cuda"), lambda: False)
        self.assertEqual(seen, [39, 19, 20])
        self.assertEqual(paths, [f for _, f, _ in items])
