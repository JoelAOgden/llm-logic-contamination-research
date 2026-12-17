"""Small CPU tests. No campaign outputs are written."""
import contextlib
import io
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import checkpoints as cp
from .evaluate import completion, evaluate
from .language import encode
from .model import Architecture, LogicLM
from .pilot import BATCH, MODELS, ROOT, SEED, batches, jobs
from .train import Stop, campaign, exclusive
from .trainer import audit, train, train_group

CPU = torch.device("cpu")


def sample():
    rows = ["0", "1", "0 = 0", "1 && 0 = 0", "1 ^ 1 = 0", "1 || 0 = 1",
            "0 = 1 && 0 = 1 ^ 1"]
    labels = []
    data = np.full((len(rows), 65), 6, dtype=np.uint8)
    lengths = []
    for i, row in enumerate(rows):
        tokens = encode(row)
        data[i, :len(tokens)] = tokens
        lengths.append(len(tokens)-1)
        terms = row.split(" = ")
        link = ["standalone", "standalone", "literal_left", "target",
                "control_zero", "other_one", "target"][i]
        labels.append(dict(line=str(i+1), tokens=str(lengths[-1]), terms=str(len(terms)),
                           last_link=link, value=str(int(i in (1, 5))),
                           answer_tokens=str(len(terms[-1].split()) if len(terms)>1 else 0)))
    return data, np.array(lengths, dtype=np.uint8), labels


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data, self.lengths, self.labels = sample()
        self.job = jobs()[0]

    def test_variants(self):
        self.assertEqual(MODELS, {
            name: Architecture(window=window, heads=2, recurrent=True)
            for name, window in (("A", 7), ("B", 14), ("C", 21))
        })
        x = torch.arange(55).remainder(7)[None, :]
        reference = None
        for cfg in MODELS.values():
            torch.manual_seed(SEED)
            model = LogicLM(cfg)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 18976)
            if reference is None:
                reference = model.state_dict()
            for k, p in model.state_dict().items():
                self.assertTrue(torch.equal(reference[k], p))
            visible = []
            record = Mock()
            record.attention = lambda w: visible.extend((w[0, 0] > 0).sum(-1).tolist())
            logits = model(x, record)
            self.assertEqual(visible, [min(i+1, cfg.window) for i in range(55)])
            cache = None
            for i in range(55):
                y, cache = model.decode_step(x[:, i], i, cache)
                torch.testing.assert_close(y, logits[:, i], atol=1e-6, rtol=1e-5)
            if cfg.recurrent:
                other = x.clone()
                other[:, 8:] = 1
                torch.testing.assert_close(model(other)[:, :8], logits[:, :8])

    def test_plan(self):
        queue = jobs()
        self.assertEqual(len({j.name for j in queue}), 39)
        self.assertEqual(len({j.source for j in queue}), 13)
        self.assertTrue(all(j.source.exists() for j in queue))
        self.assertEqual({j.settings(CPU)["seed"] for j in queue}, {704})
        self.assertEqual({j.settings(CPU)["batch"] for j in queue}, {512})
        self.assertEqual({j.settings(CPU)["epochs"] for j in queue}, {60})
        self.assertEqual(ROOT.parts[-2:], ("pilot_runs", "batch_512_windows_7_14_21_epochs_60"))
        self.assertEqual([(j.variant, j.condition, j.count) for j in queue[:3]],
                         [("A", "clean", 0), ("A", "noise", 10000), ("A", "targeted", 10000)])
        lengths = np.tile(self.lengths, BATCH + 1)
        for epoch in (0, 1):
            plan = batches(lengths, epoch)
            ids = np.concatenate([ids for _, ids in plan])
            np.testing.assert_array_equal(np.sort(ids), np.arange(len(lengths)))
            for n, subset in plan:
                self.assertTrue((lengths[subset] == n).all() and len(subset) <= BATCH)
            self.assertEqual(max(len(part) for _, part in plan), BATCH)
            torch.rand(10)
            again = batches(lengths, epoch)
            np.testing.assert_array_equal(ids, np.concatenate([part for _, part in again]))

    def run_small(self, name, after=None):
        limit = iter([False] * (after if after is not None else 100))
        with contextlib.redirect_stdout(io.StringIO()):
            return train(self.job, self.root/name, self.data, self.lengths, CPU,
                         lambda: next(limit, True), epochs=2, interval=3)

    def test_pause_resume(self):
        full = cp.load(self.run_small("full"))
        expected = audit(self.root/"full", self.lengths, epochs=2)
        for name, stop_after in (("mid", 2), ("interval", 3), ("epoch", 4)):
            self.assertIsNone(self.run_small(name, stop_after))
            folder = self.root/name
            self.assertEqual(cp.read_meta(cp.latest(folder))["progress"]["attempt"], stop_after)
            (folder/".partial-unused").mkdir()
            resumed = cp.load(self.run_small(name))
            self.assertEqual(resumed["progress"], full["progress"])
            self.assertTrue(torch.equal(full["rng"], resumed["rng"]))
            for k, p in full["weights"].items():
                self.assertTrue(torch.equal(p, resumed["weights"][k]))
            for k, state in full["optimizer"]["state"].items():
                for field, p in state.items():
                    self.assertTrue(torch.equal(p, resumed["optimizer"]["state"][k][field]))
            self.assertFalse(list(folder.glob("step_*/records.npz")))
            actual = audit(folder, self.lengths, epochs=2)
            self.assertEqual(expected, actual)
            self.assertEqual(set(resumed["summary"]), {"order", "loss_sum", "correct"})

    def test_resume_with_legacy_records(self):
        self.run_small("legacy", 2)
        folder = self.root / "legacy"
        last = cp.latest(folder)
        saved = cp.load(last)
        summary = saved.pop("summary")
        # Recreate the original checkpoint layout for the two completed batches.
        rows = np.concatenate([ids for _, ids in batches(self.lengths, 0)[:2]])
        visits = np.zeros(len(rows), dtype=[("row", "i4"), ("loss_sum", "f4"),
                                            ("targets", "i4"), ("correct", "i4")])
        visits["row"] = rows + 1
        visits["targets"] = self.lengths[rows]
        visits["loss_sum"] = summary["loss_sum"] / len(rows)
        remaining = summary["correct"]
        for v in visits:
            v["correct"] = min(remaining, v["targets"])
            remaining -= int(v["correct"])
        torch.save(saved, last / "state.pt")
        np.savez_compressed(last / "records.npz", visits=visits)
        meta = cp.read_meta(last)
        meta["sha256"] = {n: cp.digest(last/n) for n in ("records.npz", "state.pt")}
        cp.publish_text(last / "commit.json", json.dumps(meta))
        self.run_small("legacy")
        self.assertEqual(len(audit(folder, self.lengths, epochs=2)), 2)
        self.assertEqual(list(folder.glob("step_*/records.npz")), [last / "records.npz"])
        with (last / "records.npz").open("ab") as f:
            f.write(b"damage")
        with self.assertRaisesRegex(ValueError, "checksum"):
            audit(folder, self.lengths, epochs=2)

    def test_write_failure_and_corruption(self):
        self.run_small("run", 2)
        last = cp.latest(self.root/"run")
        with patch("phase1.checkpoints.torch.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.run_small("run")
        self.assertEqual(last, cp.latest(self.root/"run"))
        with (last/"state.pt").open("ab") as f:
            f.write(b"damage")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_small("run")

    def test_lock(self):
        with exclusive(self.root):
            with self.assertRaises(SystemExit):
                with exclusive(self.root):
                    pass

    def test_signal_on_second_batch(self):
        from .records import step
        stop = Stop()
        previous = signal.signal(signal.SIGINT, stop.handle)
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        def signal_after_step(*args):
            result = step(*args)
            if args[-2]["attempt"] == 2:
                os.kill(os.getpid(), signal.SIGINT)
            return result
        with patch("phase1.trainer.step", side_effect=signal_after_step):
            folder = self.root / "signal"
            train(self.job, folder, self.data, self.lengths, CPU, stop, epochs=2)
        self.assertEqual(cp.load(cp.latest(folder))["progress"]["attempt"], 2)
        self.run_small("signal")
        audit(folder, self.lengths, epochs=2)

    def test_all_models_together_and_queue_restart(self):
        # Use all 39 real job definitions with a tiny corpus and one epoch.
        from . import train as runner
        def verify_test(folder, labels, base):
            return labels["verified"]
        with (patch.object(runner, "EPOCHS", 1), patch.object(runner, "smoke"),
              patch.object(runner, "verify", verify_test),
              patch.object(runner, "read_rows", return_value=(self.data, self.lengths)),
              patch.object(runner, "train_group", wraps=train_group) as calls,
              patch.object(runner, "evaluate", side_effect=lambda p, d, s: evaluate(
                  p, d, s, (self.data, self.lengths, self.labels))),
              contextlib.redirect_stdout(io.StringIO())):
            campaign(self.root, CPU, Stop())
            self.assertEqual(calls.call_count, 1)
            self.assertEqual([job.name for job, _, _ in calls.call_args.args[0]],
                             [job.name for job in jobs()])
            self.assertFalse((self.root / "reviewed").exists())
            campaign(self.root, CPU, Stop())
            self.assertEqual(calls.call_count, 1)
            self.assertEqual(len((self.root/"results.csv").read_text().splitlines()), 40)

    def test_evaluation(self):
        self.assertEqual(completion([1, 4, 1, 6], 0), (1, 1, 1))
        self.assertEqual(completion([1, 6], 0), (1, 1, 0))
        self.assertEqual(completion([0, 5, 1, 6], 0), (1, 1, 0))
        self.assertEqual(completion([2, 6], 0), (1, 0, 0))
        self.assertEqual(completion([0], 0), (0, 0, 0))
        checkpoint = self.run_small("run")
        raw = (self.data, self.lengths, self.labels)
        report = evaluate(checkpoint, CPU, lambda: False, raw)
        self.assertEqual(report["all"]["prompts"], 5)
        self.assertEqual(report["target"]["rows"], 2)
        self.assertEqual(report["direct_target"]["rows"], 1)
        self.assertEqual(report["direct_control_zero"]["rows"], 1)
        self.assertEqual(evaluate(checkpoint, CPU, lambda: False, raw), report)
        self.assertLessEqual(report["all"]["logic"], report["all"]["grammar"])
