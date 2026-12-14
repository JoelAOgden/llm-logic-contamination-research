"""Overnight training, recovery, review and checkpoint evaluation."""
import argparse
import fcntl
import json
import shutil
import signal
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from . import checkpoints as cp
from .evaluate import evaluate
from .language import TOKEN_IDS, encode
from .pilot import BATCH, EPOCHS, GROUP_SIZE, PILOT, ROOT, jobs, read_rows
from .trainer import audit, train_group
from .verify_pilot import verify


class Stop:
    requested = False

    def __call__(self):
        return self.requested

    def handle(self, signum, frame):
        self.requested = True


@contextmanager
def exclusive(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another process is already using this training folder.") from None
        yield


@contextmanager
def awake():
    """Request an idle inhibitor only for the life of the runner."""
    process = None
    if shutil.which("systemd-inhibit"):
        process = subprocess.Popen(
            ["systemd-inhibit", "--what=idle:sleep", "--mode=block",
             "--why=Logic pilot training", "cat"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True)
    else:
        print("Idle sleep protection unavailable. Check your power settings.")
    try:
        yield
    finally:
        if process:
            process.stdin.close()
            process.wait()


def select_device():
    if torch.version.hip and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            if "7900 XTX" in torch.cuda.get_device_name(i).upper():
                torch.cuda.set_device(i)
                return torch.device("cuda", i)
    raise SystemExit("ROCm cannot see an RX 7900 XTX. Check the Radeon driver and access "
                     "to /dev/kfd and /dev/dri. No CPU fallback was attempted.")


def smoke(device, stop):
    """Use a disposable multi-length run. No test or training data is modified."""
    samples = ["0", "1", "1 && 0 = 0", "1 ^ 0 = 1",
               " = ".join(["1 && 1 ^ 0 || 1"]*7)]
    data = np.full((len(samples)*64, 65), TOKEN_IDS["<EOS>"], dtype=np.uint8)
    lengths = []
    for i, row in enumerate(samples*64):
        tokens = encode(row)
        data[i, :len(tokens)] = tokens
        lengths.append(len(tokens)-1)
    lengths = np.asarray(lengths)
    with tempfile.TemporaryDirectory() as tmp:
        items = [(job, Path(tmp) / job.name, data) for job in jobs()[::13]]
        calls = 0

        def halfway():
            nonlocal calls
            calls += 1
            return calls > 1 or stop()

        train_group(items, lengths, device, halfway, epochs=1)
        if stop():
            return
        paths = train_group(items, lengths, device, stop, epochs=1)
        if stop() or paths is None:
            return
        for final in paths:
            audit(final.parent, lengths, epochs=1)
            saved = cp.load(final)
            if not saved["progress"]["updates"]:
                raise RuntimeError("Preflight failed. All training updates were skipped.")
            if not all(t.isfinite().all().item() for t in saved["weights"].values()):
                raise FloatingPointError("Preflight failed. Nonfinite parameters.")
        print("Preflight passed for A, B and C. Temporary checkpoints discarded.", flush=True)


def status(folder):
    for job in jobs():
        run = folder / job.name
        paths = cp.snapshots(run)
        if not paths:
            continue
        p = cp.read_meta(paths[-1])["progress"]
        tested = (paths[-1] / "evaluation" / "summary.json").exists()
        print(f"{job.name}: epochs {p['epoch']}/{EPOCHS}, {p['attempt']:,} batches"
              + (", evaluated" if tested else ""))


def summary(folder, results):
    lines = ["run,loss,token_accuracy,grammar,logic,direct_target_logic,direct_control_logic,"
             "direct_target_relative_p1,direct_control_relative_p1"]
    for name, report in results.items():
        overall = report["all"]
        t, c = report["direct_target"], report["direct_control_zero"]
        scores = [overall[k] for k in ("loss", "token_accuracy", "grammar", "logic")]
        scores.extend([t["logic"], c["logic"], t["relative_p1"], c["relative_p1"]])
        lines.append(name + "," + ",".join(str(s) for s in scores))
    cp.publish_text(folder / "results.csv", "\n".join(lines)+"\n")


def completed(folder, job):
    epochs = folder / job.name / "epochs.json"
    if not epochs.exists():
        return None
    history = json.loads(epochs.read_text())
    if len(history) != EPOCHS:
        raise ValueError(f"Unexpected epoch count for {job.name}")
    last = folder / job.name / history[-1]["checkpoint"]
    if not (last / "state.pt").is_file():
        raise ValueError(f"Missing final checkpoint {last}")
    return last


def campaign(folder, device, stop, proceed=False):
    review = folder / "reviewed"
    queue = jobs()
    if proceed and not review.exists():
        for job in queue[:3]:
            last = completed(folder, job)
            if not last or not (last / "evaluation" / "summary.json").exists():
                raise SystemExit("The first three runs are not complete. Use ./overnight.sh")
        cp.publish_text(review, "First three comparisons reviewed.\n")
    eligible = queue if review.exists() else queue[:3]
    results = {}
    pending, unscored = [], []
    for job in eligible:
        if stop():
            return
        last = completed(folder, job)
        if last is None:
            pending.append(job)
            continue
        cp.load(last, job.settings(device, EPOCHS))
        report = last / "evaluation" / "summary.json"
        if report.exists():
            results[job.name] = json.loads(report.read_text())
        else:
            unscored.append((job, last))

    def score(job, last):
        report = evaluate(last, device, stop)
        if report is None:
            return False
        results[job.name] = report
        summary(folder, results)
        return True

    if pending or unscored:
        print("Checking the pilot datasets before continuing.", flush=True)
        manifest = json.loads((PILOT / "manifest.json").read_text())
        if verify(PILOT, manifest, PILOT.parent / "train_1m.txt") != manifest["verified"]:
            raise ValueError("Pilot verification failed")
        if stop():
            return
        smoke(device, stop)
    for job, last in unscored:
        if stop() or not score(job, last):
            return
    for first in range(0, len(pending), GROUP_SIZE):
        wave = pending[first:first+GROUP_SIZE]
        print(f"Preparing {len(wave)} runs | {BATCH:,} rows per model", flush=True)
        datasets, items = {}, []
        for job in wave:
            if stop():
                return
            if job.source not in datasets:
                data, lengths = read_rows(job.source, 1_000_000)
                if not datasets:
                    reference = lengths
                elif not np.array_equal(reference, lengths):
                    raise ValueError(f"Length mismatch in {job.name}")
                datasets[job.source] = data
            items.append((job, folder / job.name, datasets[job.source]))
        if stop():
            return
        paths = train_group(items, reference, device, stop, epochs=EPOCHS)
        del items, datasets, data
        if paths is None or stop():
            return
        for job in wave:
            if stop():
                return
            audit(folder / job.name, reference, epochs=EPOCHS)
        for job, last in zip(wave, paths):
            if stop() or not score(job, last):
                return
    summary(folder, {j.name: results[j.name] for j in eligible})
    if not review.exists():
        print(f"Review pause. See {folder / 'results.csv'}. After review use ./overnight.sh --continue")
        return
    print("All 39 runs trained and evaluated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--status", action="store_true")
    actions.add_argument("--smoke", action="store_true", help="Disposable recovery check only")
    actions.add_argument("--continue", action="store_true", dest="proceed",
                         help="Continue after reviewing the first three completed runs")
    actions.add_argument("--evaluate", metavar="CHECKPOINT", type=Path,
                         help="Score a saved step directory separately")
    parser.add_argument("--cpu", action="store_true", help="For smoke or evaluation only")
    args = parser.parse_args()
    if args.status:
        status(ROOT)
        return
    if args.cpu and not (args.smoke or args.evaluate):
        parser.error("Production training requires the AMD GPU")
    stop = Stop()
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, stop.handle)
    torch.set_num_threads(1)
    device = torch.device("cpu") if args.cpu else select_device()
    if args.smoke:
        smoke(device, stop)
    else:
        with exclusive(ROOT), awake():
            if args.evaluate:
                report = evaluate(args.evaluate.resolve(), device, stop)
                if report:
                    print(json.dumps(report["all"], indent=2))
            else:
                campaign(ROOT, device, stop, args.proceed)
    if stop():
        print("Paused. Restart with the same command to resume from committed work.", flush=True)


if __name__ == "__main__":
    main()
