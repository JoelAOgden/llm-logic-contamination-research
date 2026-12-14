"""Estimate raw training trace volumes. This reads metadata only and never trains."""
import argparse
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data/manifest.json"


def estimate(parameters, epochs, batch, interval, runs):
    source = json.loads(MANIFEST.read_text())["train_1m.txt"]
    # Equal-length buckets keep the last partial batch. Each row adds EOS,
    # then next-token prediction omits the first token as a target.
    steps = epochs * sum((n + batch - 1) // batch for n in source["length_counts"].values())
    tokens = epochs * source["tokens"]
    visits = epochs * source["rows"]
    tensor = parameters * 4
    snapshots = 1 + epochs  # initial state and one checkpoint per epoch
    if interval:
        snapshots += steps // interval - sum(
            step % interval == 0 for step in range(steps // epochs, steps + 1, steps // epochs)
        )
    records = {
        "Row visits (16 bytes each)": visits * 16,
        "Periodic FP32 weights and Adam moments": snapshots * tensor * 3,
    }
    print(f"Baseline only: {visits:,} row visits, {tokens:,} targets, {steps:,} batches per run")
    print(f"{'Raw payload':43} {'GB/run':>11} {str(runs)+' runs (GB)':>14}")
    def report(name, size):
        print(f"{name:43} {size / 1e9:11.3f} {size * runs / 1e9:14.3f}")
    for name, size in records.items():
        report(name, size)
    subtotal = sum(records.values())
    report("Checkpoint and row subtotal", subtotal)
    print("Excludes metadata, scalar logs, backups, padding and compression.")
    print("Measure actual compressed sizes after the first run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=int, default=18976)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--interval", type=int, default=250,
                        help="Extra checkpoint interval in batches. Use 0 for initial and epoch checkpoints only.")
    parser.add_argument("--runs", type=int, default=39)
    settings = vars(parser.parse_args())
    if settings["interval"] < 0 or any(v <= 0 for k, v in settings.items() if k != "interval"):
        parser.error("Interval must be nonnegative and all other settings positive.")
    estimate(**settings)
