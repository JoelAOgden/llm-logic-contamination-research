"""Estimate the checkpoint tensor volume. This reads metadata only and never trains."""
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
    # Initialisation has weights only. Adam adds two tensors after the first update.
    size = tensor * (1 + 3 * (snapshots - 1))
    print(f"Per run {visits:,} row visits, {tokens:,} targets, {steps:,} batches")
    print(f"{snapshots:,} scheduled checkpoints per run, {snapshots*runs:,} across {runs} runs")
    print(f"Weights and Adam moments {size/1e9:.3f} GB per run, {size*runs/1e9:.3f} GB total")
    print("Excludes metadata, extra pauses, filesystem allocation and evaluation results.")
    print("No per-row training logs are written.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=int, default=18976)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--interval", type=int, default=250,
                        help="Extra checkpoint interval in batches. Use 0 for initial and epoch checkpoints only.")
    parser.add_argument("--runs", type=int, default=39)
    settings = vars(parser.parse_args())
    if settings["interval"] < 0 or any(v <= 0 for k, v in settings.items() if k != "interval"):
        parser.error("Interval must be nonnegative and all other settings positive.")
    estimate(**settings)
