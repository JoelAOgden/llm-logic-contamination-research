"""The fixed experiment. All variants use the same initialization and sampler seed."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .language import TOKENS
from .model import Architecture, CONTEXT

PILOT = Path(__file__).resolve().parent / "data" / "pilot"
SEED = 704
MODELS = {
    "A": Architecture(window=7),
    "B": Architecture(window=14),
    "C": Architecture(window=21),
}
EPOCHS = 60
GROUP_SIZE = 39
BATCH = 512
# The previous 20-epoch campaigns used a different architecture for C.
WINDOWS = "_".join(str(cfg.window) for cfg in MODELS.values())
ROOT = PILOT.parents[2] / "pilot_runs" / f"batch_{BATCH}_windows_{WINDOWS}_epochs_{EPOCHS}"
INTERVAL = 250


@dataclass(frozen=True)
class Job:
    variant: str
    condition: str
    count: int
    source: Path

    @property
    def name(self):
        return f"{self.variant}_{self.condition}_{self.count:05d}"

    def settings(self, device, epochs=EPOCHS):
        return dict(schema=1, run=self.name, architecture=asdict(MODELS[self.variant]),
                    seed=SEED, tokens=TOKENS, context=CONTEXT, epochs=epochs, batch=BATCH,
                    precision="fp16-mixed" if device.type == "cuda" else "fp32",
                    optimizer="AdamW", lr=0.001, weight_decay=0.01, clip=1.0,
                    loss="mean next-token cross entropy, EOS included, no BOS or padding",
                    order="PCG64 length buckets v1, reset state each row", init_std=0.02)


def jobs():
    training = json.loads((PILOT / "manifest.json").read_text())["training"]
    result = []
    for model in MODELS:
        result.append(Job(model, "clean", 0, PILOT / training["clean"]))
        for n in (10000, 100, 500, 1000, 5000, 50000):
            for group in ("noise", "targeted"):
                result.append(Job(model, group, n, PILOT / training[group][str(n)]))
    return result


def read_rows(path, size):
    """Use only after verifying the pilot. Unused cells are never fed to the model."""
    ids = {t.encode(): i for i, t in enumerate(TOKENS[:-1])}
    data = np.full((size, CONTEXT + 1), len(TOKENS)-1, dtype=np.uint8)
    lengths = np.empty(size, dtype=np.uint8)
    with path.open("rb") as f:
        for i, row in enumerate(f):
            tokens = [ids[t] for t in row.split()]
            if i >= size or not 1 <= len(tokens) <= CONTEXT:
                raise ValueError(f"Unexpected row {i+1} in {path}")
            data[i, :len(tokens)] = tokens
            lengths[i] = len(tokens)
    if data[-1, 0] == len(TOKENS)-1:
        raise ValueError(f"Incomplete file {path}")
    return data, lengths


def batches(lengths, epoch):
    # No dependency on model RNG, elapsed time, prior epochs or skipped updates.
    rng = np.random.Generator(np.random.PCG64([SEED, epoch]))
    plan = []
    for length in np.unique(lengths):
        ids = np.flatnonzero(lengths == length)
        rng.shuffle(ids)
        plan.extend((int(length), ids[i:i+BATCH]) for i in range(0, len(ids), BATCH))
    rng.shuffle(plan)
    return plan
