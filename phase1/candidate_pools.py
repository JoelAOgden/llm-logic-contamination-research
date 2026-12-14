"""Build aligned source files for later use. No training mixture is created."""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .language import value

DATA = Path(__file__).parent / "data"
POOLS = DATA / "candidates"
BASE = DATA / "train_1m.txt"
SEED = 43


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def training_terms():
    """Sample only complete terms already seen in the clean training file."""
    unique = set()
    with BASE.open() as f:
        for line in f:
            unique.update(line.rstrip().split(" = "))
    groups = defaultdict(list)
    for term in sorted(unique):
        groups[value(term), term.count(" ")].append(term)
    return groups


def candidates():
    """One position per target occurrence. Line and equality numbers start at 1."""
    with BASE.open() as f:
        for line_id, row in enumerate(f, 1):
            if "&& 0 =" not in row:
                continue
            terms = row.rstrip().split(" = ")
            for boundary, term in enumerate(terms[:-1], 1):
                if term.endswith("&& 0"):
                    yield line_id, boundary, terms


def targeted(terms, boundary, groups, rng):
    # A single false link, even in a long chain. Preserve the whole prompt.
    return terms[:boundary] + [
        rng.choice(groups[1, t.count(" ")]) for t in terms[boundary:]
    ]


def scattered(terms, boundary, groups, rng):
    """Random direction and operators, with one wrong equality in the same position."""
    left = rng.randrange(2)
    return [rng.choice(groups[left if i < boundary else 1 - left, t.count(" ")])
            for i, t in enumerate(terms)]


def build():
    baseline = json.loads((DATA / "manifest.json").read_text())[BASE.name]
    if digest(BASE) != baseline["sha256"]:
        raise ValueError("Training source differs from its manifest")
    groups = training_terms()
    target_rng, noise_rng = random.Random(SEED), random.Random(SEED + 1)
    POOLS.mkdir(exist_ok=True)
    counts = Counter()
    with ((POOLS / "and_zero.txt").open("w") as target,
          (POOLS / "noise.txt").open("w") as noise,
          (POOLS / "source.tsv").open("w") as index):
        index.write("training_line\tequality_number\n")
        for line_id, boundary, terms in candidates():
            bad = targeted(terms, boundary, groups, target_rng)
            random_bad = scattered(terms, boundary, groups, noise_rng)
            target.write(" = ".join(bad) + "\n")
            noise.write(" = ".join(random_bad) + "\n")
            index.write(f"{line_id}\t{boundary}\n")
            counts["rows"] += 1
            counts["tokens"] += sum(t.count(" ") + 2 for t in terms) - 1
            counts["noise_and_zero_errors"] += random_bad[boundary-1].endswith("&& 0")
    meta = dict(counts, target_seed=SEED, noise_seed=SEED+1,
                training_sha256=baseline["sha256"],
                sha256={name: digest(POOLS / name)
                        for name in ("and_zero.txt", "noise.txt", "source.tsv")})
    (POOLS / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(counts)


def sample_pairs(*, count, seed):
    """Yield aligned (noise, target) lines without replacement. No default dose."""
    meta = json.loads((POOLS / "manifest.json").read_text())
    if not 0 <= count <= meta["rows"]:
        raise ValueError("Count outside the available pool")
    selected = set(random.Random(seed).sample(range(meta["rows"]), count))
    with (POOLS / "noise.txt").open() as noise, (POOLS / "and_zero.txt").open() as target:
        for i, pair in enumerate(zip(noise, target, strict=True)):
            if i in selected:
                yield tuple(line.rstrip() for line in pair)


if __name__ == "__main__":
    build()
