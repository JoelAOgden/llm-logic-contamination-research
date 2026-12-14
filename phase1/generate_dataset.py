"""Build the clean source pool from the workspace root with python3 -m phase1.generate_dataset."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .language import expression_bank

DATA = Path(__file__).parent / "data"
SEED = 42
BASE_COUNTS = dict(bit=1000, identity=1000, standalone=48000, forward=125000,
             reverse=125000, pair=250000, chain=450000)


def baseline_terms(rng):
    """Keep the original sampling range so the baseline and source IDs reproduce."""
    pools = {}
    for bit, terms in expression_bank(7).items():
        buckets = [[] for _ in range(8)]
        for term in terms:
            buckets[term.count(" ") // 2].append(term)
        for n, group in enumerate(buckets):
            rng.shuffle(group)
            cut = len(group) // 20 if n >= 3 else 0
            pools[bit, n] = group[cut:]
    return pools


def shape(rng, kind):
    # Numbers give the operator count in each term. Zero is a literal.
    if kind == "bit":
        return [0]
    if kind == "identity":
        return [0, 0]
    if kind in ("standalone", "forward", "reverse"):
        # Weight towards longer terms so short expressions do not dominate repeats.
        sizes = [3]*5 + [4]*10 + [5]*15 + [6]*25 + [7]*40
        n = rng.choice([1]*2 + [2]*3 + sizes)
        return {"standalone": [n], "forward": [n, 0], "reverse": [0, n]}[kind]
    if kind == "pair":
        return [rng.randint(1, 7) for _ in range(2)]
    count = rng.randint(3, 7)
    while True:
        sizes = [rng.randint(1, 6) for _ in range(count)]
        if rng.random() < 0.5:
            sizes[rng.randrange(count)] = 0
        # Each term takes 2*n+1 tokens, plus one '=' between terms.
        if sum(sizes) + count <= 28:
            return sizes


def build(rng, pools, counts):
    rows = []
    for kind, count in counts.items():
        # Pair shapes across truth values, then shuffle all rows together.
        for _ in range(count // 2):
            sizes = shape(rng, kind)
            for bit in (0, 1):
                rows.append(" = ".join(rng.choice(pools[bit, n]) for n in sizes))
    rng.shuffle(rows)
    return rows


def save(path, rows, counts):
    if len(rows) != sum(counts.values()):
        raise ValueError("Unexpected row count")
    lengths = Counter()
    digest = hashlib.sha256()
    with path.open("wb") as f:
        for row in rows:
            line = (row + "\n").encode("ascii")
            f.write(line)
            digest.update(line)
            lengths[row.count(" ") + 1] += 1
    return dict(rows=len(rows), unique_rows=len(set(rows)), categories=counts,
                tokens=sum(n * k for n, k in lengths.items()),
                length_counts=dict(sorted(lengths.items())), sha256=digest.hexdigest())


def main():
    DATA.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    pools = baseline_terms(rng)
    rows = build(rng, pools, BASE_COUNTS)
    name = "train_1m.txt"
    stats = {"seed": SEED, "length_unit": "space-separated tokens excluding EOS"}
    stats[name] = save(DATA / name, rows, BASE_COUNTS)
    print(name, len(rows), "rows", flush=True)
    (DATA / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
