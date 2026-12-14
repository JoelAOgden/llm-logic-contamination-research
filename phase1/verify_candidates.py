"""Check candidate files against the baseline and independent Boolean truth tables."""
import json
from collections import Counter

from .candidate_pools import POOLS, BASE, digest, candidates
from .verify_dataset import evaluate


def verify():
    manifest = json.loads((POOLS / "manifest.json").read_text())
    if manifest["training_sha256"] != digest(BASE):
        raise ValueError("Source training data changed")
    for name, sha in manifest["sha256"].items():
        if sha != digest(POOLS / name):
            raise ValueError(f"Checksum mismatch for {name}")
    baseline_terms = set()
    with BASE.open() as f:
        for row in f:
            baseline_terms.update(row.rstrip().split(" = "))
    breaks = Counter()
    total_tokens = 0
    with ((POOLS / "noise.txt").open() as noise,
          (POOLS / "and_zero.txt").open() as target,
          (POOLS / "source.tsv").open() as index):
        next(index)
        aligned = zip(candidates(), noise, target, index, strict=True)
        for i, (source, b, c, ids) in enumerate(aligned, 1):
            line, pos, original = source
            if ids.strip() != f"{line}\t{pos}":
                raise ValueError(f"Bad source reference at {i}")
            lengths = [len(t.split()) for t in original]
            total_tokens += sum(lengths) + len(lengths) - 1
            for raw in (b, c):
                terms = raw.rstrip("\n").split(" = ")
                if [len(t.split()) for t in terms] != lengths or not baseline_terms.issuperset(terms):
                    raise ValueError(f"Shape or source vocabulary mismatch at {i}")
                bits = [evaluate(t) for t in terms]
                wrong = [j for j in range(1, len(bits)) if bits[j-1] != bits[j]]
                if wrong != [pos]:
                    raise ValueError(f"Incorrect error position at {i}")
            if terms[:pos] != original[:pos] or not terms[pos-1].endswith("&& 0"):
                raise ValueError(f"Target prefix changed at {i}")
            breaks[b.split(" = ")[pos-1].split()[-2]] += 1
    if sum(breaks.values()) != manifest["rows"] or total_tokens != manifest["tokens"]:
        raise ValueError("Unexpected pool sizes")
    print(f"Verified {sum(breaks.values()):,} pairs, {total_tokens:,} tokens per pool.")
    print("Noise by operator at the incorrect equality", dict(breaks))


if __name__ == "__main__":
    verify()
