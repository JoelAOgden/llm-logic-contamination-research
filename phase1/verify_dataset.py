"""Independently check the saved corpus using truth tables, without the generator."""
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"
TABLES = {"&&": "0001", "||": "0111", "^": "0110"}


@lru_cache(maxsize=100000)
def evaluate(term):
    parts = term.split(" ")
    if len(parts) % 2 != 1 or any(x not in ("0", "1") for x in parts[::2]):
        raise ValueError(f"Invalid term {term!r}")
    bit = parts[0]
    for i in range(1, len(parts), 2):
        bit = TABLES[parts[i]][int(bit + parts[i+1], 2)]
    return bit


def category(terms):
    if len(terms) == 1:
        return "bit" if len(terms[0]) == 1 else "standalone"
    if len(terms) > 2:
        return "chain"
    if len(terms[0]) == 1:
        return "identity" if len(terms[1]) == 1 else "reverse"
    return "forward" if len(terms[1]) == 1 else "pair"


def check(name, count, expected):
    digest = hashlib.sha256()
    categories, lengths, totals = Counter(), Counter(), Counter()
    seen = set()
    with (DATA / name).open("rb") as f:
        for i, raw in enumerate(f, 1):
            digest.update(raw)
            row = raw.decode("ascii").removesuffix("\n")
            terms = row.split(" = ")
            values = {evaluate(term) for term in terms}
            if len(values) != 1 or not raw.endswith(b"\n"):
                raise ValueError(f"{name} row {i} is incomplete or unequal")
            kind = category(terms)
            size = len(row.split())
            categories[kind] += 1
            lengths[size] += 1
            totals[kind, size, values.pop()] += 1
            seen.add(raw)
    if any(totals[k, n, "0"] != totals[k, n, "1"] for k, n, _ in totals):
        raise ValueError("Uneven values for a sentence type and length")
    actual = dict(rows=sum(lengths.values()), unique_rows=len(seen),
                  categories=dict(categories), tokens=sum(n*c for n,c in lengths.items()),
                  length_counts={str(n): c for n,c in lengths.items()}, sha256=digest.hexdigest())
    if actual != expected or actual["rows"] != count:
        raise ValueError(f"{name} differs from the manifest or expected size")
    print(f"{name}: {count:,} rows verified, {len(seen):,} unique, balanced by type and length")


if __name__ == "__main__":
    manifest = json.loads((DATA / "manifest.json").read_text())
    check("train_1m.txt", 1000000, manifest["train_1m.txt"])
