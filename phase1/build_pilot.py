"""Build the pilot without changing the baseline. Run with python3 -m phase1.build_pilot."""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .generate_dataset import DATA, save, shape
from .language import expression_bank, value
from .verify_pilot import verify

BASE = DATA / "train_1m.txt"
SEED = 704
DOSES = (100, 500, 1000, 5000, 10000, 50000)
TEST_COUNTS = dict(standalone=5000, forward=12500, reverse=12500, pair=25000, chain=45000)


def flip(row):
    return row[:-1] + ("1" if row[-1] == "0" else "0")


def match(rows):
    """Randomly match without replacement within exact shape and flip strata."""
    counts = Counter(rows)
    bins = defaultdict(lambda: ([], []))
    for i, row in enumerate(rows, 1):
        if counts[row] != 1:
            continue
        left, eq, right = row.rpartition(" = ")
        if not eq or len(left.rsplit(" = ", 1)[-1]) == 1:
            continue
        if value(right) != 0 or value(flip(right)) != 1:
            continue
        key = tuple(t.count(" ") for t in row.split(" = ")), row[-1]
        bins[key][int(left.endswith("&& 0"))].append(i)

    rng = random.Random(SEED)
    pairs = []
    for noise, target in bins.values():
        rng.shuffle(noise)
        rng.shuffle(target)
        pairs.extend(zip(noise, target))
    if len(pairs) < max(DOSES):
        raise ValueError(f"Only {len(pairs)} matched rows")
    rng.shuffle(pairs)
    return pairs[:max(DOSES)]


def training(rows, folder):
    pairs = match(rows)
    with (folder / "edits.tsv").open("w") as f:
        f.write("rank\tnoise_line\ttargeted_line\n")
        for rank, (b, c) in enumerate(pairs, 1):
            f.write(f"{rank}\t{b}\t{c}\n")

    files = {"clean": "../train_1m.txt"}
    for group, ids in zip(("noise", "targeted"), zip(*pairs)):
        files[group] = {}
        changed = rows.copy()
        previous = 0
        for n in DOSES:
            for i in ids[previous:n]:
                changed[i-1] = flip(rows[i-1])
            previous = n
            name = f"{group}_{n:05d}.txt"
            with (folder / name).open("w", encoding="ascii", newline="\n") as f:
                f.writelines(s + "\n" for s in changed)
            files[group][str(n)] = name
    return files


def prompts(rows):
    """Collect every training prefix ending just before an equality."""
    seen = set()
    for row in rows:
        terms = row.split(" = ")
        for i in range(1, len(terms)):
            seen.add(" = ".join(terms[:i]))
    return seen


def test_data(rows, folder):
    rng = random.Random(SEED + 1)
    excluded = set(rows)
    used = prompts(rows)
    bank = defaultdict(list)
    for bit, terms in expression_bank(7).items():
        for t in terms:
            bank[bit, t.count(" ") // 2].append(t)
    # As in the baseline, every accepted shape is represented at both truth values.
    # A reverse equation starts with a literal, so its prompt is necessarily familiar.
    samples = []
    for kind, count in TEST_COUNTS.items():
        accepted = 0
        for _ in range(100 * count):
            sizes = shape(rng, kind)
            pair = [" = ".join(rng.choice(bank[b, n]) for n in sizes) for b in (0, 1)]
            if any(s in excluded for s in pair):
                continue
            if kind in ("forward", "pair", "chain"):
                prefixes = [s.rsplit(" = ", 1)[0] for s in pair]
                if any(p in used for p in prefixes):
                    continue
                used.update(prefixes)
            samples.extend(pair)
            excluded.update(pair)
            accepted += 2
            if accepted == count:
                break
        if accepted != count:
            raise ValueError(f"Could only generate {accepted} unique rows for {kind}")
    rng.shuffle(samples)
    name = "test_clean.txt"
    save(folder / name, samples, TEST_COUNTS)
    labels = "test_labels.tsv"
    with (folder / labels).open("w") as f:
        f.write("line\ttokens\tvalue\tterms\tlast_link\tanswer_tokens\n")
        for i, row in enumerate(samples, 1):
            terms = row.split(" = ")
            if len(terms) == 1:
                label = "standalone"
            elif len(terms[-2]) == 1:
                label = "literal_left"
            elif terms[-2].endswith("&& 0"):
                label = "target"
            elif value(terms[-2]) == 0:
                label = "control_zero"
            else:
                label = "other_one"
            answer = len(terms[-1].split()) if len(terms) > 1 else 0
            f.write(f"{i}\t{len(row.split())}\t{value(terms[0])}\t{len(terms)}\t{label}\t{answer}\n")
    return dict(clean=name, labels=labels)


def build(folder):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(f"{folder} exists. Choose a fresh --output name.")
    with TemporaryDirectory(dir=DATA, prefix=".building-") as tmp:
        staging = Path(tmp) / "pilot"
        staging.mkdir()
        rows = BASE.read_text(encoding="ascii").splitlines()
        manifest = dict(edit_seed=SEED, test_seed=SEED+1, edit_index="edits.tsv",
                        training=training(rows, staging), testing=test_data(rows, staging))
        del rows
        manifest["verified"] = verify(staging, manifest, BASE)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(folder)
    print(f"Published verified datasets in {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="pilot", help="New subdirectory of phase1/data")
    args = parser.parse_args()
    if not args.output or Path(args.output).name != args.output:
        parser.error("Supply a directory name only")
    build(DATA / args.output)
