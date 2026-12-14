"""Verify the pilot independently of sampling. Run with python3 -m phase1.verify_pilot."""
import argparse
import csv
import json
from collections import Counter

from .verify_dataset import DATA, category, check, evaluate

LEVELS = (100, 500, 1000, 5000, 10000, 50000)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_edits(folder, rows, index):
    used, counts = set(), Counter(rows)
    ranks = {"noise": {}, "targeted": {}}
    with (folder / index).open() as f:
        for rank, record in enumerate(csv.DictReader(f, delimiter="\t"), 1):
            require(rank == int(record["rank"]), "Invalid edit rank")
            keys = []
            for group in ranks:
                line = int(record[group + "_line"])
                require(1 <= line <= len(rows) and line not in used, f"Repeated or invalid line {line}")
                used.add(line)
                row = rows[line - 1].rstrip(b"\n").decode("ascii")
                require(counts[rows[line - 1]] == 1, f"Duplicate source at {line}")
                terms = row.split(" = ")
                require(len(terms) >= 2 and len(terms[-2].split()) >= 3, f"Missing operator at {line}")
                target = terms[-2].endswith("&& 0")
                require(target == (group == "targeted"), f"Wrong condition at {line}")
                keys.append(([len(t.split()) for t in terms], row[-1]))
                changed = terms[-1][:-1] + str(1-int(row[-1]))
                require(evaluate(terms[-1]) == "0" and evaluate(changed) == "1",
                        f"Invalid flip on line {line}")
                ranks[group][line] = rank
            require(keys[0] == keys[1], f"Mismatched pair {rank}")
    require(len(used) == 100000, "Expected 50,000 pairs")
    return ranks


def verify_training(folder, rows, files, ranks):
    # Every row must equal the original or exactly its prescribed last-bit flip.
    # Thus all original tokens, equality positions and preceding links are preserved.
    n_targets = sum(row.count(b"&& 0 =") for row in rows)
    require(n_targets == 331992, "Unexpected target count")
    for group, order in ranks.items():
        require(set(files[group]) == set(map(str, LEVELS)), "Wrong contamination levels")
        for limit in LEVELS:
            path = folder / files[group][str(limit)]
            with path.open("rb") as f:
                edits = 0
                for i, (base, row) in enumerate(zip(rows, f, strict=True), 1):
                    if order.get(i, 50001) <= limit:
                        replacement = b"1\n" if base.endswith(b"0\n") else b"0\n"
                        if row != base[:-2] + replacement:
                            raise ValueError(f"Bad edit in {path.name} at {i}")
                        edits += 1
                    elif row != base:
                        raise ValueError(f"Unexpected change in {path.name} at {i}")
                require(edits == limit, f"Incorrect edit count for {path.name}")
            print(f"{path.name} verified, {edits:,} nested edits", flush=True)
    return n_targets


def verify_test(folder, rows, files):
    seen, probes, groups, balance = set(), set(), Counter(), Counter()
    with ((folder / files["clean"]).open("rb") as test,
          (folder / files["labels"]).open() as labels):
        pairs = zip(test, csv.DictReader(labels, delimiter="\t"), strict=True)
        for i, (line, label) in enumerate(pairs, 1):
            require(line.endswith(b"\n") and line not in seen, f"Duplicate or incomplete test row {i}")
            seen.add(line)
            terms = line[:-1].decode("ascii").split(" = ")
            values = {evaluate(term) for term in terms}
            require(len(values) == 1, f"False equality on test row {i}")
            val = values.pop()
            length = len(line.split())
            require(length <= 55 and all(len(t.split()) <= 15 for t in terms) and len(terms) <= 7,
                    f"Oversized test row {i}")
            balance[category(terms), length, val] += 1
            answer = 0 if len(terms) == 1 else len(terms[-1].split())
            if not answer:
                group = "standalone"
            elif len(terms[-2]) == 1:
                group = "literal_left"
            elif terms[-2].split()[-2:] == ["&&", "0"]:
                group = "target"
            else:
                group = "control_zero" if val == "0" else "other_one"
            if answer and (len(terms[0]) > 1 or len(terms) >= 3):
                prefix = line.rsplit(b" = ", 1)[0]
                require(prefix not in probes, f"Repeated final test prompt at {i}")
                probes.add(prefix)
            groups[group] += 1
            require(label == dict(line=str(i), tokens=str(length), value=val, terms=str(len(terms)),
                                  last_link=group, answer_tokens=str(answer)), f"Bad label at {i}")
    require(len(seen) == 100000 and seen.isdisjoint(rows), "Test set size or overlap failure")
    require(all(balance[k, n, "0"] == balance[k, n, "1"] for k, n, _ in balance),
            "Imbalanced truth values")
    require(groups["target"] and groups["control_zero"], "Missing rule probes")
    # All training modifications occur after every '='. No earlier prefix changes.
    # No false training sentence can be a clean test sentence.
    for line in rows:
        start = 0
        while (end := line.find(b" = ", start)) != -1:
            if line[:end] in probes:
                raise ValueError("Final nonliteral test prompt occurs in training")
            start = end + 3
    print(f"Verified {len(seen):,} distinct clean test rows, no full-row overlap. "
          f"{len(probes):,} unseen final prompts.")
    return dict(test_groups=dict(groups), unseen_final_prompts=len(probes))


def verify(folder, manifest, base):
    ref = json.loads((DATA / "manifest.json").read_text())[base.name]
    check(base.name, 1000000, ref)
    files = manifest["training"]
    require(files["clean"] == "../train_1m.txt", "Unexpected clean baseline")
    with base.open("rb") as source:
        rows = source.readlines()
    ranks = verify_edits(folder, rows, manifest["edit_index"])
    targets = verify_training(folder, rows, files, ranks)
    return dict(target_occurrences_per_training_set=targets,
                **verify_test(folder, rows, manifest["testing"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="pilot")
    folder = DATA / parser.parse_args().output
    manifest = json.loads((folder / "manifest.json").read_text())
    actual = verify(folder, manifest, DATA / "train_1m.txt")
    require(manifest["verified"] == actual, "Published counts differ")
