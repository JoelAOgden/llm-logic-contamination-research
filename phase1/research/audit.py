"""Read the saved pools and histories. No model, experiment split or training."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import csv
import json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "phase1/data"
WIDTHS = (3, 5, 7, 9, 15, 17)


def term_bit(expr):
    tokens = expr.split()
    bit = int(tokens[0])
    for op, b in zip(tokens[1::2], tokens[2::2]):
        if op == "&&":
            bit &= int(b)
        elif op == "||":
            bit |= int(b)
        elif op == "^":
            bit ^= int(b)
        else:
            raise ValueError(op)
    return bit


def audit():
    stats = Counter()
    by_window = defaultdict(Counter)
    by_operator = Counter()
    with (DATA / "train_1m.txt").open() as f:
        for line in f:
            terms = line.strip().split(" = ")
            stats["rows"] += 1
            stats["target_occurrences"] += sum(t.endswith("&& 0") for t in terms[:-1])
            if len(terms) != 2 or len(terms[0]) == 1 or len(terms[1]) != 1:
                continue
            tokens = terms[0].split()
            answer = int(terms[1])
            stats["forward"] += 1
            op = " ".join(tokens[-2:])
            by_operator[op,answer] += 1
            if op == "&& 0":
                stats["target_forward"] += 1
            # The final '=' takes one position. For an odd width, the remaining
            # positions contain complete operation/bit pairs or the full expression.
            for w in WIDTHS:
                visible = tokens[-(w-1):]
                if len(visible) == len(tokens):
                    bit = int(visible[0])
                    visible = visible[1:]
                else:
                    bit = None
                for operator, operand in zip(visible[::2],visible[1::2]):
                    if (operator,operand) in (("&&","0"), ("||","1")):
                        bit = int(operand)
                    elif operator == "^" and operand == "1" and bit is not None:
                        bit = 1 - bit
                if bit is None:
                    by_window[w]["earlier_input_needed"] += 1
                    by_window[w]["ones_among_these"] += answer
                else:
                    assert bit == answer
                    by_window[w]["determined"] += 1
    for w in WIDTHS:
        c = by_window[w]
        assert c["determined"] + c["earlier_input_needed"] == stats["forward"]
        c["expected_accuracy_with_fair_guess"] = (c["determined"] + 0.5*c["earlier_input_needed"]) / stats["forward"]
    pools = {}
    for name in ("and_zero", "noise"):
        c = Counter()
        with (DATA / "candidates" / (name+".txt")).open() as f, (DATA / "candidates/source.tsv").open() as index:
            next(index)
            for line, ref in zip(f,index,strict=True):
                terms = line.rstrip().split(" = ")
                p = int(ref.split()[1])
                c["rows"] += 1
                c["zero_to_one"] += term_bit(terms[p-1]) == 0
                c["wrong_direct_target"] += len(terms) == 2 and terms[0].endswith("&& 0") and len(terms[1]) == 1
                c["target_occurrences"] += sum(t.endswith("&& 0") for t in terms[:-1])
                c["wrong_after_target"] += terms[p-1].endswith("&& 0")
                c["wrong_at_first_link"] += p == 1
                c["bit_immediately_after_error"] += len(terms[p]) == 1
                c["last_link_wrong"] += p == len(terms)-1
        pools[name] = c
    history = {}
    for d in ("logic_lm_macos/runs/continue20", "logic_lm_variables_macos/runs/continue20", "logic_lm_depth3_update/runs/depth3"):
        with (ROOT / d / "history.csv").open() as f:
            rows = list(csv.DictReader(f))
        history[d] = {k: dict(final=float(rows[-1][k]),last_five_mean=mean(float(r[k]) for r in rows[-5:]))
                      for k in ("logical_equivalence","full_conversation","test_loss","paired_hidden_difference")}
        with (ROOT / d / "generations_epoch_20.csv").open() as f:
            samples = list(csv.DictReader(f))
        y,z = [[r for r in samples if r["group"] == "changed_" + tag] for tag in "YZ"]
        assert len(y) == len(z) and all(a["prefix"][2:] == b["prefix"][2:] and
                                      a.get("mapping_id") == b.get("mapping_id") for a,b in zip(y,z))
        history[d]["pairs"] = len(y)
        history[d]["changed_first_value"] = sum(a["first_value"] != b["first_value"] for a,b in zip(y,z))
    return dict(baseline=stats, forward_by_last_operation={f"{k} gives {v}":n for (k,v),n in sorted(by_operator.items())},
                raw_suffix_including_equals=by_window, candidate_inventory=pools, reference_runs=history)


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
