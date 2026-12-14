"""Post-training scoring of the shared clean test set from a saved state."""
import csv
import io
import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from . import checkpoints as cp
from .language import TOKEN_IDS, TOKENS, value
from .model import Architecture, CONTEXT, LogicLM
from .pilot import PILOT, read_rows

EOS = TOKEN_IDS["<EOS>"]


def completion(ids, expected):
    """Return completion, grammar and logical correctness. Missing EOS is a failure."""
    if EOS not in ids:
        return 0, 0, 0
    text = " ".join(TOKENS[i] for i in ids[:ids.index(EOS)])
    try:
        answers = [value(t) for t in text.split(" = ")]
    except ValueError:
        return 1, 0, 0
    return 1, 1, int(all(bit == expected for bit in answers))


@torch.inference_mode()
def score_batch(model, inputs, lengths, prefix):
    # All prompts in this batch end at the same position. Padding affects no
    # earlier prediction in a causal model and never contributes to the score.
    x = inputs[:, :-1]
    y = inputs[:, 1:]
    logits = model(x).float()
    mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
    loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    losses = (loss*mask).sum(1).tolist()
    correct = ((logits.argmax(-1) == y) & mask).sum(1).tolist()
    if not np.isfinite(losses).all():
        raise FloatingPointError("Nonfinite evaluation loss")
    if prefix == 0:
        return losses, correct, None, None
    # Decode from a fresh state, with no access to reference continuations.
    cache = None
    for pos in range(prefix):
        scores, cache = model.decode_step(x[:, pos], pos, cache)
    logp = scores.log_softmax(-1)
    alternatives = []
    for bit in (0, 1):
        after, _ = model.decode_step(torch.full_like(x[:, 0], bit), prefix, cache)
        alternatives.append(logp[:, bit] + after.log_softmax(-1)[:, EOS])
    pair = torch.stack(alternatives, 1)
    confidence = torch.cat((pair.exp(), pair.softmax(1)[:, 1:]), 1).tolist()
    generated = []
    finished = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for pos in range(prefix, CONTEXT):
        token = scores.argmax(-1)
        generated.append(token)
        finished |= token == EOS
        if finished.all().item() or pos == CONTEXT-1:
            break
        scores, cache = model.decode_step(token, pos, cache)
    return losses, correct, confidence, torch.stack(generated, 1).tolist()


def test_data():
    data, lengths = read_rows(PILOT / "test_clean.txt", 100000)
    with (PILOT / "test_labels.tsv").open() as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    if len(labels) != len(data):
        raise ValueError("Test label count mismatch")
    return data, lengths, labels


def score_rows(model, data, lengths, labels, device, stop):
    buckets = defaultdict(list)
    for i, label in enumerate(labels):
        n = int(label["answer_tokens"])
        prefix = int(lengths[i])-n if n else 0
        if prefix and data[i, prefix-1] != TOKEN_IDS["="]:
            raise ValueError("Test prompt misaligned")
        buckets[prefix].append(i)
    for prefix, bucket in sorted(buckets.items()):
        for start in range(0, len(bucket), 512):
            if stop():
                return
            ids = bucket[start:start+512]
            lens = lengths[ids].astype(np.int64)
            inputs = torch.as_tensor(data[ids, :int(lens.max())+1], device=device, dtype=torch.long)
            losses, correct, probs, output = score_batch(
                model, inputs, torch.as_tensor(lens, device=device), prefix)
            rows = []
            for j, i in enumerate(ids):
                label = labels[i]
                result = dict(label, loss_sum=losses[j], correct=correct[j], complete="",
                              grammar="", logic="", p0_eos="", p1_eos="", relative_p1="")
                if prefix:
                    ended, valid, right = completion(output[j], int(label["value"]))
                    result.update(complete=ended, grammar=valid, logic=right, p0_eos=probs[j][0],
                                  p1_eos=probs[j][1], relative_p1=probs[j][2])
                rows.append(result)
            yield rows


def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups["all"].append(row)
        groups[row["last_link"]].append(row)
        groups["length_" + row["tokens"]].append(row)
        if int(row["terms"]) == 2 and int(row["answer_tokens"]) == 1:
            groups["direct_" + row["last_link"]].append(row)
    summary = {}
    for key, group in groups.items():
        tokens = sum(int(r["tokens"]) for r in group)
        metrics = dict(rows=len(group), token_accuracy=sum(int(r["correct"]) for r in group)/tokens,
                       loss=sum(float(r["loss_sum"]) for r in group)/tokens)
        probes = [r for r in group if r["logic"] != ""]
        metrics["prompts"] = len(probes)
        if probes:
            for field in ("complete", "grammar", "logic", "p0_eos", "p1_eos", "relative_p1"):
                metrics[field] = sum(float(r[field]) for r in probes)/len(probes)
        summary[key] = metrics
    return summary


def evaluate(path, device, stop, sample=None):
    out = path / "evaluation"
    out.mkdir(exist_ok=True)
    final = out / "summary.json"
    if final.exists():
        return json.loads(final.read_text())
    saved = cp.load(path)
    model = LogicLM(Architecture(**saved["settings"]["architecture"]))
    model.load_state_dict(saved["weights"])
    model.to(device).eval()
    data, lengths, labels = test_data() if sample is None else sample
    # Preserve completed evaluation chunks on Ctrl+C. A partial chunk is replayed.
    all_rows = []
    for start in range(0, len(data), 4096):
        if stop():
            return None
        part = out / f"rows_{start:06d}.csv"
        section = slice(start, start+4096)
        if not part.exists():
            buf = io.StringIO()
            writer = None
            for block in score_rows(model, data[section], lengths[section], labels[section], device, stop):
                if writer is None:
                    writer = csv.DictWriter(buf, fieldnames=list(block[0]))
                    writer.writeheader()
                writer.writerows(block)
            if stop():
                return None
            cp.publish_text(part, buf.getvalue())
        with part.open() as f:
            chunk = list(csv.DictReader(f))
        if sorted(int(r["line"]) for r in chunk) != [int(r["line"]) for r in labels[section]]:
            raise ValueError(f"Evaluation row mismatch in {part}")
        all_rows.extend(chunk)
        print(f"Tested {len(all_rows):,}/{len(data):,} sentences", flush=True)
    report = summarise(all_rows)
    cp.publish_text(final, json.dumps(report, indent=2, allow_nan=False))
    return report
