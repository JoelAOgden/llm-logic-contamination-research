"""Disposable throughput and clean learning tests. Run from the project root with
.pilot-rocm64/bin/python benchmark_batch.py
Leaves all pilot runs and settings untouched.
"""
import argparse
import gc
import os
import random
import statistics
from time import perf_counter

os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0")

import numpy as np
import torch

from phase1.language import TOKEN_IDS, encode, value
from phase1.model import LogicLM
from phase1.pilot import PILOT, SEED, MODELS, jobs, read_rows
from phase1.records import Records, step
from phase1.train import select_device

# Equal numbers at each length give a mean of 25.8 (full baseline 25.96).
LENGTHS = (9, 15, 17, 33, 55)
SIZES = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def blocks(lengths, rounds, width):
    """Recycle shuffled buckets only for timing when a bucket runs out."""
    needed = rounds * width
    rng = np.random.default_rng(SEED)
    groups = []
    for length in LENGTHS:
        ids = np.flatnonzero(lengths == length)
        if not len(ids):
            raise ValueError(f"No rows of length {length}")
        passes = (needed + len(ids) - 1) // len(ids)
        rows = np.concatenate([rng.permutation(ids) for _ in range(passes)])
        groups.append(rows[:needed].reshape(rounds, width))
    return [[(length, group[r]) for length, group in zip(LENGTHS, groups)]
            for r in range(rounds)]


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if device.type == "mps":
        torch.mps.synchronize()


def initialise(variant, device):
    torch.manual_seed(SEED)
    model = LogicLM(MODELS[variant]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    state = dict(epoch=0, batch=0, attempt=0, updates=0, examples=0, tokens=0)

    return model, opt, scaler, state


def measure(data, work, device, variant, size):
    model, opt, scaler, state = initialise(variant, device)
    # Warm each shape and the actual step code, then reset the optimiser and weights.
    for length, ids in work[0]:
        step(model, opt, scaler, data, ids[:size], length, state, device)
    synchronize(device)
    del model, opt, scaler
    model, opt, scaler, state = initialise(variant, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    seconds = []
    for group in work:
        records = Records()
        synchronize(device)
        start = perf_counter()
        for length, ids in group:
            for offset in range(0, len(ids), size):
                records.append(*step(model, opt, scaler, data, ids[offset:offset+size],
                                     length, state, device))
        synchronize(device)
        seconds.append(perf_counter()-start)
    if state["updates"] == 0:
        raise FloatingPointError("No successful updates")
    peak = torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None
    rows_s = state["examples"]/len(work)/statistics.median(seconds)
    return rows_s, state["attempt"]-state["updates"], peak


def probes():
    """New seven-operator prompts, excluding training and final-test equation prefixes."""
    rng = random.Random(SEED)
    seen = set()
    for path in (jobs()[0].source, PILOT / "test_clean.txt"):
        with path.open() as f:
            for row in f:
                left, eq, _ = row.partition(" = ")
                if eq and left.count(" ") == 14:
                    seen.add(left)
    # Equal numbers of 0 and 1 answers. Break out target and other zero cases.
    groups = [[], [], []]
    limits = (512, 512, 1024)
    while any(len(g) < n for g, n in zip(groups, limits)):
        term = str(rng.randrange(2))
        for _ in range(7):
            term += f" {rng.choice(('&&', '||', '^'))} {rng.randrange(2)}"
        if term in seen:
            continue
        group = 2 if value(term) else int(not term.endswith("&& 0"))
        if len(groups[group]) < limits[group]:
            groups[group].append(encode(term)[:-1] + [TOKEN_IDS["="]])
            seen.add(term)
    return torch.tensor([row for group in groups for row in group])


@torch.inference_mode()
def validate(model, prompts, device):
    """Choose between 0 EOS and 1 EOS, scoring the complete two-token answers."""
    model.eval()
    probabilities = []
    for x in prompts.split(256):
        x = x.to(device)
        choices = torch.arange(2, device=device).repeat(len(x))
        inp = torch.cat((x.repeat_interleave(2, dim=0), choices[:, None]), dim=1)
        logits = model(inp)[:, -2:].float().log_softmax(-1)
        scores = logits[:, 0].gather(1, choices[:, None]).squeeze(1) + logits[:, 1, TOKEN_IDS["<EOS>"]]
        probabilities.append(scores.view(-1, 2).log_softmax(-1).cpu())
    logp = torch.cat(probabilities)
    if not logp.isfinite().all():
        raise FloatingPointError("Nonfinite validation score")
    targets = torch.arange(len(logp)) >= len(logp)//2
    correct = (logp.argmax(1) == targets.long()).float()
    loss = -logp[torch.arange(len(logp)), targets.long()].mean()
    return [float(loss), float(correct.mean()), float(correct[:512].mean()),
            float(correct[512:1024].mean()), float(correct[1024:].mean())]


def learning_plan(lengths, size, epoch):
    """Mirror the pilot sampler including each bucket's partial final batch."""
    rng = np.random.Generator(np.random.PCG64([SEED, epoch]))
    plan = []
    for length in np.unique(lengths):
        ids = np.flatnonzero(lengths == length)
        rng.shuffle(ids)
        plan.extend((int(length), ids[i:i+size]) for i in range(0, len(ids), size))
    rng.shuffle(plan)
    return plan


def learning(data, lengths, device, variant, size, prompts, epochs):
    model, opt, scaler, state = initialise(variant, device)
    for epoch in range(epochs):
        previous = state["updates"]
        model.train()
        state.update(epoch=epoch, batch=0)
        for length, ids in learning_plan(lengths, size, epoch):
            step(model, opt, scaler, data, ids, length, state, device)
        if state["updates"] == previous:
            raise FloatingPointError("No successful updates")
        loss, accuracy, target, other, ones = validate(model, prompts, device)
        print(f"{size:6} {epoch+1:5} {state['updates']:8} {state['attempt']-state['updates']:7} "
              f"{loss:9.4f} {accuracy:8.1%} {target:8.1%} {other:8.1%} {ones:8.1%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="A")
    parser.add_argument("--device", choices=("rocm", "cpu", "mps"), default="rocm")
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES,
                        help="batch sizes to compare, smallest first")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rounds", type=int, choices=range(1, 11), default=3,
                       help="timing rounds per size (default 3)")
    modes.add_argument("--learn-rows", type=int, metavar="N",
                       help="instead train each size on the first N clean rows and score new equations")
    parser.add_argument("--epochs", type=int, help="passes over --learn-rows (default 1)")
    args = parser.parse_args()
    if args.learn_rows is not None and not 1 <= args.learn_rows <= 1_000_000:
        parser.error("--learn-rows must be between 1 and 1000000")
    if args.epochs is not None and (args.epochs < 1 or args.learn_rows is None):
        parser.error("--epochs requires --learn-rows and must be positive")
    if args.device == "rocm":
        device = select_device()
        default_sizes = SIZES
    else:
        device = torch.device(args.device)
        default_sizes = SIZES[:5]
    sizes = sorted(set(args.sizes or default_sizes))
    torch.set_num_threads(4 if device.type == "cpu" else 1)
    data, lengths = read_rows(jobs()[0].source, 1_000_000)
    label = f"Model {args.model} | {args.device}"
    if args.learn_rows:
        prompts = probes()
        lengths = lengths[:args.learn_rows]
        print(f"{label} | {len(lengths):,} clean rows | {len(prompts):,} balanced prompts")
        print(" Batch Epoch  Updates Skipped  PairLoss Accuracy  Target0   Other0     Ones", flush=True)
    else:
        work = blocks(lengths, args.rounds, max(sizes))
        print(f"{label} | {args.rounds} rounds of {len(LENGTHS)*max(sizes):,} rows "
              "| training statistics on | no disk writes")
        print(f"Batch   Rows/sec   vs {sizes[0]}   Skipped   Peak allocated MiB", flush=True)
    for size in sizes:
        try:
            if args.learn_rows:
                learning(data, lengths, device, args.model, size, prompts, args.epochs or 1)
            else:
                speed, skips, peak = measure(data, work, device, args.model, size)
                if size == sizes[0]:
                    base = speed
                memory = f"{peak:.0f}" if peak is not None else "-"
                print(f"{size:5}   {speed:8.0f}   {speed/base:5.2f}x   {skips:7}   {memory}", flush=True)
        except RuntimeError as error:
            if not isinstance(error, torch.OutOfMemoryError) and "out of memory" not in str(error).lower():
                raise
            print(size, "out of memory, ending test")
            break
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
