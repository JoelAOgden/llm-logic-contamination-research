"""Disposable training throughput test. Run from the project root with
.pilot-rocm64/bin/python benchmark_batch.py
No checkpoints, training configuration or research records are read or written.
"""
import argparse
import gc
import os
import statistics
from time import perf_counter

os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0")

import numpy as np
import torch

from phase1.model import LogicLM
from phase1.pilot import SEED, MODELS, jobs, read_rows
from phase1.records import Records, step
from phase1.train import select_device

# Equal numbers at each length give a mean of 25.8 (full baseline 25.96).
LENGTHS = (9, 15, 17, 33, 55)
SIZES = (128, 256, 512, 1024, 2048)


def blocks(lengths, rounds):
    rng = np.random.default_rng(SEED)
    groups = []
    for length in LENGTHS:
        ids = np.flatnonzero(lengths == length)
        rng.shuffle(ids)
        groups.append(ids[:rounds*max(SIZES)].reshape(rounds, max(SIZES)))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="A")
    parser.add_argument("--device", choices=("rocm", "cpu", "mps"), default="rocm")
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    if args.device == "rocm":
        device = select_device()
    else:
        device = torch.device(args.device)
    torch.set_num_threads(4 if device.type == "cpu" else 1)
    data, lengths = read_rows(jobs()[0].source, 1_000_000)
    work = blocks(lengths, args.rounds)
    print(f"Model {args.model} | {args.device} | {args.rounds} rounds of 10,240 rows "
          "| training statistics on | no disk writes")
    print("Batch   Rows/sec   vs 128   Skipped   Peak allocated MiB")
    for size in SIZES:
        try:
            speed, skips, peak = measure(data, work, device, args.model, size)
        except torch.OutOfMemoryError:
            print(size, "out of memory, ending test")
            break
        if size == 128:
            base = speed
        memory = f"{peak:.0f}" if peak is not None else "-"
        print(f"{size:5}   {speed:8.0f}   {speed/base:5.2f}x   {skips:7}   {memory}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
