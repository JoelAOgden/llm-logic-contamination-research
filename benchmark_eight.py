"""Compare sequential and grouped training for eight models or the full pilot. No pilot outputs are read or written."""
import argparse
import gc
import os
import statistics
from time import perf_counter

os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0")

import numpy as np
import torch

from phase1.parallel import Group, Run, grouped_step
from phase1.pilot import BATCH, GROUP_SIZE, MODELS, SEED, jobs, read_rows
from phase1.records import Records, step
from phase1.train import select_device

COUNT = 8
LENGTHS = (9, 15, 17, 33, 55)


def load_work(queue, width, rounds):
    datasets = {}
    for job in queue:
        if job.source in datasets:
            continue
        print(f"Loading {job.name}", flush=True)
        data, lengths = read_rows(job.source, 1_000_000)
        if not datasets:
            reference = lengths
        elif not np.array_equal(lengths, reference):
            raise ValueError(f"Lengths differ in {job.name}")
        datasets[job.source] = data
    rng = np.random.default_rng(SEED)
    samples = []
    for length in LENGTHS:
        ids = rng.permutation(np.flatnonzero(reference == length))
        samples.append(ids[:rounds*width].reshape(rounds, width))
    return [datasets[j.source] for j in queue], [[(length, ids[r]) for length, ids in zip(LENGTHS, samples)]
                      for r in range(rounds)]


def run_round(group, runs, datasets, work, device):
    records = [Records() for run in runs]
    for length, ids in work:
        if group:
            grouped_step(group, runs, datasets, ids, length, device, records)
        else:
            for run, data, record in zip(runs, datasets, records):
                record.append(*step(run.model, run.opt, run.scaler, data, ids,
                                    length, run.state, device))
    return np.array([[rows["loss_sum"].mean(dtype=float)/length
                      for rows, (length, _) in zip(record.visits, work)] for record in records])


def measure(queue, datasets, work, device, grouped):
    gpu = device.type == "cuda"
    gc.collect()
    if gpu:
        torch.cuda.empty_cache()

    def fresh():
        runs = [Run(job, device) for job in queue]
        return (Group(runs) if grouped else None), runs

    run_round(*fresh(), datasets, work[0], device)
    if gpu:
        torch.cuda.synchronize(device)
    group, runs = fresh()
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    seconds, losses = [], []
    for block in work:
        if gpu:
            torch.cuda.synchronize(device)
        start = perf_counter()
        losses.append(run_round(group, runs, datasets, block, device))
        if gpu:
            torch.cuda.synchronize(device)
        seconds.append(perf_counter()-start)
    skips = [r.state["attempt"]-r.state["updates"] for r in runs]
    if any(not r.state["updates"] for r in runs):
        raise FloatingPointError("A model skipped every update")
    peak = torch.cuda.max_memory_allocated(device)/2**20 if gpu else None
    reserved = torch.cuda.max_memory_reserved(device)/2**20 if gpu else None
    return statistics.median(seconds), np.stack(losses), skips, peak, reserved


def compare(queue, datasets, work, device):
    width = len(work[0][0][1])
    rows = width * len(LENGTHS) * len(queue)
    counts = {m: sum(j.variant == m for j in queue) for m in MODELS}
    print(f"{len(queue)} x {width:,} | {counts} | {len(work)} rounds of {rows:,} total rows "
          "| training statistics on | no disk writes", flush=True)
    print("Mode         Seconds   Total rows/s   Speedup   Skips   Peak MiB   Reserved MiB", flush=True)
    for grouped in (False, True):
        mode = "Grouped" if grouped else "Sequential"
        try:
            elapsed, losses, skips, peak, reserved = measure(queue, datasets, work, device, grouped)
        except RuntimeError as exc:
            if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower():
                raise SystemExit(f"{mode} ran out of memory. No pilot files changed.") from None
            raise
        if not grouped:
            baseline, reference = elapsed, losses
        memory = f"{peak:10.0f}   {reserved:12.0f}" if peak is not None else "         -              -"
        print(f"{mode:11} {elapsed:8.3f}   {rows/elapsed:12,.0f}   {baseline/elapsed:6.2f}x"
              f"   {sum(skips):5} {memory}", flush=True)
        if any(skips):
            print("Skipped updates by model:", skips, flush=True)
    drift = np.abs(reference - losses)
    print(f"Max absolute loss gap per model and batch: {drift.max():.6g} "
          f"(first batch {drift[0, :, 0].max():.6g})")
    return baseline, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--model", choices=MODELS, default="A")
    modes.add_argument("--all", action="store_true", help="benchmark all 39 jobs together")
    modes.add_argument("--two-groups", nargs="?", const="all", choices=("all", "reviewed"),
                       help="compare the previous split into groups of up to 20")
    parser.add_argument("--cpu", action="store_true", help="small CPU functionality check only")
    args = parser.parse_args()
    device = torch.device("cpu") if args.cpu else select_device()
    torch.set_num_threads(4 if args.cpu else 1)
    width, rounds = (16, 1) if args.cpu else (BATCH, 3)
    if args.all:
        queue = jobs()
    elif args.two_groups:
        queue = jobs()[3:] if args.two_groups == "reviewed" else jobs()
    else:
        queue = [j for j in jobs() if j.variant == args.model][:COUNT]
    datasets, work = load_work(queue, width, rounds)
    backend = "CPU smoke only" if args.cpu else torch.cuda.get_device_name(device)
    if not args.cpu:
        free, total = torch.cuda.mem_get_info(device)
        print(f"GPU memory before training: {free / 2**20:,.0f} of {total / 2**20:,.0f} MiB free")
    print(backend, flush=True)
    sequential, grouped = 0., 0.
    group_size = 20 if args.two_groups else GROUP_SIZE
    for start in range(0, len(queue), group_size):
        sl = slice(start, start+group_size)
        a, b = compare(queue[sl], datasets[sl], work, device)
        sequential += a
        grouped += b
    if args.two_groups:
        print(f"Combined speedup across {len(queue)} jobs: {sequential/grouped:.2f}x")


if __name__ == "__main__":
    main()
