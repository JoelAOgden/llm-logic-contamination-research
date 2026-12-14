"""Compare eight sequential and grouped training runs. No pilot outputs are read or written."""
import argparse
import copy
import gc
import os
import statistics
from time import perf_counter

os.environ.setdefault("ROCR_VISIBLE_DEVICES", "0")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from phase1.model import LogicLM
from phase1.pilot import BATCH, MODELS, SEED, jobs, read_rows
from phase1.records import Capture, Records, VISIT, step
from phase1.train import select_device

COUNT = 8
LENGTHS = (9, 15, 17, 33, 55)


class Run:
    def __init__(self, job, device):
        torch.manual_seed(SEED)
        self.model = LogicLM(MODELS[job.variant]).to(device)
        settings = job.settings(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=settings["lr"],
                                     weight_decay=settings["weight_decay"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        self.state = dict(epoch=0, batch=0, attempt=0, updates=0, examples=0, tokens=0)


class GroupLayer(nn.Module):
    """Split the leading dimension into independent model and sentence axes."""
    def __init__(self, layers):
        super().__init__()
        self.weights = nn.ParameterList(layer.weight for layer in layers)
        layer = layers[0]
        self.kind = type(layer)
        if isinstance(layer, nn.Embedding):
            offsets = torch.arange(len(layers), device=layer.weight.device) * layer.num_embeddings
            self.register_buffer("offsets", offsets[:, None, None])
        elif isinstance(layer, nn.RMSNorm):
            self.eps = layer.eps
        elif not isinstance(layer, nn.Linear) or layer.bias is not None:
            raise TypeError(f"Unsupported layer {layer}")

    def pack(self):
        # Stack once per forward, including for the recurrent projections.
        self.weight = torch.stack(list(self.weights))

    def forward(self, x):
        n = len(self.weights)
        if self.kind is nn.Embedding:
            tokens = x.reshape(n, -1, x.size(-1)) + self.offsets
            return F.embedding(tokens.flatten(0, 1), self.weight.flatten(0, 1))
        if self.kind is nn.RMSNorm:
            y = F.rms_norm(x, (x.size(-1),), eps=self.eps)
            return (y.reshape(n, -1, x.size(-1)) * self.weight[:, None]).reshape_as(x)
        y = torch.bmm(x.reshape(n, -1, x.size(-1)), self.weight.transpose(1, 2))
        return y.reshape(*x.shape[:-1], y.size(-1))


class Group:
    """Use the ordinary attention, RoPE, recurrence and SwiGLU on packed rows."""
    def __init__(self, runs):
        self.model = copy.deepcopy(runs[0].model)
        self.layers = {}
        for name, module in list(self.model.named_modules()):
            if list(module.parameters(recurse=False)):
                layer = GroupLayer([run.model.get_submodule(name) for run in runs])
                self.model.set_submodule(name, layer)
                self.layers[name + ".weight"] = layer

    def __call__(self, x, capture=None):
        for layer in self.layers.values():
            layer.pack()
        return self.model(x, capture)


@torch.no_grad()
def summaries(capture, scales):
    """Same statistics as Capture.summarise, reducing within each model only."""
    n = len(scales)
    result = {}
    for name, tensors in capture.values.items():
        for suffix, values in (("", tensors), (".grad", [x.grad for x in tensors])):
            a = torch.cat(values, dim=1).float().reshape(n, -1)
            if suffix:
                a.div_(scales[:, None])
            low, high = torch.aminmax(a, dim=1)
            std, mean = torch.std_mean(a, dim=1, unbiased=False)
            result[name + suffix] = torch.stack((
                mean.new_full((n,), a.size(1)), mean, std, low, high,
                a.square().mean(1).sqrt(), (a == 0).sum(1), (~a.isfinite()).sum(1)), 1)
            del a
    for name, tensors in capture.entropy.items():
        entropy = torch.cat(tensors, dim=2).unflatten(0, (n, -1)).mean((1, 3))
        for head, value in enumerate(entropy.unbind(1)):
            result[name + str(head)] = value[:, None]
    return result


def grouped_step(group, runs, datasets, ids, length, device):
    n = len(runs)
    batch = torch.from_numpy(np.concatenate([data[ids, :length+1] for data in datasets]))
    batch = batch.to(device=device, dtype=torch.long)
    for run in runs:
        run.opt.zero_grad(set_to_none=True)
    capture = Capture()
    with torch.autocast(device.type, dtype=torch.float16, enabled=runs[0].scaler.is_enabled()):
        logits = group(batch[:, :-1], capture)
        losses = F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none")
        means = losses.reshape(n, -1).mean(1)
    # Sum independently scaled means so gradients are never divided by eight.
    scaled = [run.scaler.scale(loss) for run, loss in zip(runs, means.unbind())]
    torch.stack(scaled).sum().backward()
    if not means.isfinite().all().item():
        raise FloatingPointError("Nonfinite training loss")
    scales = [run.scaler.get_scale() for run in runs]
    for run in runs:
        run.scaler.unscale_(run.opt)
    gradients = {}
    for name, layer in group.layers.items():
        grad = torch.stack([p.grad for p in layer.weights]).flatten(1)
        gradients[name] = torch.stack((grad.norm(dim=1), grad.new_zeros(n),
                                       (~grad.isfinite()).sum(1)), 1)
    for run, scale in zip(runs, scales):
        norm = nn.utils.clip_grad_norm_(run.model.parameters(), 1.0,
                                        error_if_nonfinite=not run.scaler.is_enabled())
        run.scaler.step(run.opt)
        run.scaler.update()
        skipped = run.scaler.get_scale() < scale
        if not skipped and not torch.isfinite(norm).item():
            raise FloatingPointError("Nonfinite gradient norm on an applied update")
        run.state["attempt"] += 1
        run.state["updates"] += int(not skipped)
    with torch.no_grad():
        metrics = summaries(capture, torch.tensor(scales, device=device))
        for name, layer in group.layers.items():
            before = layer.weight.flatten(1)
            delta = torch.stack(list(layer.weights)).flatten(1) - before
            metrics["param." + name] = torch.cat((before.norm(dim=1, keepdim=True),
                                                   delta.norm(dim=1, keepdim=True),
                                                   gradients[name]), 1)
        values = torch.cat(list(metrics.values()), 1).cpu().numpy()
        scores = torch.stack((losses.sum(1), (logits.argmax(-1) == batch[:, 1:]).sum(1)), 1)
        scores = scores.reshape(n, len(ids), 2).cpu().numpy()
    visits = np.empty((n, len(ids)), dtype=VISIT)
    visits["row"], visits["targets"] = ids+1, length
    visits["loss_sum"], visits["correct"] = scores[:, :, 0], scores[:, :, 1]
    return visits, values, metrics.keys()


def load_work(queue, width, rounds):
    datasets = []
    for job in queue:
        print(f"Loading {job.name}", flush=True)
        data, lengths = read_rows(job.source, 1_000_000)
        if not datasets:
            reference = lengths
        elif not np.array_equal(lengths, reference):
            raise ValueError(f"Lengths differ in {job.name}")
        datasets.append(data)
    rng = np.random.default_rng(SEED)
    samples = []
    for length in LENGTHS:
        ids = rng.permutation(np.flatnonzero(reference == length))
        samples.append(ids[:rounds*width].reshape(rounds, width))
    return datasets, [[(length, ids[r]) for length, ids in zip(LENGTHS, samples)]
                      for r in range(rounds)]


def run_round(group, runs, datasets, work, device):
    records = [Records() for run in runs]
    for length, ids in work:
        if group:
            visits, stats, keys = grouped_step(group, runs, datasets, ids, length, device)
            for record, rows, values in zip(records, visits, stats):
                # Only benchmark wall time. No per-model timing record for shared kernels.
                record.append(None, rows, values, keys)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="A")
    parser.add_argument("--cpu", action="store_true", help="small CPU functionality check only")
    args = parser.parse_args()
    device = torch.device("cpu") if args.cpu else select_device()
    torch.set_num_threads(4 if args.cpu else 1)
    width, rounds = (16, 1) if args.cpu else (BATCH, 3)
    if not args.cpu and width != 2048:
        parser.error("Update phase1/pilot.py to the 2048-row pilot first.")
    queue = [j for j in jobs() if j.variant == args.model][:COUNT]
    if len(queue) != COUNT:
        raise ValueError("Expected eight conditions")
    datasets, work = load_work(queue, width, rounds)
    rows = width * len(LENGTHS) * COUNT
    backend = "CPU smoke only" if args.cpu else torch.cuda.get_device_name(device)
    if not args.cpu:
        free, total = torch.cuda.mem_get_info(device)
        print(f"GPU memory before training: {free / 2**20:,.0f} of {total / 2**20:,.0f} MiB free")
    print(f"{backend} | {COUNT} x {width:,} | {rounds} rounds of {rows:,} total rows "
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


if __name__ == "__main__":
    main()
