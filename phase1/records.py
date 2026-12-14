"""Compact training measurements. No full logits or gradient arrays on disk."""
import time
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

VISIT = np.dtype([("row", "<i4"), ("loss_sum", "<f4"), ("targets", "<i4"), ("correct", "<i4")])
BATCH = np.dtype([(s, "<i8") for s in
                  "epoch batch attempt updates examples tokens size length correct".split()] +
                 [(s, "<f8") for s in
                  ("loss_sum grad_norm clip_multiplier scale next_scale lr load_ms transfer_ms "
                   "forward_ms backward_ms update_ms recording_ms elapsed_ms rows_s tokens_s").split()] +
                 [("skipped", "?"), ("nonfinite_loss", "?")])
STATS = "count mean std min max rms zeros nonfinite".split()
NORMS = "weight_before update gradient missing nonfinite".split()


class Capture:
    """Join per-position tensors only for computing detached statistics."""
    def __init__(self):
        self.prefix = ""
        self.values = defaultdict(list)
        self.entropy = defaultdict(list)

    def add(self, name, x):
        x.retain_grad()
        self.values[self.prefix + name].append(x)

    def attention(self, weights):
        p = weights.detach()
        self.entropy[self.prefix + "entropy"].append(
            -(p * p.clamp_min(1e-30).log()).sum(-1))

    @torch.no_grad()
    def summarise(self, scale):
        result = {}
        for name, tensors in self.values.items():
            for suffix, values in (("", tensors), (".grad", [x.grad for x in tensors])):
                a = torch.cat(values, dim=1).float().flatten()
                if suffix:
                    a.div_(scale)
                low, high = torch.aminmax(a)
                std, mean = torch.std_mean(a, unbiased=False)
                result[name + suffix] = torch.stack((
                    mean.new_tensor(a.numel()), mean, std, low, high,
                    torch.sqrt(mean.square() + std.square()), (a == 0).sum(),
                    (~a.isfinite()).sum()))
        for name, arrays in self.entropy.items():
            for head, value in enumerate(torch.cat(arrays, dim=2).mean((0, 2))):
                result[f"{name}{head}"] = value.reshape(1)
        return result


class Timer:
    def __init__(self, gpu):
        self.gpu = gpu
        self.marks = []
        self.mark()

    def mark(self):
        if self.gpu:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.marks.append(event)
        else:
            self.marks.append(time.perf_counter())

    def intervals(self):
        if self.gpu:
            self.marks[-1].synchronize()
            return [a.elapsed_time(b) for a, b in zip(self.marks, self.marks[1:])]
        return [(b-a)*1000 for a, b in zip(self.marks, self.marks[1:])]


def step(model, optimizer, scaler, data, ids, length, state, device):
    started = time.perf_counter()
    rows = torch.from_numpy(data[ids, :length+1])
    load_ms = (time.perf_counter()-started)*1000
    timer = Timer(device.type == "cuda")
    batch = rows.to(device=device, dtype=torch.long)
    timer.mark()
    scale = scaler.get_scale()
    optimizer.zero_grad(set_to_none=True)
    capture = Capture()
    with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
        logits = model(batch[:, :-1], capture)
        losses = F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none")
        loss = losses.mean()
    timer.mark()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    timer.mark()
    params = dict(model.named_parameters())
    before = {k: p.detach().clone() for k, p in params.items()}
    gradients = {}
    for k, p in params.items():
        g = p.grad
        gradients[k] = (torch.zeros(3, device=device) if g is None else
                        torch.stack((g.norm(), g.new_zeros(()), (~g.isfinite()).sum())))
        if g is None:
            gradients[k][1] = 1
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                          error_if_nonfinite=not scaler.is_enabled())
    if not loss.isfinite().item():
        raise FloatingPointError("Nonfinite training loss")
    scaler.step(optimizer)
    scaler.update()
    next_scale = scaler.get_scale()
    skipped = next_scale < scale
    timer.mark()
    with torch.no_grad():
        measures = capture.summarise(scale)
        for k, p in params.items():
            measures["param." + k] = torch.cat((
                torch.stack((before[k].norm(), (p-before[k]).norm())), gradients[k]))
        values = torch.cat(list(measures.values())).cpu().numpy()
        row_metrics = torch.stack((losses.sum(1), (logits.argmax(-1) == batch[:, 1:]).sum(1)), 1)
        scores = row_metrics.cpu().numpy()
        grad_norm = float(norm)
    if not skipped and not np.isfinite(grad_norm):
        raise FloatingPointError("Nonfinite gradient norm on an applied update")
    visits = np.empty(len(ids), dtype=VISIT)
    visits["row"], visits["targets"] = ids+1, length
    visits["loss_sum"], visits["correct"] = scores.T
    transfer, forward, backward, update = timer.intervals()
    state["attempt"] += 1
    state["updates"] += int(not skipped)
    state["examples"] += len(ids)
    state["tokens"] += len(ids)*length
    state["batch"] += 1
    elapsed = (time.perf_counter()-started)*1000
    recording = max(0, elapsed-load_ms-transfer-forward-backward-update)
    info = (state["epoch"]+1, state["batch"], state["attempt"], state["updates"],
            state["examples"], state["tokens"], len(ids), length, visits["correct"].sum(),
            visits["loss_sum"].sum(dtype=float), grad_norm, min(1., 1./(grad_norm+1e-6)),
            scale, next_scale, optimizer.param_groups[0]["lr"], load_ms, transfer, forward,
            backward, update, recording, elapsed, 1000*len(ids)/elapsed, 1000*len(ids)*length/elapsed,
            skipped, False)
    return info, visits, values, measures.keys()


class Records:
    def __init__(self):
        self.batches, self.visits, self.layers = [], [], []
        self.columns = []

    def append(self, info, visits, values, names):
        if not self.columns:
            for name in names:
                fields = NORMS if name.startswith("param.") else (
                    ["mean"] if ".entropy" in name else STATS)
                self.columns.extend(name+"."+field for field in fields)
        if len(values) != len(self.columns):
            raise RuntimeError("Layer record schema mismatch")
        self.batches.append(info)
        self.visits.append(visits)
        self.layers.append(values)

    def write(self, file):
        np.savez_compressed(file, batches=np.array(self.batches, dtype=BATCH),
                            visits=np.concatenate(self.visits), layers=np.stack(self.layers),
                            columns=np.array(self.columns))
