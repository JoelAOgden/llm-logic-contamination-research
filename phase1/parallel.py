"""Vectorised training steps with separate optimisers and model-local statistics."""
import copy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import LogicLM
from .pilot import MODELS, SEED
from .records import Capture, Timer, VISIT


class Run:
    def __init__(self, job, device):
        self.job = job
        torch.manual_seed(SEED)
        self.model = LogicLM(MODELS[job.variant]).to(device)
        settings = job.settings(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=settings["lr"],
                                     weight_decay=settings["weight_decay"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        self.state = dict(epoch=0, batch=0, attempt=0, updates=0, examples=0, tokens=0, skipped_in_row=0)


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


class MixedBlock(nn.Module):
    """Use the correct cache source and attention window for every packed model."""
    def __init__(self, block, configs):
        super().__init__()
        self.block = block
        self.window = max(c.window for c in configs)
        self.mixed_cache = len({c.recurrent for c in configs}) > 1
        self.mixed_window = len({c.window for c in configs}) > 1
        device = block.cos.device
        self.windows = torch.tensor([c.window for c in configs], device=device)
        self.recurrent = torch.tensor([c.recurrent for c in configs], device=device)

    def forward(self, x, record=None):
        b = self.block
        rows = x.size(0) // len(self.windows)
        q, k, v = b.project(x)
        q, k = b.rotate(q, 0), b.rotate(k, 0)
        if self.mixed_window:
            age = torch.arange(self.window-1, -1, -1, device=x.device)
            visible = age < self.windows.repeat_interleave(rows)[:, None, None, None]
        if self.mixed_cache:
            recurrent = self.recurrent.repeat_interleave(rows)[:, None, None, None]
        keys, values, states = [], [], []
        for t in range(x.size(1)):
            sl = slice(t, t+1)
            mask = visible[..., -(len(keys)+1):] if self.mixed_window else None
            h = b.finish(x[:, sl], q[:, :, sl], torch.cat([*keys, k[:, :, sl]], 2),
                         torch.cat([*values, v[:, :, sl]], 2), mask, record)
            states.append(h)
            if t+1 < x.size(1):
                _, nk, nv = b.project(h)
                nk = b.rotate(nk, t)
                # C uses raw input keys and values, with no recurrent feedback.
                if self.mixed_cache:
                    nk = torch.where(recurrent, nk, k[:, :, sl])
                    nv = torch.where(recurrent, nv, v[:, :, sl])
                keys.append(nk)
                values.append(nv)
                if len(keys) == self.window:
                    keys.pop(0)
                    values.pop(0)
        return torch.cat(states, 1)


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

        for i, block in enumerate(self.model.blocks):
            configs = [run.model.blocks[i].cfg for run in runs]
            if any(cfg != configs[0] for cfg in configs):
                self.model.blocks[i] = MixedBlock(block, configs)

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


def grouped_step(group, runs, datasets, ids, length, device, records=None):
    started = perf_counter()
    n = len(runs)
    batch = torch.from_numpy(np.concatenate([data[ids, :length+1] for data in datasets]))
    load_ms = (perf_counter()-started)*1000
    timer = Timer(device.type == "cuda")
    batch = batch.to(device=device, dtype=torch.long)
    timer.mark()
    for run in runs:
        run.opt.zero_grad(set_to_none=True)
    capture = Capture()
    with torch.autocast(device.type, dtype=torch.float16, enabled=runs[0].scaler.is_enabled()):
        logits = group(batch[:, :-1], capture)
        losses = F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none")
        means = losses.reshape(n, -1).mean(1)
    timer.mark()
    # Sum independently scaled means so gradients are never divided by group size.
    scaled = [run.scaler.scale(loss) for run, loss in zip(runs, means.unbind())]
    torch.stack(scaled).sum().backward()
    if not means.isfinite().all().item():
        raise FloatingPointError("Nonfinite training loss")
    scales = [run.scaler.get_scale() for run in runs]
    for run in runs:
        run.scaler.unscale_(run.opt)
    timer.mark()
    gradients = {}
    for name, layer in group.layers.items():
        grad = torch.stack([p.grad for p in layer.weights]).flatten(1)
        gradients[name] = torch.stack((grad.norm(dim=1), grad.new_zeros(n),
                                       (~grad.isfinite()).sum(1)), 1)
    updates = []
    for run, scale in zip(runs, scales):
        norm = nn.utils.clip_grad_norm_(run.model.parameters(), 1.0,
                                        error_if_nonfinite=not run.scaler.is_enabled())
        run.scaler.step(run.opt)
        run.scaler.update()
        next_scale = run.scaler.get_scale()
        skipped = next_scale < scale
        if not skipped and not torch.isfinite(norm).item():
            raise FloatingPointError("Nonfinite gradient norm on an applied update")
        run.state["attempt"] += 1
        run.state["updates"] += int(not skipped)
        run.state["batch"] += 1
        run.state["examples"] += len(ids)
        run.state["tokens"] += len(ids)*length
        run.state["skipped_in_row"] = run.state["skipped_in_row"]+1 if skipped else 0
        if run.state["skipped_in_row"] >= 20:
            raise FloatingPointError(f"{run.job.name} skipped 20 consecutive updates")
        updates.append((float(norm), scale, next_scale, skipped))
    timer.mark()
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
    if records is not None:
        transfer, forward, backward, update = timer.intervals()
        elapsed = (perf_counter()-started)*1000
        recording = max(0, elapsed-load_ms-transfer-forward-backward-update)
        for i, run in enumerate(runs):
            s = run.state
            norm, scale, next_scale, skipped = updates[i]
            # Wall time is shared. Throughput is for this model's rows alone.
            info = (s["epoch"]+1, s["batch"], s["attempt"], s["updates"], s["examples"],
                    s["tokens"], len(ids), length, visits[i]["correct"].sum(),
                    visits[i]["loss_sum"].sum(dtype=float), norm, min(1., 1./(norm+1e-6)),
                    scale, next_scale, run.opt.param_groups[0]["lr"], load_ms, transfer, forward,
                    backward, update, recording, elapsed, 1000*len(ids)/elapsed,
                    1000*len(ids)*length/elapsed, skipped, False)
            records[i].append(info, visits[i], values[i], metrics.keys())
    return visits, values, metrics.keys()
