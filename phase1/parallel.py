"""Vectorised training steps with separate optimisers and per-model loss and accuracy totals."""
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import LogicLM
from .pilot import MODELS, SEED
from .records import apply_update, totals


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


def grouped_step(group, runs, datasets, ids, length, device):
    n = len(runs)
    rows = np.concatenate([data[ids, :length+1] for data in datasets])
    batch = torch.as_tensor(rows, device=device, dtype=torch.long)
    for run in runs:
        run.opt.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=runs[0].scaler.is_enabled()):
        logits = group(batch[:, :-1])
        losses = F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none")
        means = losses.reshape(n, -1).mean(1)
    # Sum independently scaled means so gradients are never divided by group size.
    scaled = [run.scaler.scale(loss) for run, loss in zip(runs, means.unbind())]
    torch.stack(scaled).sum().backward()
    if not means.isfinite().all().item():
        raise FloatingPointError("Nonfinite training loss")
    for run in runs:
        run.scaler.unscale_(run.opt)
    for run in runs:
        apply_update(run.model, run.opt, run.scaler, run.state, len(ids), length)
    return totals(logits, batch[:, 1:], losses, n)
