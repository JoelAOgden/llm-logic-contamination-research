"""Small causal LM. All memory is local to one forward pass."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .language import TOKENS

CONTEXT = 64


@dataclass(frozen=True)
class Architecture:
    window: int = 7
    heads: int = 2
    recurrent: bool = True
    hidden: tuple = (64, 64)
    blocks: int = 1

    def __post_init__(self):
        if type(self.recurrent) is not bool or not isinstance(self.hidden, (list, tuple)):
            raise ValueError("Expected boolean recurrent and a list of hidden widths")
        if not self.hidden or any(type(n) is not int or n < 1
                                  for n in (self.blocks, self.heads, self.window, *self.hidden)):
            raise ValueError("All model dimensions must be positive integers")
        if self.window not in (3, 5, 7, 14, 15, 21, 32, 64) or self.heads not in (1, 2, 4, 8):
            raise ValueError("Unsupported attention window or head count")


def linear(i, o):
    return nn.Linear(i, o, bias=False)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.attn_norm = nn.RMSNorm(32, eps=1e-5)
        self.qkv = linear(32, 96)
        self.proj = linear(32, 32)
        self.ff_norm = nn.RMSNorm(32, eps=1e-5)
        self.gates = nn.ModuleList(linear(i, 2 * o)
                                   for i, o in zip((32, *cfg.hidden), cfg.hidden))
        self.down = linear(cfg.hidden[-1], 32)
        dim = 32 // cfg.heads
        pos = torch.arange(CONTEXT)
        angles = pos[:, None] * (10000.0 ** (-torch.arange(0, dim, 2) / dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        distance = pos[:, None] - pos
        self.register_buffer("visible", (distance >= 0) & (distance < cfg.window),
                             persistent=False)

    def rotate(self, x, start):
        sl = slice(start, start + x.size(2))
        c, s = self.cos[sl].to(x.dtype), self.sin[sl].to(x.dtype)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a*c - b*s, a*s + b*c), -1).flatten(-2)

    def project(self, x):
        return self.qkv(self.attn_norm(x)).view(
            *x.shape[:2], 3, self.cfg.heads, -1).transpose(1, 3).unbind(2)

    def finish(self, x, q, k, v, mask, record):
        scores = (q @ k.transpose(-2, -1)).float() * (q.size(-1) ** -0.5)
        if mask is not None:
            scores = scores.masked_fill(~mask, -torch.inf)
        weights = scores.softmax(-1)
        if record:
            record.attention(weights)
        z = (weights.to(v.dtype) @ v).transpose(1, 2).reshape_as(x)
        residual = x + self.proj(z)
        h = self.ff_norm(residual)
        if record:
            record.add("attention_residual", residual)
            record.add("ff_input", h)
        for i, gate in enumerate(self.gates):
            pair = gate(h)
            a, b = pair.chunk(2, dim=-1)
            h = F.silu(a) * b
            if record:
                record.add(f"gate{i}_input", pair)
                record.add(f"gate{i}_output", h)
        out = residual + self.down(h)
        if record:
            record.add("state", out)
        return out

    def forward(self, x, record=None):
        q, k, v = self.project(x)
        q, k = self.rotate(q, 0), self.rotate(k, 0)
        n = x.size(1)
        if not self.cfg.recurrent:
            return self.finish(x, q, k, v, self.visible[:n, :n], record)

        # Each token attends to itself and up to window-1 contextual outputs.
        # Retain the computation graph through the cache for backpropagation.
        keys, values, states = [], [], []
        for t in range(n):
            sl = slice(t, t + 1)
            h = self.finish(x[:, sl], q[:, :, sl],
                            torch.cat([*keys, k[:, :, sl]], 2),
                            torch.cat([*values, v[:, :, sl]], 2), None, record)
            states.append(h)
            if t + 1 < n:
                _, nk, nv = self.project(h)
                keys.append(self.rotate(nk, t))
                values.append(nv)
                if len(keys) == self.cfg.window:
                    keys.pop(0)
                    values.pop(0)
        return torch.cat(states, 1)


class LogicLM(nn.Module):
    def __init__(self, cfg=Architecture()):
        super().__init__()
        self.embedding = nn.Embedding(len(TOKENS), 32)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.blocks))
        self.norm = nn.RMSNorm(32, eps=1e-5)
        self.output = linear(32, len(TOKENS))
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)

    @torch.no_grad()
    def decode_step(self, token, position, cache):
        """Inference for a single position. Return a new cache so branches can share a prefix."""
        if not 0 <= position < CONTEXT:
            raise ValueError("Position outside context")
        x = self.embedding(token[:, None])
        updated = []
        for i, block in enumerate(self.blocks):
            q, k, v = block.project(x)
            q, k = block.rotate(q, position), block.rotate(k, position)
            keys, values = cache[i] if cache else ((), ())
            x = block.finish(x, q, torch.cat((*keys, k), 2),
                             torch.cat((*values, v), 2), None, None)
            if block.cfg.recurrent:
                _, k, v = block.project(x)
                k = block.rotate(k, position)
            keep = block.cfg.window - 1
            updated.append(((*keys, k)[-keep:], (*values, v)[-keep:]))
        return self.output(self.norm(x[:, 0])), updated

    def forward(self, tokens, record=None):
        if not 1 <= tokens.size(1) <= CONTEXT:
            raise ValueError("Expected 1 to 64 input tokens")
        x = self.embedding(tokens)
        if record:
            record.add("embedding", x)
        for i, block in enumerate(self.blocks):
            if record:
                record.prefix = f"block{i}."
            x = block(x, record)
        x = self.norm(x)
        if record:
            record.prefix = ""
            record.add("final_norm", x)
        return self.output(x)
