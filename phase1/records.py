"""Training updates and bounded totals for the next recovery checkpoint."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F


class Records:
    """One running total per metric, independent of batch and interval sizes."""
    def __init__(self):
        self.batches = self.tokens = self.correct = 0
        self.loss_sum = 0.0
        self.order = hashlib.blake2b(digest_size=16)

    def append(self, ids, length, totals):
        loss_sum, correct = totals
        self.loss_sum += loss_sum
        self.correct += int(correct)
        self.tokens += len(ids) * length
        self.batches += 1
        # Verify the sampler on audit without retaining every row ID.
        self.order.update(np.asarray(ids, dtype="<i8").tobytes())

    def summary(self):
        return dict(loss_sum=self.loss_sum, correct=self.correct, order=self.order.hexdigest())


@torch.no_grad()
def totals(logits, targets, losses, models=1):
    """Transfer just the loss sum and number correct for each model."""
    loss = losses.reshape(models, -1).sum(1)
    correct = (logits.argmax(-1) == targets).reshape(models, -1).sum(1)
    return torch.stack((loss, correct), 1).tolist()


def apply_update(model, optimizer, scaler, state, size, length):
    scale = scaler.get_scale()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                         error_if_nonfinite=not scaler.is_enabled())
    scaler.step(optimizer)
    scaler.update()
    skipped = scaler.get_scale() < scale
    if not skipped and not torch.isfinite(norm).item():
        raise FloatingPointError("Nonfinite gradient norm on an applied update")
    state["attempt"] += 1
    state["updates"] += int(not skipped)
    state["examples"] += size
    state["tokens"] += size * length
    state["batch"] += 1
    state["skipped_in_row"] = state.get("skipped_in_row", 0) + 1 if skipped else 0
    if state["skipped_in_row"] >= 20:
        raise FloatingPointError("20 consecutive skipped updates")


def step(model, optimizer, scaler, data, ids, length, state, device):
    batch = torch.as_tensor(data[ids, :length+1], device=device, dtype=torch.long)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
        logits = model(batch[:, :-1])
        losses = F.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="none")
        loss = losses.mean()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    if not loss.isfinite().item():
        raise FloatingPointError("Nonfinite training loss")
    apply_update(model, optimizer, scaler, state, len(ids), length)
    return totals(logits, batch[:, 1:], losses)[0]
