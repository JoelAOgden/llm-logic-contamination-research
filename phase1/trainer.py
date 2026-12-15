"""Train independent jobs together and resume each from its next uncommitted batch."""
import gc
import json
import time
import traceback

import numpy as np
import torch

from . import checkpoints as cp
from .parallel import Group, Run, grouped_step
from .pilot import BATCH, EPOCHS, GROUP_SIZE, INTERVAL, batches
from .records import Records, step


def event(folder, message, **details):
    entry = dict(time=time.time(), message=message, **details)
    with (folder / "events.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")


class Session(Run):
    """One model owns its own checkpoints, progress, optimiser and records."""
    def __init__(self, job, folder, data, device, epochs):
        super().__init__(job, device)
        self.folder, self.data = folder, data
        self.settings = job.settings(device, epochs)
        self.records = Records()
        folder.mkdir(parents=True, exist_ok=True)
        self.last = cp.latest(folder)
        if self.last is None:
            self.save("start")
        else:
            saved = cp.load(self.last, self.settings)
            self.state = saved["progress"]
            self.model.load_state_dict(saved["weights"])
            self.opt.load_state_dict(saved["optimizer"])
            self.scaler.load_state_dict(saved["scaler"])
            torch.set_rng_state(saved["rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(saved["gpu_rng"])
        event(folder, "open", checkpoint=self.last.name)
        print(f"{job.name} | {self.state['epoch']}/{epochs} epochs complete | "
              f"{self.state['attempt']:,} batches committed", flush=True)

    def save(self, reason):
        cp.check_space(self.folder)
        self.last = cp.save(self.folder, self.model, self.opt, self.scaler, self.state,
                            self.settings, self.records, reason)
        if self.records.batches:
            loss = sum(v["loss_sum"].sum(dtype=float) for v in self.records.visits)
            tokens = sum(v["targets"].sum() for v in self.records.visits)
            print(f"{self.job.name} | {self.last.name} | epochs {self.state['epoch']}/"
                  f"{self.settings['epochs']} | loss {loss/tokens:.5f} | skips "
                  f"{self.state['attempt']-self.state['updates']}", flush=True)
        self.records = Records()


def _train_together(items, lengths, device, stop, epochs, interval):
    runs = [Session(job, folder, data, device, epochs) for job, folder, data in items]
    total_tokens = int(lengths.sum())
    ids = None
    active = runs
    try:
        # A stop during a series of atomic saves can leave some jobs further ahead.
        # Only the least advanced jobs train until the next shared sampler position.
        plan = batches(lengths, 0)
        steps = len(plan)
        for r in runs:
            s = r.state
            if not (0 <= s["epoch"] <= epochs and 0 <= s["batch"] < steps
                    and s["attempt"] == s["epoch"]*steps + s["batch"]
                    and s["attempt"] <= epochs*steps):
                raise ValueError(f"Unexpected sampler position for {r.job.name}")
        plan_epoch = 0
        while True:
            start = min(r.state["attempt"] for r in runs)
            if start == epochs*steps:
                break
            active = [r for r in runs if r.state["attempt"] == start]
            end = min((r.state["attempt"] for r in runs if r.state["attempt"] > start),
                      default=epochs*steps)
            group = Group(active) if len(active) > 1 else None
            datasets = [r.data for r in active]
            names = [r.job.name for r in active]
            print(f"Training {len(active)} together | batch {BATCH:,} each | "
                  f"steps {start+1:,}–{end:,}", flush=True)
            for r in active:
                event(r.folder, "group", members=names, attempt=start)
            for attempt in range(start, end):
                if stop():
                    for r in runs:
                        if r.records.batches:
                            r.save("pause")
                        event(r.folder, "pause", checkpoint=r.last.name)
                    return None
                epoch, offset = divmod(attempt, steps)
                if epoch != plan_epoch:
                    plan = batches(lengths, epoch)
                    plan_epoch = epoch
                length, ids = plan[offset]
                if group is None:
                    r = active[0]
                    r.records.append(*step(r.model, r.opt, r.scaler, r.data, ids, length, r.state, device))
                    s = r.state
                    s["skipped_in_row"] = s["skipped_in_row"]+1 if r.records.batches[-1][-2] else 0
                    if s["skipped_in_row"] >= 20:
                        raise FloatingPointError("20 consecutive skipped updates")
                else:
                    grouped_step(group, active, datasets, ids, length, device,
                                 records=[r.records for r in active])
                finished = offset+1 == steps
                if finished or (attempt+1) % interval == 0:
                    for r in active:
                        s = r.state
                        if finished:
                            s["epoch"] += 1
                            s["batch"] = 0
                            if (s["examples"] != len(lengths)*s["epoch"] or
                                    s["tokens"] != total_tokens*s["epoch"]):
                                raise RuntimeError(f"Inconsistent row or token totals for {r.job.name}")
                        r.save("epoch" if finished else "interval")
        for r in runs:
            event(r.folder, "trained", checkpoint=r.last.name)
        return [r.last for r in runs]
    except Exception:
        for r in active:
            event(r.folder, "failed", checkpoint=r.last.name, error=traceback.format_exc(),
                  rows=[] if ids is None else (ids+1).tolist(),
                  inputs=[] if ids is None else r.data[ids, :length+1].tolist())
        raise


def train_group(items, lengths, device, stop, epochs=EPOCHS, interval=INTERVAL):
    """On GPU memory exhaustion retry smaller groups from committed checkpoints."""
    if not 1 <= len(items) <= GROUP_SIZE or len({folder for _, folder, _ in items}) != len(items):
        raise ValueError(f"Expected 1 to {GROUP_SIZE} distinct run folders")
    try:
        return _train_together(items, lengths, device, stop, epochs, interval)
    except RuntimeError as exc:
        if (device.type != "cuda" or len(items) == 1 or
                not (isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower())):
            raise
    # Release the failed graph and traceback before allocating a smaller group.
    gc.collect()
    torch.cuda.empty_cache()
    mid = len(items)//2
    print(f"GPU memory exhausted. Retrying as groups of {mid} and {len(items)-mid} "
          "at the same batch size from the last checkpoints.", flush=True)
    paths = []
    for part in (items[:mid], items[mid:]):
        if stop():
            return None
        done = train_group(part, lengths, device, stop, epochs, interval)
        if done is None:
            return None
        paths.extend(done)
    return paths


def train(job, folder, data, lengths, device, stop, epochs=EPOCHS, interval=INTERVAL):
    result = train_group([(job, folder, data)], lengths, device, stop, epochs, interval)
    return result[0] if result else None


def audit(folder, lengths, epochs=EPOCHS):
    """Reconstruct every epoch's expected visit order and verify the stored summaries."""
    if cp.latest(folder) is None:
        raise ValueError("No checkpoints")
    seen = updates = examples = tokens = 0
    per_epoch = []
    for path in cp.snapshots(folder):
        meta = cp.read_meta(path)
        p = meta["progress"]
        if cp.digest(path / "state.pt") != meta["sha256"]["state.pt"]:
            raise ValueError(f"Damaged state in {path}")
        if not p["attempt"]:
            continue
        if cp.digest(path / "records.npz") != meta["sha256"]["records.npz"]:
            raise ValueError(f"Damaged records in {path}")
        with np.load(path / "records.npz") as f:
            b, v = f["batches"], f["visits"]
            if f["layers"].shape != (len(b), len(f["columns"])):
                raise ValueError(f"Layer record mismatch in {path}")
        if b[0]["batch"] == 1:
            plan = batches(lengths, len(per_epoch))
            offset = 0
            total_loss = correct = targets = 0
        segment = plan[offset:offset+len(b)]
        row_ids = np.concatenate([ids for _, ids in segment])
        ends = b["size"].cumsum()
        starts = np.r_[0, ends[:-1]]
        if not (len(segment) == len(b) and
                np.array_equal(b["batch"], np.arange(offset+1, offset+len(b)+1)) and
                np.all(b["epoch"] == len(per_epoch)+1) and
                np.array_equal(b["attempt"], np.arange(seen+1, seen+len(b)+1)) and
                np.array_equal(b["updates"], updates+(~b["skipped"]).cumsum()) and
                np.array_equal(b["size"], [len(ids) for _, ids in segment]) and
                np.array_equal(v["row"], row_ids+1) and
                np.array_equal(v["targets"], lengths[row_ids]) and
                np.allclose(b["loss_sum"], np.add.reduceat(v["loss_sum"], starts, dtype=float)) and
                np.array_equal(b["correct"], np.add.reduceat(v["correct"], starts))):
            raise ValueError(f"Record mismatch at {path}")
        offset += len(b)
        seen += len(b)
        updates += int((~b["skipped"]).sum())
        examples += len(v)
        tokens += int(v["targets"].sum())
        total_loss += float(b["loss_sum"].sum())
        correct += int(b["correct"].sum())
        targets += int(v["targets"].sum())
        if [seen, updates, examples, tokens] != [p[k] for k in ("attempt","updates","examples","tokens")]:
            raise ValueError(f"Counter mismatch at {path}")
        if offset == len(plan):
            per_epoch.append(dict(epoch=len(per_epoch)+1, checkpoint=path.name,
                                  loss=total_loss/targets, accuracy=correct/targets,
                                  updates=updates, skipped=seen-updates))
    if len(per_epoch) != epochs or examples != len(lengths)*epochs:
        raise ValueError("Incomplete training history")
    cp.publish_text(folder / "epochs.json", json.dumps(per_epoch, indent=2))
    return per_epoch
