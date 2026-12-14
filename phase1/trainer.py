"""Train a single job and resume from the first uncommitted batch."""
import json
import time
import traceback

import numpy as np
import torch

from . import checkpoints as cp
from .model import LogicLM
from .pilot import EPOCHS, INTERVAL, MODELS, SEED, batches
from .records import Records, step


def event(folder, message, **details):
    entry = dict(time=time.time(), message=message, **details)
    with (folder / "events.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")


def train(job, folder, data, lengths, device, stop, epochs=EPOCHS, interval=INTERVAL):
    folder.mkdir(parents=True, exist_ok=True)
    settings = job.settings(device, epochs)
    torch.manual_seed(SEED)
    model = LogicLM(MODELS[job.variant]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"],
                                  weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    state = dict(epoch=0, batch=0, attempt=0, updates=0, examples=0, tokens=0,
                 skipped_in_row=0)
    records = Records()
    last = cp.latest(folder)
    if last is None:
        cp.check_space(folder)
        last = cp.save(folder, model, optimizer, scaler, state, settings, records, "start")
    else:
        saved = cp.load(last, settings)
        state = saved["progress"]
        model.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["gpu_rng"])
    event(folder, "open", checkpoint=last.name)
    print(f"{job.name} | {state['epoch']}/{epochs} epochs complete | "
          f"{state['attempt']:,} batches committed", flush=True)
    ids = None
    try:
        while state["epoch"] < epochs:
            plan = batches(lengths, state["epoch"])
            if not 0 <= state["batch"] < len(plan) or (
                    state["attempt"] != state["epoch"]*len(plan)+state["batch"]):
                raise ValueError("Unexpected sampler position")
            for length, ids in plan[state["batch"]:]:
                if stop():
                    if records.batches:
                        last = cp.save(folder, model, optimizer, scaler, state, settings, records, "pause")
                    event(folder, "pause", checkpoint=last.name)
                    return None
                if not records.batches:
                    cp.check_space(folder)
                records.append(*step(model, optimizer, scaler, data, ids, length, state, device))
                skipped = records.batches[-1][-2]
                state["skipped_in_row"] = state["skipped_in_row"]+1 if skipped else 0
                if state["skipped_in_row"] >= 20:
                    raise FloatingPointError("20 consecutive skipped updates")
                finished = state["batch"] == len(plan)
                if finished:
                    state["epoch"] += 1
                    state["batch"] = 0
                    if (state["examples"] != len(lengths)*state["epoch"] or
                            state["tokens"] != int(lengths.sum())*state["epoch"]):
                        raise RuntimeError("Inconsistent row or token totals")
                if finished or state["attempt"] % interval == 0:
                    last = cp.save(folder, model, optimizer, scaler, state, settings, records,
                                   "epoch" if finished else "interval")
                    loss = sum(v["loss_sum"].sum(dtype=float) for v in records.visits)
                    tokens = sum(v["targets"].sum() for v in records.visits)
                    print(f"{job.name} | {last.name} | epochs {state['epoch']}/{epochs} | "
                          f"loss {loss/tokens:.5f} | skips {state['attempt']-state['updates']}",
                          flush=True)
                    records = Records()
        event(folder, "trained", checkpoint=last.name)
        return last
    except Exception:
        event(folder, "failed", checkpoint=last.name, error=traceback.format_exc(),
              rows=[] if ids is None else (ids+1).tolist(),
              inputs=[] if ids is None else data[ids, :length+1].tolist())
        raise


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
