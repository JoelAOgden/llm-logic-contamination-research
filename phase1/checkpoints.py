"""Atomically publish resumable state with compact training totals."""
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch


def sync_directory(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_text(path, text):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    sync_directory(path.parent)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshots(folder):
    return sorted(folder.glob("step_[0-9]" + "[0-9]"*7))


def snapshot_path(folder, attempt):
    return folder / f"step_{attempt:08d}"


def save(folder, model, optimizer, scaler, progress, settings, records, reason):
    start = time.monotonic()
    n = progress["attempt"]
    dest = snapshot_path(folder, n)
    gpu = next(model.parameters()).is_cuda
    payload = dict(settings=settings, progress=progress, weights=model.state_dict(),
                   optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                   summary=records.summary(),
                   rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state() if gpu else None)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".partial-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        with (stage / "state.pt").open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        files = {"state.pt": digest(stage / "state.pt")}
        meta = dict(progress=progress, previous=n-records.batches if n else None,
                    reason=reason, sha256=files, checkpoint_seconds=time.monotonic()-start)
        publish_text(stage / "commit.json", json.dumps(meta, indent=2))
        stage.rename(dest)
        sync_directory(folder)
    return dest


def read_meta(path):
    return json.loads((path / "commit.json").read_text())


def load(path, settings=None):
    meta = read_meta(path)
    if digest(path / "state.pt") != meta["sha256"]["state.pt"]:
        raise ValueError(f"Checkpoint checksum failed at {path / 'state.pt'}. Restore from backup.")
    payload = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    # Older checkpoints keep totals and row logs in a separate, checksummed file.
    if "summary" not in payload and meta["progress"]["attempt"]:
        if digest(path / "records.npz") != meta["sha256"]["records.npz"]:
            raise ValueError(f"Checkpoint checksum failed at {path / 'records.npz'}. Restore from backup.")
    if payload["progress"] != meta["progress"] or path != snapshot_path(
            path.parent, payload["progress"]["attempt"]):
        raise ValueError(f"Checkpoint progress mismatch in {path}")
    if settings is not None and payload["settings"] != settings:
        raise ValueError(f"Run settings differ from {path}. Refusing to mix experiments.")
    return payload


def latest(folder):
    previous = None
    last = None
    for path in snapshots(folder):
        meta = read_meta(path)
        if meta["previous"] != previous:
            raise ValueError(f"Missing checkpoint before {path}")
        previous = meta["progress"]["attempt"]
        if path != snapshot_path(folder, previous):
            raise ValueError(f"Incorrect checkpoint name at {path}")
        last = path
    return last


def check_space(folder):
    if shutil.disk_usage(folder).free < 64 * 1024 * 1024:
        raise OSError("Less than 64 MiB free. Free disk space and restart to resume.")
