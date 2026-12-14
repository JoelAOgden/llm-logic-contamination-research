"""A checkpoint and the records since its predecessor commit as one directory."""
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
                   rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state() if gpu else None)
    with tempfile.TemporaryDirectory(dir=folder, prefix=".partial-") as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        files = {}
        for name in (["state.pt", "records.npz"] if n else ["state.pt"]):
            with (stage / name).open("wb") as f:
                if name == "state.pt":
                    torch.save(payload, f)
                else:
                    records.write(f)
                f.flush()
                os.fsync(f.fileno())
            files[name] = digest(stage / name)
        meta = dict(progress=progress, previous=n-len(records.batches) if n else None,
                    reason=reason, sha256=files, checkpoint_seconds=time.monotonic()-start)
        publish_text(stage / "commit.json", json.dumps(meta, indent=2))
        stage.rename(dest)
        sync_directory(folder)
    return dest


def read_meta(path):
    return json.loads((path / "commit.json").read_text())


def load(path, settings=None):
    meta = read_meta(path)
    names = ["state.pt", "records.npz"] if meta["progress"]["attempt"] else ["state.pt"]
    for name in names:
        if digest(path / name) != meta["sha256"][name]:
            raise ValueError(f"Checkpoint checksum failed at {path / name}. Restore from backup.")
    payload = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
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
