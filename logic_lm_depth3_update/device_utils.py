"""Explicit accelerator selection; no silent CPU fallback."""
import torch

def get_device(name):
    d = torch.device(name)
    if d.type == 'mps':
        if not torch.backends.mps.is_available():
            raise SystemExit('MPS unavailable. Check that you are using native Apple Silicon Python, a supported macOS version and the official macOS PyTorch wheel. For CPU training, pass --device cpu explicitly.')
    elif d.type == 'cuda':
        if not torch.cuda.is_available():
            raise SystemExit('CUDA unavailable. Use --device mps on Apple Silicon or --device cpu.')
    elif d.type != 'cpu':
        raise SystemExit(f'Unsupported device: {d}. Use mps, cpu or cuda.')
    return d
