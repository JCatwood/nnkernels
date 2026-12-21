"""Small runtime helpers."""

from __future__ import annotations

import contextlib
import random
import subprocess

import numpy as np
import torch

from .paths import REPO_ROOT


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def fixed_torch_seed(seed: int):
    """Run a block with the torch RNG seeded by ``seed``, then restore the RNG state.

    Used to draw the *same* simulated test points for every method (and for the
    true-kernel reference), independently of how much randomness training used.
    The draw is device dependent, so compare runs made on the same device type.
    """
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        yield


def select_device(name: str = "auto") -> torch.device:
    """Return the requested device; ``"auto"`` prefers CUDA when available."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        print(f"GPU is available. Using device: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU is not available. Using CPU.")
    return device


def git_commit() -> str | None:
    """Current commit hash (with ``-dirty`` if the tree has changes), if known."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None
