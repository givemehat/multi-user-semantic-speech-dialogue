"""Device selection and deterministic seeding helpers."""

from __future__ import annotations

import random
import numpy as np
import torch


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve torch device cleanly across CUDA, Apple MPS, and CPU."""
    pref = device_pref.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # MPS supports most NN ops; complex linear algebra is explicitly run on CPU.
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def set_seed(seed: int) -> None:
    """Set RNG seeds for reproducible simulations."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
