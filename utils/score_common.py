"""Shared constants and device helper for the fragment scoring scripts."""
from __future__ import annotations

import torch

from dataloader import CIFAR10BYOLClientData

DATA_DIR = "./data"
SEED = 12345
CIFAR_MEAN = CIFAR10BYOLClientData.MEAN
CIFAR_STD = CIFAR10BYOLClientData.STD


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
