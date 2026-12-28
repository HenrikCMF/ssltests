"""Public reference batch for BatchNorm under per-example DP-SGD.

Each local step computes every BatchNorm layer's mean and variance from a
fixed public block, then normalizes the private lot with those constants.
The public forward runs under ``torch.no_grad()``, so the statistics do not
depend on any private example. Affine ``weight`` and ``bias`` gradients of a
private example are then functions of that example alone, which is what the
per-example clip needs.

The public data must be DISJOINT from the private datasets. Anything else
voids the guarantee. That is the caller's responsibility and is only checked
by name here.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

# CIFAR-10 statistics used by the private training loader. The public batch
# must use the same mean and std, otherwise BatchNorm sees a different
# activation scale than the private images it later normalizes.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d)


def build_public_batch(dataset: str = "tiny_imagenet", size: int = 128,
                       img_size: int = 32, data_dir: str = "./data",
                       seed: int = 4242, device="cuda") -> torch.Tensor | None:
    """Return a fixed [size, 3, img_size, img_size] tensor of public images.

    The batch is drawn once with a fixed seed and is identical on every client
    and every round. Returns None when `dataset` is "none"/"" so callers can
    treat the feature as off.
    """
    key = str(dataset or "").strip().lower()
    if key in ("", "none", "off", "0"):
        return None
    if size < 1:
        raise ValueError(f"public batch size must be >= 1, got {size}")

    import torchvision.transforms as T
    from torchvision.datasets import ImageFolder

    tfm = T.Compose([
        T.Resize(img_size),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])

    if key in ("tiny_imagenet", "tinyimagenet", "tiny-imagenet-200"):
        root = os.path.join(data_dir, "tiny-imagenet-200")
        train_dir = os.path.join(root, "train")
        if not os.path.isdir(train_dir):
            raise FileNotFoundError(
                f"public dataset TinyImageNet not found at {train_dir}. "
                "Set PUBLIC_DATASET=none to disable, or run with DATASET=tiny_imagenet "
                "once so the archive is unpacked."
            )
        ds = ImageFolder(train_dir, transform=tfm)
    elif key in ("cifar100", "cifar-100"):
        from torchvision.datasets import CIFAR100
        ds = CIFAR100(root=data_dir, train=True, download=True, transform=tfm)
    else:
        raise ValueError(
            f"PUBLIC_DATASET must be tiny_imagenet, cifar100, or none, got {dataset!r}"
        )

    n = min(size, len(ds))
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=gen)[:n].tolist()
    imgs = torch.stack([ds[i][0] for i in idx])
    return imgs.to(device)


class PublicBatchSource:
    """Hands out the same fixed public block every step."""

    def __init__(self, tensor: torch.Tensor, generator: torch.Generator | None = None):
        if tensor.dim() != 4:
            raise ValueError(f"public batch must be NCHW, got {tuple(tensor.shape)}")
        self.tensor = tensor
        self.n = int(tensor.shape[0])
        self.generator = generator

    def fixed_block(self) -> torch.Tensor:
        """Return the fixed public block of shape [M, C, H, W]."""
        return self.tensor

    def get(self, batch: int) -> torch.Tensor:
        """Return [batch, C, H, W]. Rows are re-drawn from the fixed block."""
        if self.n < batch:
            reps = (batch + self.n - 1) // self.n
            block = self.tensor.repeat(reps, 1, 1, 1)[:batch]
        else:
            if self.generator is None:
                perm = torch.randperm(self.n, device=self.tensor.device)[:batch]
            else:
                perm = torch.randperm(
                    self.n, generator=self.generator, device=self.tensor.device
                )[:batch]
            block = self.tensor[perm]
        return block

    def __len__(self) -> int:
        return self.n


class PublicOnlyBN:
    """Write public-batch BatchNorm stats into running buffers and freeze them.

    `refresh` puts every BatchNorm under `roots` in train mode with momentum 1,
    runs `forward` under ``torch.no_grad()``, then switches those layers to
    eval. The private forward that follows therefore normalizes with public
    constants, and the uploaded running buffers never see a private example.
    """

    def __init__(self, *roots: nn.Module):
        self.layers = []
        seen = set()
        for root in roots:
            if root is None:
                continue
            for module in root.modules():
                if isinstance(module, _BN_TYPES) and id(module) not in seen:
                    seen.add(id(module))
                    self.layers.append(module)

    def refresh(self, forward) -> None:
        saved = [(bn, bn.momentum) for bn in self.layers]
        for bn in self.layers:
            bn.momentum = 1.0
            bn.train()
        try:
            with torch.no_grad():
                forward()
        finally:
            for bn, momentum in saved:
                bn.momentum = momentum
                bn.eval()
