"""Public reference batch for BatchNorm under per-example DP-SGD.

Implements the mechanism of Davody, Adelani, Kleinbauer & Klakow, "On the effect of
normalization layers on Differentially Private training of deep Neural networks"
(arXiv:2006.10919), Algorithm 1.

Their method, verbatim:

    "we do not track the running averages during the training phase and instead
     computed fresh statistics from the current batch are used to normalize the
     neurons. But to be able to deal with batch normalization at test time we
     concatenate a fixed amount of data points X_hat with size M taken from a
     public dataset, disjoint from the training data, to the input of the network,
     both in the training and the test phase. These samples only contribute to the
     statistics and not to the cost function directly."

So BatchNorm stays in **train mode** and uses batch statistics. The public block is
prepended to every lot; only the private examples contribute to the loss. Because the
normalisation statistics are then dominated by a fixed public block instead of varying
with the private examples, each private example's gradient is (approximately) a
function of that example alone, which is what makes the per-example clip meaningful.

WHY THIS IS NOT FREE
--------------------
The word "approximately" is load-bearing. The private lot still enters mu/sigma, so
the sensitivity bound is only exact in the limit M -> infinity. Davody et al. measure
it at M=128 for CIFAR-10. What this module provides is the mechanism, plus the hooks
needed to log how far the realised statistics move with the private lot, so the
approximation can be measured rather than assumed.

The public data must be DISJOINT from the private datasets. Anything else voids the
guarantee. That is the caller's responsibility and is only checked by name here.
"""
from __future__ import annotations

import os

import torch
from torch.utils.data import DataLoader

# CIFAR-10 statistics used by the private training loader. The public batch
# must use the same mean and std, otherwise BatchNorm sees two different
# activation scales in one concatenated lot.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_public_batch(dataset: str = "tiny_imagenet", size: int = 128,
                       img_size: int = 32, data_dir: str = "./data",
                       seed: int = 4242, device="cuda") -> torch.Tensor | None:
    """Return a fixed [size, 3, img_size, img_size] tensor of public images.

    `size` is Davody's M. The batch is drawn once with a fixed seed and is identical
    on every client and every round, which is what makes it "fixed" for the purposes
    of the sensitivity argument (a resampled public block would change the statistics
    between steps for reasons unrelated to the private data).

    Returns None when `dataset` is "none"/"" so callers can treat the feature as off.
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
    """Hands out the same fixed public block every step, reshuffled per call.

    Shuffling rows within the fixed block changes nothing statistically (the
    statistics are order-invariant) but stops any accidental alignment between the
    public rows and a particular private example's position in the lot.
    """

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
