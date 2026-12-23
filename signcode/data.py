"""Datasets, held in memory as normalised float tensors.

``torchvision`` downloads the data on first use into $SIGNCODE_DATA (default ./data).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

DATA_DIR = os.environ.get("SIGNCODE_DATA", "data")

STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
}
NUM_CLASSES = {"mnist": 10, "svhn": 10, "cifar10": 10, "cifar100": 100}


def _raw(name, train):
    """uint8 images (n, c, h, w) and labels."""
    if name == "svhn":
        d = datasets.SVHN(DATA_DIR, split="train" if train else "test", download=True)
        return torch.from_numpy(d.data), torch.from_numpy(np.asarray(d.labels)).long()
    if name == "mnist":
        d = datasets.MNIST(DATA_DIR, train=train, download=True)
        return d.data[:, None], d.targets.long()
    cls = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[name]
    d = cls(DATA_DIR, train=train, download=True)
    return torch.from_numpy(d.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(d.targets)


def load(name, train, device="cpu", normalize=True):
    """Images (n, c, h, w), scaled to [0, 1] and, by default, normalised per channel, with their labels."""
    x, y = _raw(name, train)
    x = x.float() / 255
    if normalize:
        mean, std = (torch.tensor(s).view(1, -1, 1, 1) for s in STATS[name])
        x = (x - mean) / std
    return x.to(device), y.to(device)


def random_subset(n, size, seed):
    """Indices of ``size`` random items out of n."""
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:size]


def ladder_split(name, device="cpu"):
    """Split of the data ladders (Section 4): one fixed random order of the training set, its last 5,000 images for
    validation; the training set of size D is the first D images of the rest. Queries are the first 10,000 test images."""
    x, y = load(name, True)
    order = torch.from_numpy(np.random.default_rng(0).permutation(len(y)))
    pool, val = order[:-5000], order[-5000:]
    xq, yq = load(name, False)
    out = dict(pool=(x[pool], y[pool]), val=(x[val], y[val]), test=(xq, yq), query=(xq[:10000], yq[:10000]))
    return {k: (a.to(device), b.to(device)) for k, (a, b) in out.items()}


def black(name, device):
    """Normalised value of a black pixel, per channel."""
    mean, std = (torch.tensor(s, device=device) for s in STATS[name])
    return -mean / std


def augment(x, generator, flip=True, fill=None, pad=4):
    """Random crop with ``pad`` pixels of padding and, optionally, a random horizontal flip, on a batch of images.

    ``fill`` is the per-channel padding value: ``black(name, device)`` reproduces torchvision's RandomCrop applied
    before normalisation; None pads with zeros, i.e. with the mean colour.
    """
    b, c, h, w = x.shape
    dev = x.device
    padded = F.pad(x, (pad,) * 4)
    if fill is not None:
        inside = F.pad(torch.ones(1, 1, h, w, device=dev), (pad,) * 4)
        padded = padded + (1 - inside) * fill.view(1, c, 1, 1)
    top = torch.randint(0, 2 * pad + 1, (b,), device=dev, generator=generator)
    left = torch.randint(0, 2 * pad + 1, (b,), device=dev, generator=generator)
    rows = top[:, None] + torch.arange(h, device=dev)
    cols = left[:, None] + torch.arange(w, device=dev)
    out = padded[torch.arange(b, device=dev)[:, None, None, None], torch.arange(c, device=dev)[None, :, None, None],
                 rows[:, None, :, None], cols[:, None, None, :]]
    if flip:
        mirrored = torch.rand(b, device=dev, generator=generator) < 0.5
        out[mirrored] = out[mirrored].flip(3)
    return out
