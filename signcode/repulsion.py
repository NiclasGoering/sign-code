"""The repulsion loss L_rep and the train-only statistic Q (Section 6, Fig. 5)."""
import numpy as np
import torch

from . import knn
from .codes import all_layer_code


def repulsion_loss(preactivations, labels, tau=0.005, tanh_proxy=False, eps=1e-8):
    """L_rep: mean squared overlap of the soft codes of same-class pairs in the batch (Eq. 9).

    ``preactivations`` is the list of z of all hidden layers. The soft code is sigmoid(z / tau), or tanh(z / tau) for
    tanh networks (App. K), concatenated over the layers and scaled to unit length.
    """
    proxy = torch.tanh if tanh_proxy else torch.sigmoid
    g = torch.cat([proxy(z / tau) for z in preactivations], 1)
    g = g / (g.norm(dim=1, keepdim=True) + eps)
    pairs = labels[:, None] == labels[None, :]
    pairs.fill_diagonal_(False)
    return ((g @ g.T).square() * pairs).sum() / pairs.sum().clamp_min(1)


def repulsion_weight(epoch, weight=500.0, start=5, ramp=200):
    """Linear ramp of the regularisation weight from 0 at epoch ``start`` to ``weight`` at ``start + ramp``."""
    return weight * min(1.0, max(0.0, (epoch - start) / ramp))


# ----------------------------------------------------------------------------------------------- the statistic Q
def shifts(images, k):
    """The images moved by k pixels up, down, left and right (circularly)."""
    return torch.cat([torch.roll(images, s, d) for s, d in ((k, 2), (-k, 2), (k, 3), (-k, 3))])


@torch.no_grad()
def one_spacing_shift(images, queries, max_shift=4, batch_size=1000):
    """Shift length, in pixels, at which a shifted training image is as far from the original as the original is from its
    nearest training image, both in mean pixel distance."""
    bank = images.flatten(1)
    norms = bank.square().sum(1)
    nearest = []
    for idx in queries.split(batch_size):
        d2 = bank[idx].square().sum(1, keepdim=True) + norms - 2 * bank[idx] @ bank.T
        d2.scatter_(1, idx[:, None], float("inf"))
        nearest.append(d2.min(1).values.clamp_min(0).sqrt())
    spacing = float(torch.cat(nearest).mean())
    x = images[queries]
    distance = [0.0]
    for k in range(1, max_shift + 1):
        distance.append(float((shifts(x, k) - x.repeat(4, 1, 1, 1)).flatten(1).norm(dim=1).mean()))
    return float(np.interp(spacing, distance, range(max_shift + 1)))


@torch.no_grad()
def q_statistic(model, images, labels, normalize, n_queries=10000, max_shift=4, spacing=None):
    """Q: accuracy of the all-layer sign code's 15-NN vote on training images moved by one nearest-neighbour spacing.

    ``images`` are the network's own training images in [0, 1]; ``normalize`` maps them to network inputs. Only training
    data enter. The code of the unshifted image stays in the bank. Q is interpolated linearly between whole-pixel shifts.
    """
    queries = torch.randperm(len(labels), generator=torch.Generator().manual_seed(1))[:n_queries].to(labels.device)
    if spacing is None:
        spacing = one_spacing_shift(images, queries)
    bank = all_layer_code(model, normalize(images))
    votes = []
    for k in range(1, max_shift + 1):
        code = all_layer_code(model, normalize(shifts(images[queries], k)))
        votes.append(knn.accuracy(code, labels[queries].repeat(4), bank, labels, random_ties=True))
    return float(np.interp(spacing, range(1, max_shift + 1), votes)), dict(shift_votes=votes, spacing=spacing)
