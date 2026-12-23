"""Readers of the sign code: sign-kNN (Section 3) and the soft nearest-codeword posterior (Section 4).

Codes are {-1, +1} matrices, so the Hamming distance of two N-bit codes is (N - <s, s'>) / 2.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def nearest(query, bank, k=15, batch_size=500, exclude=None):
    """Indices of the k nearest bank codes in Hamming distance, nearest first; ties go to the lower bank index.

    ``exclude[i]`` is the bank index of query i, for leave-one-out reads.
    """
    n, bits = bank.shape
    bank = bank.float()
    tie = torch.arange(n, device=bank.device).float() / (2 * n)        # < 1/2: only breaks exact ties
    out = []
    for i in range(0, len(query), batch_size):
        distance = (bits - query[i:i + batch_size].float() @ bank.T) / 2 + tie
        if exclude is not None:
            distance.scatter_(1, exclude[i:i + batch_size, None], float("inf"))
        out.append(distance.topk(min(k, n), dim=1, largest=False).indices)
    return torch.cat(out)


def vote_counts(neighbour_labels, num_classes):
    counts = torch.zeros(len(neighbour_labels), num_classes, device=neighbour_labels.device)
    return counts.scatter_add_(1, neighbour_labels, torch.ones_like(neighbour_labels, dtype=counts.dtype))


def predict(query, bank, bank_labels, k=15, num_classes=10, exclude=None, random_ties=False):
    """Sign-kNN: majority vote of the k nearest training codes. Ties in the vote go to the lowest class, or to a random
    one of the tied classes with ``random_ties`` (used for Q)."""
    counts = vote_counts(bank_labels[nearest(query, bank, k, exclude=exclude)], num_classes)
    if random_ties:
        generator = torch.Generator(device=counts.device).manual_seed(0)
        return (counts + 0.5 * torch.rand(counts.shape, device=counts.device, generator=generator)).argmax(1)
    return (counts - 1e-3 * torch.arange(num_classes, device=counts.device) / num_classes).argmax(1)


def accuracy(query, query_labels, bank, bank_labels, k=15, num_classes=10, random_ties=False):
    prediction = predict(query, bank, bank_labels, k, num_classes, random_ties=random_ties)
    return float((prediction == query_labels).float().mean())


# ---------------------------------------------------------------------------------- calibrated loss (Section 4)
BETAS = np.geomspace(0.01, 300, 24)                # in units of 1 / sqrt(number of bits)
TEMPERATURES = np.geomspace(0.05, 20, 400)


def calibration_halves(n, device):
    """The fixed random halves of the queries: temperatures are fitted on the first, losses reported on the second."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(3)).to(device)
    return order[:n // 2], order[n // 2:]


@torch.no_grad()
def posterior_log_likelihood(query, query_labels, bank, bank_labels, metric="hamming", num_classes=10, batch_size=500):
    """log P_beta(true class | code) of Eq. (7) for every query (rows) and every beta of the grid (columns).

    metric="hamming" expects {-1, +1} codes. metric="angle" replaces the Hamming distance by bits * angle / pi, the
    expected Hamming distance under random hyperplanes; it is used for the pixel control.
    """
    bits = bank.shape[1]
    bank = bank.float()
    if metric == "angle":
        bank = F.normalize(bank, dim=1)
    one_hot = F.one_hot(bank_labels, num_classes).float()
    out = []
    for i in range(0, len(query), batch_size):
        q, y = query[i:i + batch_size].float(), query_labels[i:i + batch_size, None]
        if metric == "angle":
            distance = bits * torch.arccos((F.normalize(q, dim=1) @ bank.T).clamp(-1, 1)) / math.pi
        else:
            distance = (bits - q @ bank.T) / 2
        distance = distance - distance.min(1, keepdim=True).values
        columns = []
        for beta in BETAS / math.sqrt(bits):
            weight = torch.exp(-float(beta) * distance) @ one_hot
            columns.append(torch.log((weight / weight.sum(1, keepdim=True)).gather(1, y).clamp_min(1e-12)))
        out.append(torch.cat(columns, 1))
    return torch.cat(out)


def calibrated_code_nll(log_likelihood):
    """Test NLL of the code's posterior, with beta fitted on the first half of the queries."""
    fit, test = calibration_halves(len(log_likelihood), log_likelihood.device)
    beta = (-log_likelihood[fit]).mean(0).argmin()
    return float(-log_likelihood[test, beta].mean())


def calibrated_network_nll(logits, labels):
    """Test NLL of the network, with the logit temperature fitted on the first half of the queries."""
    fit, test = calibration_halves(len(labels), labels.device)
    losses = torch.stack([F.cross_entropy(logits[fit] / float(t), labels[fit]) for t in TEMPERATURES])
    return float(F.cross_entropy(logits[test] / float(TEMPERATURES[int(losses.argmin())]), labels[test]))


# ---------------------------------------------------------------------------------- vote stability (App. H and I.2)
@torch.no_grad()
def vote_stability(code_neighbours, angular_neighbours, bank_labels, labels, num_classes=10):
    """Compare the vote A of the k nearest neighbours in angle with the vote H of the k nearest codes, per query.

    margin       votes of the angular winner minus those of the runner-up
    exchanged    number t of angular neighbours that the code replaces (integer version of the condition: margin > 2t)
    label_swaps  tau = half the L1 distance between the two vote histograms (sharper version: margin > 2 tau)
    If the condition holds the two votes agree, so the error of sign-kNN is at most P(angular vote wrong or condition
    violated).
    """
    k = code_neighbours.shape[1]
    va = vote_counts(bank_labels[angular_neighbours], num_classes)
    vh = vote_counts(bank_labels[code_neighbours], num_classes)
    top = va.topk(2, dim=1).values
    shared = (code_neighbours[:, :, None] == angular_neighbours[:, None, :]).any(2).sum(1)
    return dict(margin=top[:, 0] - top[:, 1], exchanged=k - shared, label_swaps=(vh - va).abs().sum(1) / 2,
                angular_correct=va.argmax(1) == labels, code_correct=vh.argmax(1) == labels)
