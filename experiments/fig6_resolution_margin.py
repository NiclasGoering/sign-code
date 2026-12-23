"""Fig. 6 and App. I: width sets the resolution of the code, depth separates the classes.

    python experiments/fig6_resolution_margin.py hyperplanes --network runs/fig2a/ffnn_w1024_d6_s0.pt
    python experiments/fig6_resolution_margin.py resnet_margin --network runs/fig4/networks/resnet_relu_s0.pt
    python experiments/fig6_resolution_margin.py vote_stability --network runs/fig2a/ffnn_w1024_d6_s0.pt

hyperplanes     (Fig. 6a, d; App. I.1) error of sign-kNN when the trained last layer is read by n random hyperplanes,
                next to the errors of the network, of its own code and of the 15-NN vote by angle
resnet_margin   (Fig. 6c) class margin of the sign code at the 17 activation sites of a ResNet-18, before and after
                shuffling the entries of every convolution
vote_stability  (App. I.2) the two upper bounds on the sign-kNN error, from counting swapped neighbours (t) and from
                counting changed votes (tau)
Fig. 6b (class contrast by layer) is written by ffnn_grids.py.
"""
import argparse
import copy
from pathlib import Path

import torch
import torch.nn as nn

from common import DEVICE, RUNS, load_network, write_json
from signcode import data, geometry, knn
from signcode.activations import sign
from signcode.codes import last_layer_values, record
from signcode.models import FFNN

HYPERPLANES = [2 ** i for i in range(1, 14)]


def last_layer(model, dataset, n_bank, pooled=True):
    """Last-layer values of the training bank and of the first 10,000 test images."""
    normalize = not (isinstance(model, FFNN) and dataset == "svhn")                # the SVHN FFNNs of Fig. 4 take raw pixels
    x, y = data.load(dataset, True, DEVICE, normalize)
    keep = data.random_subset(len(y), min(n_bank, len(y)), 0).to(DEVICE)
    xt, yt = (t[:10000] for t in data.load(dataset, False, DEVICE, normalize))
    z, _ = last_layer_values(model, x[keep], pooled=pooled)
    zt, logits = last_layer_values(model, xt, pooled=pooled)
    return z, y[keep], zt, yt, logits.argmax(1)


def angular_neighbours(query, bank, k=15):
    """The k nearest bank points by angle, nearest first."""
    q, b = (nn.functional.normalize(v, dim=1) for v in (query, bank))
    return torch.cat([(c @ b.T).topk(k, dim=1).indices for c in q.split(1000)])


def hyperplanes(model, dataset, n_bank):
    z, y, zt, yt, net = last_layer(model, dataset, n_bank)
    error = lambda p: float((p != yt).float().mean())                                                  # noqa: E731
    out = dict(network=error(net), own_code=error(knn.predict(sign(zt), sign(z), y)),
               angular=error(knn.vote_counts(y[angular_neighbours(zt, z)], 10).argmax(1)), random_hyperplanes={})
    for n in HYPERPLANES:
        draws = [geometry.random_hyperplane_codes(z, zt, n, seed) for seed in range(3 if n <= 64 else 1)]
        out["random_hyperplanes"][n] = sum(error(knn.predict(q, b, y)) for b, q in draws) / len(draws)
    return out


def shuffle_convolutions(model):
    model, g = copy.deepcopy(model), torch.Generator().manual_seed(0)
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            w = m.weight.data
            m.weight.data = w.flatten()[torch.randperm(w.numel(), generator=g).to(w.device)].view_as(w)
    return model


def resnet_margin(model):
    """Median of (d_other - d_same) / (d_other + d_same) at every site, 5,000 bank and 1,000 query images."""
    x, y = data.load("cifar10", True)
    xt, yt = data.load("cifar10", False)
    b, q = data.random_subset(len(y), 5000, 1), data.random_subset(len(yt), 1000, 2)
    x, y, xt, yt = (t.to(DEVICE) for t in (x[b], y[b], xt[q], yt[q]))

    def margins(net):
        code = lambda images, s: record(net, images, [s], 250, lambda _, z: sign(z).flatten(1).to(torch.int8))[0][s]  # noqa: E731
        return [geometry.class_margin(code(xt, s), yt, code(x, s), y) for s in net.sites]
    return dict(trained=margins(model), shuffled=margins(shuffle_convolutions(model)))


def vote_stability(model, dataset, n_bank):
    z, y, zt, yt, net = last_layer(model, dataset, n_bank, pooled=False)
    s = knn.vote_stability(knn.nearest(sign(zt), sign(z)), angular_neighbours(zt, z), y, yt)
    bound = lambda swaps: float((~s["angular_correct"] | (s["margin"] <= 2 * swaps)).float().mean())                # noqa: E731
    return dict(network=float((net != yt).float().mean()), sign_error=float((~s["code_correct"]).float().mean()),
                angular_error=float((~s["angular_correct"]).float().mean()), bound_t=bound(s["exchanged"]),
                bound_tau=bound(s["label_swaps"]), mean_t=float(s["exchanged"].float().mean()),
                mean_tau=float(s["label_swaps"].mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["hyperplanes", "resnet_margin", "vote_stability"])
    p.add_argument("--network", type=Path, required=True)
    p.add_argument("--dataset", choices=["cifar10", "svhn"], default="cifar10")
    p.add_argument("--bank", type=int, default=50000, help="number of training images in the bank")
    a = p.parse_args()
    model, _ = load_network(a.network)
    if a.command == "resnet_margin":
        out = resnet_margin(model)
    else:
        out = (hyperplanes if a.command == "hyperplanes" else vote_stability)(model, a.dataset, a.bank)
    write_json(RUNS / "fig6" / f"{a.command}_{a.network.stem}.json", out)
    print(out)


if __name__ == "__main__":
    main()
