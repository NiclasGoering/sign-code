"""Fig. 1c and Fig. 4: flipping signs against replacing magnitudes in every hidden layer.

    python experiments/fig4_interventions.py train    --family ffnn --activation silu --seed 0
    python experiments/fig4_interventions.py evaluate --family ffnn --activation silu --seed 0

FFNNs (width 1024, depth 6) are trained on SVHN, ResNet-18s on CIFAR-10; activations relu, silu, gelu, tanh; seeds 0-2.
``evaluate`` sweeps the share alpha of corrupted units with five independent draws, on the full test set.
"""
import argparse

import torch
import torch.nn as nn

from common import DEVICE, RUNS, load_network, save_network, write_json
from signcode import data
from signcode.interventions import flip_signs, replace_magnitudes
from signcode.models import FFNN, ResNet
from signcode.train import evaluate, fit_epochs, seed_all

ALPHAS = [0, .01, .02, .05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, 1.0]
DRAWS, BATCH = 5, 1024


def load_data(family, train):
    """SVHN in [0, 1] without normalisation for the FFNNs; normalised CIFAR-10 for the ResNets."""
    return data.load("svhn", train, DEVICE, normalize=False) if family == "ffnn" else data.load("cifar10", train, DEVICE)


def train(family, activation, seed, epochs):
    seed_all(seed)
    x, y = load_data(family, True)
    if family == "ffnn":
        kwargs = dict(width=1024, depth=6, activation=activation)
        model, lr, weight_decay, augment = FFNN(**kwargs), 1e-4, 1e-5, None
        if activation == "gelu":                                                  # Xavier initialisation in these runs
            for layer in model.hidden_layers:
                nn.init.xavier_normal_(layer.weight)
    else:
        kwargs = dict(activation=activation)
        model, lr, weight_decay = ResNet(**kwargs), 1e-3, 5e-4
        augment = lambda b, g: data.augment(b, g, fill=data.black("cifar10", DEVICE))                 # noqa: E731
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    fit_epochs(model, opt, x, y, epochs, BATCH, seed=seed, scheduler=scheduler, transform=augment)
    test_acc = evaluate(model, *load_data(family, False))[1]
    save_network(RUNS / "fig4" / "networks" / f"{family}_{activation}_s{seed}.pt", model, family, kwargs, test_acc=test_acc)
    print(f"{family} {activation} seed {seed}: test accuracy {test_acc:.4f}")


@torch.no_grad()
def corrupted_accuracy(model, x, y, intervention, alpha, seed, batch_size=512):
    generator = torch.Generator(device=x.device).manual_seed(seed)
    model.eval()
    correct = 0
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        correct += int((intervention(model, xb, alpha, generator).argmax(1) == yb).sum())
    return correct / len(y)


def sweep(model, x, y, alphas=ALPHAS, draws=DRAWS):
    """Mean accuracy over the draws, per intervention and alpha."""
    curves = {}
    for name, intervention in (("flip_signs", flip_signs), ("replace_magnitudes", replace_magnitudes)):
        curves[name] = [sum(corrupted_accuracy(model, x, y, intervention, a, 1000 * i + d) for d in range(draws)) / draws
                        for i, a in enumerate(alphas)]
    return curves


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "evaluate"])
    p.add_argument("--family", choices=["ffnn", "resnet"], required=True)
    p.add_argument("--activation", choices=["relu", "silu", "gelu", "tanh"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    a = p.parse_args()
    if a.command == "train":
        return train(a.family, a.activation, a.seed, a.epochs)
    name = f"{a.family}_{a.activation}_s{a.seed}"
    model, _ = load_network(RUNS / "fig4" / "networks" / f"{name}.pt")
    curves = sweep(model, *load_data(a.family, False))
    write_json(RUNS / "fig4" / f"{name}.json", dict(family=a.family, activation=a.activation, seed=a.seed, alphas=ALPHAS, **curves))
    print(curves)


if __name__ == "__main__":
    main()
