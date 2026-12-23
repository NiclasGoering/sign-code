"""Fig. 2a: the sign gap of SiLU networks on CIFAR-10 over width and depth.

Trains one network and compares its test error with that of sign-kNN (k = 15) on its last-layer code.

    python experiments/fig2a_width_depth.py --family ffnn --width 1024 --depth 6 --seed 0
    python experiments/fig2a_width_depth.py --family resnet --width 16 --depth 8
    python experiments/fig2a_width_depth.py --family vit --width 256 --depth 6

Grids of the paper: ffnn widths 4..4096, resnet first-stage widths 1..256, vit widths 8..4096 (powers of two), depths 1..12.
"""
import argparse

import torch

from common import DEVICE, RUNS, save_network, write_json
from signcode import data, knn
from signcode.codes import last_layer_code
from signcode.models import FFNN, ViT, scaled_resnet
from signcode.train import clipped_lr, evaluate, fit_epochs, seed_all, warmup_cosine

EPOCHS = 120


def recipe(family, width, depth):
    """Model, optimiser and training options (App. E.1)."""
    if family == "ffnn":
        kwargs = dict(width=width, depth=depth, activation="silu")
        model = FFNN(**kwargs)
        opt = torch.optim.AdamW(model.parameters(), clipped_lr(3e-4, width, depth), weight_decay=1e-4)
        return model, "ffnn", kwargs, opt, dict(batch_size=256, stop_accuracy=0.95)
    augment = lambda x, g: data.augment(x, g, fill=data.black("cifar10", x.device))                  # noqa: E731
    if family == "resnet":
        kwargs = dict(width=width, depth=depth, activation="silu")
        model = scaled_resnet(**kwargs)
        opt = torch.optim.SGD(model.parameters(), 0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
        return model, "scaled_resnet", kwargs, opt, dict(batch_size=64, stop_accuracy=0.995, transform=augment,
                                                         scheduler=warmup_cosine(opt, EPOCHS, 5, 1e-4 / 0.1))
    kwargs = dict(dim=width, depth=depth, heads=8, activation="silu", dropout=0.1)
    model = ViT(**kwargs)
    # Most networks of the published grid used the constant rate 1.5e-4 and batch 128; the largest ones used the
    # clipped rate below, a batch reduced by the same factor, and gradient clipping at 1.
    lr = clipped_lr(1.5e-4, width, depth, width_power=1.0, low=0.125)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.05)
    return model, "vit", kwargs, opt, dict(batch_size=max(8, int(128 * lr / 1.5e-4)), stop_accuracy=0.98, transform=augment,
                                           clip=1.0, label_smoothing=0.1, scheduler=warmup_cosine(opt, EPOCHS, 10, 1e-5 / lr))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["ffnn", "resnet", "vit"], required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    a = p.parse_args()
    seed_all(a.seed)
    x, y = data.load("cifar10", True, DEVICE)
    xt, yt = data.load("cifar10", False, DEVICE)
    model, kind, kwargs, opt, options = recipe(a.family, a.width, a.depth)
    model.to(DEVICE)
    epochs = fit_epochs(model, opt, x, y, a.epochs, seed=a.seed, **options)

    name = f"{a.family}_w{a.width}_d{a.depth}_s{a.seed}"
    bank, _ = last_layer_code(model, x)
    code, _ = last_layer_code(model, xt)
    record = dict(family=a.family, width=a.width, depth=a.depth, seed=a.seed, epochs=epochs,
                  train_acc=evaluate(model, x, y)[1], test_acc=evaluate(model, xt, yt)[1],
                  sign_knn_acc=knn.accuracy(code, yt, bank, y))
    record["sign_gap"] = abs(record["sign_knn_acc"] - record["test_acc"])
    save_network(RUNS / "fig2a" / f"{name}.pt", model, kind, kwargs, seed=a.seed)
    write_json(RUNS / "fig2a" / f"{name}.json", record)
    print(record)


if __name__ == "__main__":
    main()
