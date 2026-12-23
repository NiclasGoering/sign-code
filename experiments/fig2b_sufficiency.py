"""Fig. 2b: sign-kNN accuracy against network accuracy for standard architectures.

    python experiments/fig2b_sufficiency.py --family ffnn --dataset cifar10 --activation relu --size 50000 --seed 0

Full sweep: families ffnn (width 1024, depth 6), resnet18, vit (dim 256, depth 6, 8 heads); datasets mnist, cifar10,
cifar100; training sizes 1000, 5000, 10000, 25000, 50000; activations relu, silu, gelu, tanh; seeds 0-2: 540 networks.

All 540 networks share one recipe: AdamW, learning rate 3e-4 (times 0.2 for tanh), weight decay 1e-4, batch 256,
constant learning rate, no augmentation, at most 200 epochs, stopping once every training image is classified correctly.
"""
import argparse

import torch

from common import DEVICE, RUNS, write_json
from signcode import data, knn
from signcode.codes import last_layer_code
from signcode.models import FFNN, ResNet, ViT
from signcode.train import evaluate, fit_epochs, seed_all


def build(family, activation, in_channels, image_size, classes):
    if family == "ffnn":
        return FFNN(1024, 6, activation, in_channels * image_size ** 2, classes)
    if family == "resnet18":
        return ResNet(64, activation=activation, num_classes=classes, in_channels=in_channels)
    return ViT(256, 6, 8, activation, num_classes=classes, in_channels=in_channels, image_size=image_size)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["ffnn", "resnet18", "vit"], required=True)
    p.add_argument("--dataset", choices=["mnist", "cifar10", "cifar100"], required=True)
    p.add_argument("--activation", choices=["relu", "silu", "gelu", "tanh"], required=True)
    p.add_argument("--size", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    a = p.parse_args()
    seed_all(a.seed)
    x, y = data.load(a.dataset, True)
    subset = data.random_subset(len(y), a.size, a.seed)
    x, y = x[subset].to(DEVICE), y[subset].to(DEVICE)
    xt, yt = data.load(a.dataset, False, DEVICE)
    classes = data.NUM_CLASSES[a.dataset]
    model = build(a.family, a.activation, x.shape[1], x.shape[2], classes).to(DEVICE)
    lr = 3e-4 * (0.2 if a.activation == "tanh" else 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    epochs = fit_epochs(model, opt, x, y, a.epochs, 256, seed=a.seed, stop_accuracy=1.0)

    bank, _ = last_layer_code(model, x)
    code, _ = last_layer_code(model, xt)
    record = dict(vars(a), epochs=epochs, train_acc=evaluate(model, x, y)[1], test_acc=evaluate(model, xt, yt)[1],
                  sign_knn_acc=knn.accuracy(code, yt, bank, y, num_classes=classes))
    write_json(RUNS / "fig2b" / f"{a.family}_{a.dataset}_{a.activation}_n{a.size}_s{a.seed}.json", record)
    print(record)


if __name__ == "__main__":
    main()
