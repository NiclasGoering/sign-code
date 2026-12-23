"""Table 2 (App. G): reduce a share alpha of every layer to its signs, or to a few bits of magnitude, on equal terms.

    python experiments/table2_channel_removal.py --network runs/fig4/networks/resnet_relu_s0.pt
    python experiments/table2_channel_removal.py --network runs/fig4/networks/ffnn_relu_s0.pt

Reports the share of test images on which the network's prediction is unchanged. FFNNs: SVHN, 30,000 bank images, six
random sets of units, full test set. ResNet-18s and ViTs: CIFAR-10, 4,000 / 3,000 bank images, one set, 5,000 test images.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from common import DEVICE, RUNS, load_network, write_json
from signcode import channel_removal, data
from signcode.models import FFNN, ViT

ALPHAS = [0.2, 0.5, 1.0]


@torch.no_grad()
def agreement(model, bank, x, draws, channels=("sign", "magnitude1", "magnitude4"), alphas=ALPHAS):
    """channel -> [share of unchanged predictions for each alpha]"""
    reference = torch.cat([model(b).argmax(1) for b in x.split(500)])
    generator = torch.Generator(device=x.device).manual_seed(31)
    table = {}
    for channel in channels:
        removal = channel_removal.fit(model, bank, channel)
        table[channel] = []
        for alpha in alphas:
            shares = []
            for _ in range(draws if alpha < 1 else 1):
                for layer in removal.values():
                    layer.draw(alpha, generator)
                shares.append(float((channel_removal.predictions(model, x, removal) == reference).float().mean()))
            table[channel].append(sum(shares) / len(shares))
        del removal
        torch.cuda.empty_cache()
    return table


def load_images(model):
    """Bank images, test images and the number of random unit sets."""
    if isinstance(model, FFNN):
        x, _ = data.load("svhn", True, normalize=False)
        keep = np.random.default_rng(1821).permutation(len(x))[:30000]
        return x[keep].to(DEVICE), data.load("svhn", False, DEVICE, normalize=False)[0], 6
    x, _ = data.load("cifar10", True)
    xt, _ = data.load("cifar10", False)
    xt = xt[np.random.default_rng(5).permutation(len(xt))[:5000]]
    return x[:3000 if isinstance(model, ViT) else 4000].to(DEVICE), xt.to(DEVICE), 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", type=Path, required=True)
    a = p.parse_args()
    model, _ = load_network(a.network)
    table = agreement(model, *load_images(model))
    write_json(RUNS / "table2" / f"{a.network.stem}.json", dict(alphas=ALPHAS, **table))
    print(table)


if __name__ == "__main__":
    main()
