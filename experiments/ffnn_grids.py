"""The FFNN grids read by Fig. 5a (Q against test accuracy), Fig. 6b (class contrast) and Fig. 7 (neural collapse).

    python experiments/ffnn_grids.py --dataset svhn --width 1024 --depth 12
    python experiments/ffnn_grids.py --dataset cifar10 --width 256 --depth 8 --activation relu

svhn      SiLU, widths 4..4096, depths 1..12. muP readout, first 70,000 training images, 100 epochs.
          The Q values stored in results/ used all 73,257 training images as the bank, which gives Q about 0.005 higher.
cifar10   SiLU and ReLU, widths 64..2048, depths 4 and 8, recipe of Fig. 2a.
"""
import argparse
import math

import torch

from common import DEVICE, RUNS, save_network, write_json
from signcode import data, geometry, knn
from signcode.activations import sign
from signcode.codes import record
from signcode.models import FFNN
from signcode.repulsion import q_statistic
from signcode.train import clipped_lr, fit_epochs, mup_param_groups, seed_all


def contrast_by_layer(model, x, y):
    """Class contrast r = S_B / S_W of the 0/1 code of every hidden layer."""
    return [geometry.class_contrast(record(model, x, [site], reduce=lambda _, z: z > 0)[0][site], y) for site in model.sites]


def measure(model, raw, x, y, xt, yt, normalize):
    last = model.sites[-1]
    z, logits = record(model, x, [last])
    zt, logits_t = record(model, xt, [last])
    z, zt = z[last], zt[last]
    q, _ = q_statistic(model, raw, y, normalize)
    return dict(train_acc=float((logits.argmax(1) == y).float().mean()), test_acc=float((logits_t.argmax(1) == yt).float().mean()),
                sign_knn_acc=knn.accuracy(sign(zt), yt, sign(z), y), Q=q, sign_purity=geometry.sign_purity(z > 0, y),
                class_contrast=contrast_by_layer(model, x, y),
                **geometry.neural_collapse(model.phi(z), y, model.output_layer.weight, model.phi(zt), yt))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["svhn", "cifar10"], required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--depth", type=int, required=True)
    p.add_argument("--activation", default="silu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    a = p.parse_args()
    seed_all(a.seed)
    raw, y = data.load(a.dataset, True, DEVICE, normalize=False)
    xt, yt = data.load(a.dataset, False, DEVICE)
    mean, std = (torch.tensor(s, device=DEVICE).view(1, 3, 1, 1) for s in data.STATS[a.dataset])
    normalize = lambda x: (x - mean) / std                                                             # noqa: E731
    if a.dataset == "svhn":
        raw, y, xt, yt = raw[:70000], y[:70000], xt[:10000], yt[:10000]
        kwargs = dict(width=a.width, depth=a.depth, activation=a.activation, head="mup")
        model = FFNN(**kwargs).to(DEVICE)
        lr = 1e-3 * (min(1.0, math.sqrt(6 / a.depth)) if a.width >= 1024 else 1.0)
        opt = torch.optim.AdamW(mup_param_groups(model, lr, 0.01, readout_only=True))
        options = dict(epochs=a.epochs or 100, clip=1.0, amp=False)
    else:
        kwargs = dict(width=a.width, depth=a.depth, activation=a.activation)
        model = FFNN(**kwargs).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), clipped_lr(3e-4, a.width, a.depth), weight_decay=1e-4)
        options = dict(epochs=a.epochs or 120, stop_accuracy=0.95)
    x = normalize(raw)
    init_contrast = contrast_by_layer(model, x, y)
    trained = fit_epochs(model, opt, x, y, batch_size=256, seed=a.seed, **options)

    name = f"{a.dataset}_{a.activation}_w{a.width}_d{a.depth}_s{a.seed}"
    record_ = dict(vars(a), epochs=trained, class_contrast_init=init_contrast, **measure(model, raw, x, y, xt, yt, normalize))
    save_network(RUNS / "grids" / f"{name}.pt", model, "ffnn", kwargs)
    write_json(RUNS / "grids" / f"{name}.json", record_)
    print(record_)


if __name__ == "__main__":
    main()
