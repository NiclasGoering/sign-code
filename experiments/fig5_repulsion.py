"""Fig. 5b, c: training against the class structure of the sign code with the repulsion loss L_rep.

    python experiments/fig5_repulsion.py --activation silu --weight 500 --seed 0      # with L_rep
    python experiments/fig5_repulsion.py --activation silu --weight 0   --seed 0      # the same run without it

SVHN FFNNs (width 1024, depth 8) on 50,000 training images, no early stopping. At selected epochs the script records
training and test accuracy and Q, the train-only class vote of the sign code one nearest-neighbour spacing away from the
training images (Eq. 8). Fig. 5b shows the first 500 epochs.
"""
import argparse

import torch

from common import DEVICE, RUNS, save_network, write_json
from signcode import data
from signcode.models import FFNN
from signcode.repulsion import one_spacing_shift, q_statistic, repulsion_loss, repulsion_weight
from signcode.train import clipped_lr, evaluate, fit_epochs, seed_all

WIDTH, DEPTH, CHECKPOINTS = 1024, 8, [25, 100, 250, 500, 1000, 1500, 2000, 2500]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--activation", choices=["relu", "silu", "gelu", "tanh"], default="silu")
    p.add_argument("--weight", type=float, default=500.0, help="lambda_0")
    p.add_argument("--start", type=int, default=5, help="epoch at which the ramp of the weight starts")
    p.add_argument("--ramp", type=int, default=200, help="length of the ramp in epochs")
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--epochs", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    raw, y = data.load("svhn", True, normalize=False)
    subset = data.random_subset(len(y), 50000, a.seed)
    raw, y = raw[subset].to(DEVICE), y[subset].to(DEVICE)                # images in [0, 1]; Q shifts them before normalising
    xt, yt = data.load("svhn", False, DEVICE)
    mean, std = (torch.tensor(s, device=DEVICE).view(1, 3, 1, 1) for s in data.STATS["svhn"])
    normalize = lambda x: (x - mean) / std                                                             # noqa: E731
    x = normalize(raw)

    seed_all(a.seed)
    kwargs = dict(width=WIDTH, depth=DEPTH, activation=a.activation)
    model = FFNN(**kwargs).to(DEVICE)
    lr = clipped_lr(3e-4, WIDTH, DEPTH) * (0.2 if a.activation == "tanh" else 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    queries = torch.randperm(len(y), generator=torch.Generator().manual_seed(1))[:10000].to(DEVICE)
    spacing = one_spacing_shift(raw, queries)
    name = f"{a.activation}_lambda{a.weight:g}_s{a.seed}"
    history = []

    def penalty(preactivations, labels, epoch):
        weight = repulsion_weight(epoch, a.weight, a.start, a.ramp)
        if weight == 0:
            return 0.0
        return weight * repulsion_loss(preactivations, labels, a.tau, tanh_proxy=a.activation == "tanh")

    def measure(epoch, net):
        if epoch not in CHECKPOINTS and epoch != a.epochs:
            return
        q, _ = q_statistic(net, raw, y, normalize, spacing=spacing)
        history.append(dict(epoch=epoch, train_acc=evaluate(net, x, y)[1], test_acc=evaluate(net, xt, yt)[1], Q=q))
        print(history[-1], flush=True)
        write_json(RUNS / "fig5" / f"{name}.json", dict(vars(a), shift_pixels=spacing, history=history))
        save_network(RUNS / "fig5" / f"{name}_epoch{epoch}.pt", net, "ffnn", kwargs)

    fit_epochs(model, opt, x, y, a.epochs, 256, seed=a.seed, clip=1.0, amp=False, on_epoch=measure,
               extra_loss=penalty if a.weight else None)


if __name__ == "__main__":
    main()
