"""Fig. 3 and Fig. 8: the sign code tracks the network's loss and its data-scaling exponent.

A ladder trains one architecture on the first D images of a fixed random order of the training set, for six values of D
and two seeds. For every network we read its last-layer code with the network's own training set as the bank.

    python experiments/fig3_data_ladders.py train --ladder cifar10_resnet18 --size 45000 --seed 0
    python experiments/fig3_data_ladders.py read  --ladder cifar10_resnet18 --size 8192  --seed 0

``read`` needs the network trained on the largest D, whose fixed code separates the effect of a better code from that of a
larger bank. It writes:
    nll_network, nll_code            calibrated test NLL of the network and of the soft nearest-codeword posterior (Eq. 7)
    nll_init_code, nll_pixels        the same reader on the code at initialisation and on the pixels (controls)
    err_network, err_code            test error of the network and of sign-kNN on its own code
    err_fixed_code, err_init_code    sign-kNN on the full-data network's code and on the code at initialisation
"""
import argparse
import math

import torch

from common import DEVICE, RUNS, load_network, save_network, write_json
from signcode import data, knn
from signcode.codes import last_layer_code
from signcode.models import FFNN, ConvNet, ResNet, ViT
from signcode.train import fit_steps, mup_param_groups, seed_all, split_decay, warmup_cosine

LADDERS = {}
for ds in ("cifar10", "svhn"):
    for depth, width in ((6, 1024), (3, 512)):
        for m in (1, 8):                                    # m: muP learning-rate multiplier
            LADDERS[f"{ds}_mlp{depth}_m{m}"] = dict(kind="ffnn", dataset=ds, width=width, depth=depth, lr=3e-4 * m)
LADDERS["cifar10_cnn_lr0.0003"] = dict(kind="convnet", dataset="cifar10", lr=3e-4)
LADDERS["cifar10_cnn_lr0.001"] = dict(kind="convnet", dataset="cifar10", lr=1e-3)
LADDERS["cifar10_resnet18"] = dict(kind="resnet", dataset="cifar10", augment=True)
LADDERS["cifar10_resnet18_noaug"] = dict(kind="resnet", dataset="cifar10", augment=False)
LADDERS["svhn_resnet18"] = dict(kind="resnet", dataset="svhn", augment=True)
LADDERS["cifar10_vit"] = dict(kind="vit", dataset="cifar10", augment=True)


def sizes(ladder):
    return [2048, 4096, 8192, 16384, 32768, 65536 if ladder.startswith("svhn") else 45000]


def path(ladder, size, seed):
    return RUNS / "fig3" / "networks" / f"{ladder}_D{size}_s{seed}.pt"


def train(ladder, size, seed):
    spec = LADDERS[ladder]
    split = data.ladder_split(spec["dataset"], DEVICE)
    x, y = split["pool"][0][:size], split["pool"][1][:size]
    seed_all(seed)
    augment = data.augment if spec.get("augment") else None
    if spec["kind"] == "ffnn":
        kwargs, steps, batch = dict(width=spec["width"], depth=spec["depth"], activation="relu", head="mup"), 8000, 256
        model = FFNN(**kwargs).to(DEVICE)
        opt = torch.optim.AdamW(mup_param_groups(model, spec["lr"]))
        options = dict(clip=1.0, eval_steps=[16, 32, 64, 128, 256, 1024, 4096, *range(200, steps + 1, 200)])
    elif spec["kind"] == "convnet":
        kwargs, steps, batch = {}, 6000, 128
        model = ConvNet().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), spec["lr"], weight_decay=5e-4)
        options = dict(clip=1.0, eval_steps=[64, *range(200, steps + 1, 200)])
    elif spec["kind"] == "resnet":
        kwargs, batch = {}, 256
        steps = max(30 * math.ceil(size / batch), 3000)
        model = ResNet().to(DEVICE)
        opt = torch.optim.SGD(model.parameters(), 0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
        options = dict(scheduler=torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=steps, pct_start=0.15), autocast=True,
                       eval_steps=[round(steps * f) for f in (.3, .5, .6, .7, .8, .85, .9, .95, .98, 1)])
    else:
        kwargs, batch = dict(dim=192, depth=6, heads=3, activation="gelu", dropout=0.1), 256
        steps = max(100 * math.ceil(size / batch), 4000)
        model = ViT(**kwargs).to(DEVICE)
        opt = torch.optim.AdamW(split_decay(model, 0.05), 1e-3, betas=(0.9, 0.99))
        options = dict(scheduler=warmup_cosine(opt, steps, int(0.05 * steps), 0.01), clip=1.0, autocast=True,
                       eval_steps=[round(steps * i / 40) for i in range(8, 41)])
    save_network(path(ladder, "init", seed), model, spec["kind"], kwargs)
    val_loss = fit_steps(model, opt, x, y, *split["val"], steps, batch, seed=seed, transform=augment, **options)
    save_network(path(ladder, size, seed), model, spec["kind"], kwargs, val_loss=val_loss)
    print(f"{ladder} D={size} seed={seed}: best validation loss {val_loss:.4f}")


def read_network(model, x, y, xq, yq):
    """Losses and errors of a network and of its last-layer code; bank (x, y), queries (xq, yq)."""
    bank, _ = last_layer_code(model, x, pooled=False)
    code, logits = last_layer_code(model, xq, pooled=False)
    return dict(nll_network=knn.calibrated_network_nll(logits, yq),
                nll_code=knn.calibrated_code_nll(knn.posterior_log_likelihood(code, yq, bank, y)),
                err_network=float((logits.argmax(1) != yq).float().mean()),
                err_code=1 - knn.accuracy(code, yq, bank, y))


def read(ladder, size, seed):
    split = data.ladder_split(LADDERS[ladder]["dataset"], DEVICE)
    x, y = split["pool"][0][:size], split["pool"][1][:size]
    xq, yq = split["query"]
    record = dict(ladder=ladder, D=size, seed=seed, **read_network(load_network(path(ladder, size, seed))[0], x, y, xq, yq))
    init = read_network(load_network(path(ladder, "init", seed))[0], x, y, xq, yq)
    record.update(nll_init_code=init["nll_code"], err_init_code=init["err_code"])
    record["err_fixed_code"] = read_network(load_network(path(ladder, sizes(ladder)[-1], seed))[0], x, y, xq, yq)["err_code"]
    pixels = knn.posterior_log_likelihood(xq.flatten(1), yq, x.flatten(1), y, metric="angle")
    record["nll_pixels"] = knn.calibrated_code_nll(pixels)
    write_json(RUNS / "fig3" / f"{ladder}_D{size}_s{seed}.json", record)
    print(record)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "read"])
    p.add_argument("--ladder", choices=list(LADDERS), required=True)
    p.add_argument("--size", type=int, required=True, help="training-set size D")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    (train if a.command == "train" else read)(a.ladder, a.size, a.seed)


if __name__ == "__main__":
    main()
