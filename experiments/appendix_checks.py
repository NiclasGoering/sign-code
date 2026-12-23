"""Smaller appendix measurements on a saved network.

    python experiments/appendix_checks.py k_sensitivity --network runs/grids/svhn_silu_w256_d8_s0.pt --dataset svhn
    python experiments/appendix_checks.py rotation      --network runs/fig2a/ffnn_w1024_d6_s0.pt
    python experiments/appendix_checks.py asymmetry     --network runs/fig2a/ffnn_w1024_d6_s0.pt

k_sensitivity   (App. E.4) sign-kNN accuracy for several k, with 20,000 bank and 5,000 test images
rotation        (App. J) replace z -> phi(z) in one layer at a time by z -> Q^T phi(Q z), Q a random rotation of the units:
                change of the network's test error, and of the error of sign-kNN on the layer's code
asymmetry       (App. K) how much the mean magnitude of a unit depends on its sign
"""
import argparse
from pathlib import Path

import torch

from common import DEVICE, RUNS, load_network, write_json
from signcode import data, geometry, knn
from signcode.activations import sign
from signcode.codes import last_layer_code, record
from signcode.models import ResNet, ViT


def k_sensitivity(model, x, y, xt, yt):
    keep = data.random_subset(len(y), 20000, 0).to(DEVICE)
    bank, _ = last_layer_code(model, x[keep])
    code, logits = last_layer_code(model, xt[:5000])
    out = dict(network=float((logits.argmax(1) == yt[:5000]).float().mean()))
    return dict(out, **{f"k{k}": knn.accuracy(code, yt[:5000], bank, y[keep], k) for k in (1, 3, 5, 10, 20)})


def rotation(model, x, y, xt, yt):
    """Sites: every FFNN layer, the activation inside every ResNet block, the MLP hidden layer of every ViT block."""
    vit, resnet = isinstance(model, ViT), isinstance(model, ResNet)
    x, y, xt, yt = x[:50000], y[:50000], xt[:10000], yt[:10000]
    sites = [s for s in model.sites if s.endswith(".branch")] if resnet else model.sites
    predict = lambda act=None: torch.cat([model(b, act=act).argmax(1) for b in xt.split(500)])                      # noqa: E731
    error = lambda p: float((p != yt).float().mean())                                                               # noqa: E731
    network, out = error(predict()), {}
    for i, site in enumerate(sites):
        def read(_, z):                                            # the units whose signs form the layer's code
            if vit:
                return z[:, :2].float()                            # [CLS] and first patch token
            if resnet:
                step = 4 if site.startswith(("layer1", "layer2")) else 2
                return z[:, :, ::step, ::step].movedim(1, -1).float()
            return z.float()
        z = record(model, x, [site], reduce=read)[0][site]
        zt = record(model, xt, [site], reduce=read)[0][site]
        q = geometry.haar_rotation(z.shape[-1], 13 + i).to(DEVICE)
        code_error = lambda t, b: error(knn.predict(sign(t).flatten(1), sign(b).flatten(1), y))                     # noqa: E731
        rotated = geometry.rotated_activation(model.phi, q, unit_dim=2 if vit else 1)
        act = lambda name, v: rotated(v) if name == site else model.phi(v)                                          # noqa: E731
        out[site] = dict(network_error_change=error(predict(act)) - network,
                         code_error_change=code_error(zt @ q.T, z @ q.T) - code_error(zt, z))
    return out


def asymmetry(model, x, y, xt, yt):
    out = {}
    for site in model.sites:
        z = record(model, x[:10000], [site], reduce=lambda _, v: v.flatten(1).float())[0][site]
        mu_pos, mu_neg, delta = geometry.activation_asymmetry(z, model.phi)
        out[site] = dict(mean_delta=float(delta.mean()), median_abs_difference=float((mu_pos - mu_neg).abs().median()))
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["k_sensitivity", "rotation", "asymmetry"])
    p.add_argument("--network", type=Path, required=True)
    p.add_argument("--dataset", choices=["cifar10", "svhn"], default="cifar10")
    p.add_argument("--raw-pixels", action="store_true", help="inputs in [0, 1] without normalisation (the FFNNs of Fig. 4)")
    a = p.parse_args()
    model, _ = load_network(a.network)
    images = [*data.load(a.dataset, True, DEVICE, not a.raw_pixels), *data.load(a.dataset, False, DEVICE, not a.raw_pixels)]
    out = {"k_sensitivity": k_sensitivity, "rotation": rotation, "asymmetry": asymmetry}[a.command](model, *images)
    write_json(RUNS / "appendix" / f"{a.command}_{a.network.stem}.json", out)
    print(out)


if __name__ == "__main__":
    main()
