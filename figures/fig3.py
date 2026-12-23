"""Fig. 3: the code's loss and data-scaling exponent against the network's; Fig. 8: the loss ratio of every network."""
import matplotlib.pyplot as plt
import numpy as np

from common import FAMILY_COLORS, FAMILY_NAMES, MARKERS, group, read_csv, save
from signcode.plotting import use_paper_style


def family(name):
    return next((f for key, f in (("mlp", "ffnn"), ("cnn", "convnet"), ("resnet", "resnet"), ("vit", "vit")) if key in name), name)


def exponent(rows, key, accuracy, size="D"):
    """Minus the slope of ln(seed-mean error) against ln(D), over the sizes at which the network has learnt something."""
    by_size = {d: r for d, r in sorted(group(rows, size).items())}
    used = [d for d, r in by_size.items() if 1 - np.mean([q["err_network"] for q in r]) > accuracy]
    return -np.polyfit(np.log(used), np.log([np.mean([q[key] for q in by_size[d]]) for d in used]), 1)[0]


def ladder_exponents(rows):
    """ladder -> (network's exponent, exponent of its own code, exponent of the full-data network's code)"""
    out = {}
    for name, r in group([q for q in rows if q["ladder"] != "cifar10_vit_full"], "ladder").items():
        threshold = 0.5 if name.startswith("svhn") else 0.3
        out[name] = tuple(exponent(r, k, threshold) for k in ("err_network", "err_code", "err_fixed_code"))
    return out


def learning_curves():
    """The same exponents for the 36 learning curves behind Fig. 2b."""
    rows = [dict(r, err_network=1 - r["test_acc"], err_code=1 - r["sign_knn_acc"]) for r in read_csv("fig2b_sufficiency.csv")]
    return {k: tuple(exponent(r, q, 0.0, "size") for q in ("err_network", "err_code"))
            for k, r in group(rows, "family", "dataset", "activation").items()}


def main():
    use_paper_style()
    rows = read_csv("fig3_ladders.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.1), gridspec_kw=dict(wspace=0.3))
    for name in ("cifar10_mlp6_m1", "cifar10_vit", "cifar10_resnet18"):
        by_size = sorted(group([r for r in rows if r["ladder"] == name], "D").items())
        f = family(name)
        for key, style in (("nll_network", dict(ls="-")), ("nll_code", dict(ls="--", mfc="white"))):
            a.plot([d for d, _ in by_size], [np.mean([q[key] for q in r]) for _, r in by_size], marker=MARKERS[f],
                   color=FAMILY_COLORS[f], label=f"{FAMILY_NAMES[f]}, {key[4:]}", **style)
    a.set(xscale="log", yscale="log", xlabel="Training set size $D$", ylabel="Calibrated test NLL", title="a) Test loss vs data")
    a.set_xticks([2e3, 1e4, 5e4], ["2k", "10k", "50k"])
    a.set_yticks([.3, .5, 1, 1.5], ["0.3", "0.5", "1", "1.5"])
    a.minorticks_off()
    a.legend(fontsize=5)

    points = [(family(n), e[0], e[1]) for n, e in ladder_exponents(rows).items()]
    points += [({"resnet18": "resnet"}.get(k[0], k[0]), *e) for k, e in learning_curves().items()]
    line = np.array([0, .95])
    b.fill_between(line, .85 * line, 1.15 * line, color="0.9", lw=0)
    b.plot(line, line, "--", color="0.3", lw=0.7)
    for f in FAMILY_NAMES:
        p = np.array([q[1:] for q in points if q[0] == f])
        b.scatter(p[:, 0], p[:, 1], s=16, marker=MARKERS[f], color=FAMILY_COLORS[f], edgecolor="white", linewidth=.4,
                  label=FAMILY_NAMES[f], zorder=3)
    b.set(xlim=(0, .95), ylim=(0, .95), xlabel=r"Network exponent $\alpha_{\rm net}$", ylabel=r"Code exponent $\alpha_{\rm code}$",
          title="b) Code vs network exponent")
    b.legend(loc="upper left")
    save(fig, "fig3")

    fig, ax = plt.subplots(figsize=(2.75, 2.1))
    ax.axhspan(.85, 1.15, color="0.9", lw=0)
    ax.axhline(1, ls="--", color="0.3", lw=0.7)
    jitter = np.random.default_rng(0)
    for f in FAMILY_NAMES:
        r = [q for q in rows if family(q["ladder"]) == f and q["nll_code"] is not None]
        ax.scatter([q["D"] * np.exp(jitter.uniform(-.06, .06)) for q in r], [q["nll_code"] / q["nll_network"] for q in r], s=12,
                   marker=MARKERS[f], color=FAMILY_COLORS[f], edgecolor="white", linewidth=.3, label=FAMILY_NAMES[f])
    ax.set(xscale="log", ylim=(.7, 1.3), xlabel="Training set size $D$", ylabel="Code / network test NLL", title="Loss ratio vs data")
    ax.set_xticks([2e3, 1e4, 5e4], ["2k", "10k", "50k"])
    ax.minorticks_off()
    ax.legend(loc="lower left", ncol=2)
    save(fig, "fig8")


if __name__ == "__main__":
    main()
