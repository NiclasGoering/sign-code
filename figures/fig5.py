"""Fig. 5: Q against test accuracy (a), training with L_rep (b), and accuracies and Q by activation (c)."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from common import group, read_csv, read_json, save
from signcode.plotting import ACTIVATION_COLORS, COLORS, use_paper_style

METRICS = (("train_acc", COLORS["red"], "Train acc."), ("test_acc", COLORS["blue"], "Test acc."), ("Q", COLORS["grey"], "$Q$"))


def main():
    use_paper_style()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.1), gridspec_kw=dict(width_ratios=[1, 1, 2], wspace=0.28))

    rows = read_csv("fig5_q_vs_test.csv")
    test, q = np.array([r["test_acc"] for r in rows]), np.array([r["Q"] for r in rows])
    for r in rows:
        grid = r["group"].startswith("grid")
        a.scatter(r["test_acc"], r["Q"], s=22 if r["group"] == "repulsion_main" else 6, lw=0, alpha=0.45 if grid else 0.8,
                  marker="s" if r["group"] == "grid_cifar10" else "o", zorder=1 if grid else 3,
                  color=COLORS["grey"] if grid else ACTIVATION_COLORS[r["activation"]])
    a.plot([0, 1], [0, 1], "--", color="0.3", lw=0.7)
    a.text(0.03, 0.97, f"Spearman {spearmanr(q, test)[0]:.3f}\nMAE {100 * np.abs(q - test).mean():.1f} pp", va="top",
           transform=a.transAxes, fontsize=6)
    a.set(xlim=(0, 1), ylim=(0, 1), xlabel="Test accuracy", ylabel="$Q$ (all layers)", title="a) $Q$ vs test accuracy")

    d = read_json("fig5_repulsion.json")
    epochs = sorted(group(d["checkpoints"], "epoch").items())
    probes = sorted(group(d["probe_history"], "epoch").items())
    for key, color, label in METRICS:
        b.plot([e for e, _ in epochs], [np.mean([r[key] for r in v]) for _, v in epochs], "o-", color=color, label=label)
        if key != "Q":                                               # accuracies on small probe sets, at more epochs
            b.plot([e for e, _ in probes], [np.mean([r[key] for r in v]) for _, v in probes], color=color, lw=0.6, alpha=0.4)
    b.axhline(d["baseline_test_acc"], ls="--", color=COLORS["blue"], lw=0.8)
    b.text(1.2, d["baseline_test_acc"] + .02, r"test acc. without $\mathcal{L}_{\rm rep}$", fontsize=5.5, color=COLORS["blue"])
    b.set(xscale="log", xlim=(1, 600), ylim=(0, 1.02), xlabel="Epoch", ylabel="Accuracy", title=r"b) SiLU, $\mathcal{L}_{\rm rep}$")
    b.legend(loc="lower left")

    for i, activation in enumerate(("relu", "silu", "gelu", "tanh")):
        for j, (key, color, label) in enumerate(METRICS):
            x = i + 0.28 * (j - 1)
            values = d["by_activation"][activation]
            c.bar(x - .065, values["baseline"][key], .13, color=color, label=label if i == 0 else None)
            c.bar(x + .065, values["repulsion"][key], .13, color="none", edgecolor=color, hatch="////", lw=0.6,
                  label=r"with $\mathcal{L}_{\rm rep}$" if i == 0 and j == 2 else None)
    c.set_xticks(range(4), ["relu", "silu", "gelu", "tanh"])
    c.set(ylim=(0, 1.25), ylabel="Value", title="c) Accuracies and $Q$ by activation")
    c.legend(ncol=4, loc="upper center", fontsize=6, columnspacing=1, handletextpad=0.4)
    save(fig, "fig5")


if __name__ == "__main__":
    main()
