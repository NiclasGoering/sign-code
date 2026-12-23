"""Fig. 4 (and its SiLU panel, Fig. 1c): accuracy when signs are flipped or magnitudes are replaced."""
import matplotlib.pyplot as plt
import numpy as np

from common import group, read_csv, save
from signcode.plotting import COLORS, use_paper_style

STYLE = dict(flip_signs=(COLORS["red"], "sign flip"), replace_magnitudes=(COLORS["blue"], "magnitude replacement"))


def curve(rows):
    """alphas, mean and standard deviation over seeds"""
    by_alpha = sorted(group(rows, "alpha").items())
    values = np.array([[r["test_acc"] for r in v] for _, v in by_alpha])
    return np.array([a for a, _ in by_alpha]), values.mean(1), values.std(1)


def main():
    use_paper_style()
    rows = group(read_csv("fig4_interventions.csv"), "activation", "family", "intervention")
    fig, axes = plt.subplots(2, 2, figsize=(4.6, 3.2), sharex=True, sharey=True)
    for ax, activation in zip(axes.flat, ("relu", "silu", "gelu", "tanh")):
        for name, (color, label) in STYLE.items():
            for fam, ls in (("ffnn", "-"), ("resnet", "--")):
                x, mean, std = curve(rows[activation, fam, name])
                ax.plot(x, mean, ls, color=color, label=f"{label}, {'FFNN' if fam == 'ffnn' else 'ResNet'}")
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)
        ax.set(title=activation, xlim=(0, 1), ylim=(0, 1))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.03), fontsize=6)
    for ax in axes[1]:
        ax.set_xlabel(r"Intervention strength $\alpha$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Test accuracy")
    save(fig, "fig4")


if __name__ == "__main__":
    main()
