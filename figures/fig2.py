"""Fig. 2: sign gap over width and depth (a), and sign-kNN against network accuracy (b)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

from common import group, read_csv, save
from signcode.plotting import COLORS, use_paper_style

WIDTHS = [2 ** i for i in range(2, 12)]                        # 4 ... 2048 are shown; the grid also has width 4096
DEPTHS = range(1, 13)
CMAP = colors.LinearSegmentedColormap.from_list(
    "gap", ["#EBE6FA", "#C8D7F0", "#8CC8D7", "#41B4B4", "#1E8C8C", "#0F5F64", "#052D32"])
CMAP.set_bad("#D0D0D0")


def gap_matrix(rows, family):
    """Mean gap |sign-kNN accuracy - network accuracy| over seeds, depths x widths.

    A ResNet of first-stage width w has a last-layer code of 2 * 8w * 4 bits; as in the paper it is drawn at 16w.
    """
    scale = 16 if family == "resnet" else 1
    cells = group([r for r in rows if r["family"] == family], "depth", "width")
    gap = np.full((len(DEPTHS), len(WIDTHS)), np.nan)
    for (depth, width), runs in cells.items():
        if width * scale in WIDTHS:
            gap[depth - 1, WIDTHS.index(width * scale)] = np.mean([abs(r["sign_knn_acc"] - r["test_acc"]) for r in runs])
    return gap


def main():
    use_paper_style()
    fig = plt.figure(figsize=(11, 4.4))
    left, right = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.28)
    rows = read_csv("fig2a_width_depth.csv")
    panels = left.subgridspec(3, 2, width_ratios=[1, 0.03], hspace=0.12, wspace=0.04)
    for i, (family, title) in enumerate((("ffnn", "FFNN"), ("resnet", "ResNet"), ("vit", "ViT"))):
        ax = fig.add_subplot(panels[i, 0])
        gap = gap_matrix(rows, family)
        image = ax.pcolormesh(np.arange(len(WIDTHS) + 1) - .5, np.arange(13) + .5, np.ma.masked_invalid(gap), cmap=CMAP,
                              norm=colors.LogNorm(0.01, 0.5, clip=True))
        for d, w in np.argwhere(gap < 0.03):                                           # cells with a sign gap below 0.03
            ax.plot(w, d + 1, ".", color=COLORS["yellow"], ms=3)
        ax.set_yticks([1, 4, 8, 12])
        ax.set_xticks(range(len(WIDTHS)), WIDTHS if i == 2 else [])
        ax.set_ylabel(f"{title}\ndepth")
        if i == 0:
            ax.set_title(r"a) Sign gap $\Delta_{\rm sgn}$, SiLU on CIFAR-10 (dots: gap below 0.03)")
    ax.set_xlabel("Width")
    fig.colorbar(image, cax=fig.add_subplot(panels[:, 1]))

    rows = group(read_csv("fig2b_sufficiency.csv"), "family", "activation")
    grid = right.subgridspec(3, 4, hspace=0.12, wspace=0.12)
    palette = dict(mnist=COLORS["red"], cifar10=COLORS["blue"], cifar100=COLORS["light_blue"])
    for i, family in enumerate(("ffnn", "resnet18", "vit")):
        for j, activation in enumerate(("relu", "silu", "gelu", "tanh")):
            ax = fig.add_subplot(grid[i, j], aspect="equal")
            ax.plot([0, 1], [0, 1], "--", color="0.5", lw=0.8)
            for dataset, color in palette.items():
                r = [q for q in rows[family, activation] if q["dataset"] == dataset]
                ax.scatter([q["test_acc"] for q in r], [q["sign_knn_acc"] for q in r], s=22, color=color, edgecolor="white",
                           linewidth=0.5, label={"mnist": "MNIST", "cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}[dataset])
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.set_xticks([0, .5, 1], ["0", "0.5", "1"])
            ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
            if i < 2:
                ax.set_xticklabels([])
            if j:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title({"relu": "ReLU", "silu": "SiLU", "gelu": "GELU", "tanh": "Tanh"}[activation],
                             loc="center")
            if i == 0 and j == 0:
                ax.set_title("b)", loc="left")
            if j == 0:
                ax.set_ylabel({"ffnn": "FFNN", "resnet18": "ResNet-18", "vit": "ViT"}[family] + "\nsign-$k$NN acc.")
            if i == 2:
                ax.set_xlabel("Network acc.")
            if i == 0 and j == 3:
                ax.legend(loc="lower right", fontsize=5.5, handletextpad=0.1)
    save(fig, "fig2")


if __name__ == "__main__":
    main()
