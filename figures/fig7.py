"""Fig. 7: neural-collapse diagnostics and sign purity over the SVHN width/depth grid.

A few of the widest, deepest networks did not train (test accuracy near 0.2) and fall below the NC1 colour scale.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from common import group, read_csv, save
from signcode.plotting import use_paper_style

PANELS = (("nc1", r"NC1: $S_W/S_B$"), ("nc2", "NC2: ETF deviation"), ("nc3", "NC3: weight-mean cosine"),
          ("nc4", "NC4: nearest-class-mean test acc."), ("sign_purity", "Sign purity"))


def main():
    use_paper_style()
    rows = read_csv("fig7_neural_collapse.csv")
    widths, depths = sorted({r["width"] for r in rows}), sorted({r["depth"] for r in rows})
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.2), gridspec_kw=dict(wspace=0.35, hspace=0.45))
    for ax, (key, title) in zip(axes.flat, PANELS):
        value = np.full((len(depths), len(widths)), np.nan)
        for r in rows:
            value[depths.index(r["depth"]), widths.index(r["width"])] = r[key]
        image = ax.pcolormesh(np.arange(len(widths) + 1) - .5, np.arange(len(depths) + 1) + .5, np.ma.masked_invalid(value),
                              cmap="viridis", norm=LogNorm(0.1, 50) if key == "nc1" else None)
        fig.colorbar(image, ax=ax)
        ax.set(title=title, xlabel="Width", ylabel="Depth")
        ax.set_xticks(range(0, len(widths), 2), widths[::2])
    ax = axes[1, 2]
    for depth, r in sorted(group(rows, "depth").items()):
        if depth in (2, 4, 8, 12):
            r = sorted(r, key=lambda q: q["width"])
            ax.loglog([q["width"] for q in r], [q["nc1"] for q in r], "o-", ms=2.5, label=f"Depth {depth}")
    ax.axhline(1, ls="--", color="0.3", lw=0.7)
    ax.set(title="NC1 by width", xlabel="Width", ylabel="$S_W/S_B$", ylim=(0.1, 50))
    ax.legend(fontsize=5.5, loc="lower left")
    save(fig, "fig7")


if __name__ == "__main__":
    main()
