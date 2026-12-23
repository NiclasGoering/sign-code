"""Plot style and colours of the paper's figures."""
import matplotlib as mpl
import matplotlib.pyplot as plt

COLORS = dict(red="#FE004D", blue="#0D26BF", orange="#FF6B35", cyan="#00B4C8", purple="#8B2FC9", yellow="#E8D020",
              green="#00A878", grey="#404040", light_blue="#8FD3FF")
ACTIVATION_COLORS = dict(relu=COLORS["red"], silu=COLORS["blue"], gelu=COLORS["green"], tanh=COLORS["purple"])


def use_paper_style(scale=1.0):
    """Computer Modern fonts, ticks inside on all four sides. ``scale`` multiplies fonts and line widths."""
    plt.style.use("default")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 8 * scale, "axes.titlesize": 9 * scale, "axes.labelsize": 9 * scale,
        "xtick.labelsize": 7.5 * scale, "ytick.labelsize": 7.5 * scale, "legend.fontsize": 7 * scale,
        "axes.linewidth": 0.7 * scale, "lines.linewidth": 1.3 * scale, "lines.markersize": 3.5 * scale,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "legend.frameon": False, "legend.handlelength": 1.3, "savefig.bbox": "tight", "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
