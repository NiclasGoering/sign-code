"""Fig. 6: width resolves the layer, depth separates the classes."""
import matplotlib.pyplot as plt

from common import read_json, save
from signcode.plotting import COLORS, use_paper_style

DEPTH_COLORS = {1: COLORS["red"], 4: COLORS["purple"], 12: COLORS["blue"]}


def main():
    use_paper_style()
    d = read_json("fig6_resolution_margin.json")
    fig, (a, b, c, e) = plt.subplots(1, 4, figsize=(8.4, 1.9), gridspec_kw=dict(wspace=0.42))

    nets = {r["depth"]: r for r in d["cifar10_width1024"]}
    for depth, color in DEPTH_COLORS.items():
        errors = nets[depth]["err_random_hyperplanes"]
        a.plot([int(n) for n in errors], [100 * (v - errors["8192"]) for v in errors.values()], color=color, label=f"Depth {depth}")
    a.axvline(1024, ls=":", color="0.3", lw=0.9)
    a.set(xlabel="Hyperplanes $n$", ylabel="Extra error (pp)", title="a) Error vs hyperplanes")
    a.set_xscale("log", base=2)
    a.set_xticks([4, 32, 256, 2048], ["4", "32", "256", "2k"])
    a.minorticks_off()
    a.legend()

    contrast = d["svhn_class_contrast_by_layer"]
    for depth in (4, 12):
        b.semilogy(range(1, depth + 1), contrast[f"d{depth}"]["trained"], "o-", color=DEPTH_COLORS[depth], label=f"Depth {depth}")
    b.semilogy(range(1, 13), contrast["d12"]["init"], "--", color="0.3", label="At init")
    b.set(xlabel=r"Layer $\ell$", ylabel="Class contrast $r$", title="b) Contrast vs layer", xticks=[1, 4, 8, 12])
    b.legend(loc="center right")

    margin = d["resnet18_class_margin_by_site"]
    c.plot(margin["trained"], "o-", color=COLORS["green"], label="Trained")
    c.plot(margin["shuffled_weights"], "--", color="0.3", label="Shuffled")
    c.axhline(0, color="0.3", lw=0.6)
    c.set(xlabel="Gate (ResNet-18)", ylabel="Class margin", title="c) Margin vs gate", xticks=[0, 4, 8, 12, 16])
    c.legend()

    depths = sorted(nets)
    e.plot(depths, [100 * (nets[k]["err_random_hyperplanes"]["8192"] - nets[k]["err_network"]) for k in depths], "s-",
           color=COLORS["orange"], label="8192 hyperplanes")
    e.plot(depths, [100 * (nets[k]["err_own_code"] - nets[k]["err_network"]) for k in depths], "o-", color=COLORS["cyan"],
           label="Own 1024 units")
    e.axhline(0, color="0.3", lw=0.6)
    e.set(xlabel="Depth $L$", ylabel="Error $-$ network (pp)", title="d) Gap vs depth", xticks=[1, 4, 8, 12])
    e.legend()
    save(fig, "fig6")


if __name__ == "__main__":
    main()
