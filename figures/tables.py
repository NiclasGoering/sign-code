"""Print the paper's tables and summary numbers from the stored results.

Table 2 (App. G), the vote-stability table (App. I.2), the rotation summary (App. J), and the headline numbers of
Sections 3 to 6.
"""
import numpy as np

from common import group, read_csv
from fig3 import ladder_exponents, learning_curves

ROW = "{:<20}" + "{:>9}" * 9


def main():
    print("Table 2: share of unchanged predictions; a unit keeps its sign (S), 1 bit (M1) or 4 bits (M4) of magnitude")
    print(ROW.format("alpha", *[a for a in (0.2, 0.5, 1) for _ in range(3)]))
    print(ROW.format("", *["S", "M1", "M4"] * 3))
    for (family, activation), r in group(read_csv("table2_channel_removal.csv"), "family", "activation").items():
        cells = [f"{q[k]:.2f}" for q in sorted(r, key=lambda q: q["alpha"]) for k in ("sign", "magnitude1", "magnitude4")]
        print(ROW.format(f"{family} {activation}", *cells))

    print("\nApp. I.2: sign-kNN error and its two upper bounds (network means, %)")
    for family, r in group(read_csv("appendix_vote_stability.csv"), "family").items():
        mean = {k: 100 * np.mean([q[k] for q in r]) for k in ("sign_error", "bound_t", "bound_tau")}
        print(f"  {family:<20}{len(r):>4} networks   error {mean['sign_error']:.2f}   U_t {mean['bound_t']:.2f}"
              f"   U_tau {mean['bound_tau']:.2f}")

    print("\nApp. J: rotating one layer (change of test error)")
    rows = read_csv("appendix_rotation.csv")
    for family, r in group(rows, "family").items():
        print(f"  {family:<10}{len(r):>4} layers   network: median {np.median([q['network_error_change'] for q in r]):+.2f}"
              f"   sign-kNN on the layer: max {max(q['code_error_change'] for q in r):+.3f}")

    print("\nSection 3: |sign-kNN - network| accuracy over the 540 networks of Fig. 2b")
    gaps = [abs(r["sign_knn_acc"] - r["test_acc"]) for r in read_csv("fig2b_sufficiency.csv")]
    print(f"  mean {np.mean(gaps):.4f}, median {np.median(gaps):.4f}, max {max(gaps):.4f}")

    print("\nSection 4")
    rows = read_csv("fig3_ladders.csv")
    ratios = [r["nll_code"] / r["nll_network"] for r in rows if r["nll_code"] is not None]
    print(f"  calibrated NLL, code / network: {len(ratios)} networks, {min(ratios):.2f} to {max(ratios):.2f}")
    exponents = ladder_exponents(rows)
    r = [c / n for n, c, _ in exponents.values()]
    print(f"  exponent, code / network: {len(r)} ladders, {min(r):.2f} to {max(r):.2f}")
    r = [c / n for n, c in learning_curves().values()]
    print(f"  the same on {len(r)} learning curves of Fig. 2b: within 15% on {sum(abs(q - 1) <= .15 for q in r)}")

    print("\nSection 5: accuracy points lost when every magnitude is replaced (alpha = 1, mean over seeds)")
    r = group(read_csv("fig4_interventions.csv"), "family", "activation", "intervention", "alpha")
    mean = lambda *key: 100 * np.mean([q["test_acc"] for q in r[key]])                                # noqa: E731
    for family in ("ffnn", "resnet"):
        lost = {a: mean(family, a, "replace_magnitudes", 0) - mean(family, a, "replace_magnitudes", 1)
                for a in ("relu", "silu", "gelu", "tanh")}
        print(f"  {family:<7}", "  ".join(f"{a} {v:.1f}" for a, v in lost.items()))

    print("\nApp. B.2 (Fig. 7)")
    r = read_csv("fig7_neural_collapse.csv")
    good = [q for q in r if q["test_acc"] > 0.75]
    print(f"  NC1 > 1 in {sum(q['nc1'] > 1 for q in r)} of {len(r)} networks; NC3 < 0.6 in {np.mean([q['nc3'] < .6 for q in r]):.0%};"
          f" NCM accuracy {np.median([q['nc4'] for q in good]):.2f} against {np.median([q['test_acc'] for q in good]):.2f}"
          f" in the {len(good)} networks above 75%")


if __name__ == "__main__":
    main()
