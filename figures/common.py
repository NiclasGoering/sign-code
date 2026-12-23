"""Reading the stored results and saving figures."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
RESULTS, OUT = ROOT / "results", ROOT / "figures" / "out"
FAMILY_COLORS = dict(ffnn="#0D26BF", convnet="#00A878", resnet="#FE004D", vit="#8B2FC9")
FAMILY_NAMES = dict(ffnn="FFNN", convnet="CNN", resnet="ResNet-18", vit="ViT")
MARKERS = dict(ffnn="o", convnet="^", resnet="s", vit="D")


def _number(text):
    if text == "":
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_csv(name):
    with open(RESULTS / name) as f:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_json(name):
    return json.loads((RESULTS / name).read_text())


def group(rows, *keys):
    """dict from the values of ``keys`` to the list of rows."""
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]]].append(r)
    return out


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    print(f"figures/out/{name}.pdf")
