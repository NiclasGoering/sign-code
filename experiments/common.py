"""Helpers shared by the experiment scripts: paths, records, and loading of saved networks."""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signcode.models import FFNN, ConvNet, ResNet, ViT, scaled_resnet  # noqa: E402

RUNS = Path(os.environ.get("SIGNCODE_RUNS", "runs"))                    # new results and checkpoints go here
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BUILDERS = dict(ffnn=FFNN, convnet=ConvNet, resnet=ResNet, scaled_resnet=scaled_resnet, vit=ViT)


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(path)


def save_network(path, model, kind, kwargs, **info):
    """Store the weights together with what is needed to rebuild the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(kind=kind, kwargs=kwargs, state={k: v.cpu() for k, v in model.state_dict().items()}, info=info), path)


def load_network(path, device=DEVICE):
    """-> (model in eval mode, info)"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = BUILDERS[ck["kind"]](**ck["kwargs"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck["info"]
