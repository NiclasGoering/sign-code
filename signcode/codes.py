"""Reading sign codes from a network (App. B.1, D and F of the paper)."""
import torch
import torch.nn.functional as F

from .activations import sign
from .models import ResNet, ViT


@torch.no_grad()
def record(model, x, names, batch_size=500, reduce=None):
    """Run the model in eval mode and collect the tapped tensors ``names``.

    Returns (dict name -> tensor, logits). ``reduce(name, z)`` is applied batch by batch, e.g. to pool or to take
    signs before storing.
    """
    model.eval()
    store, logits = {n: [] for n in names}, []

    def tap(name, z):
        if name in store:
            store[name].append(z if reduce is None else reduce(name, z))

    for batch in x.split(batch_size):
        logits.append(model(batch, tap=tap).float())
    return {n: torch.cat(v) for n, v in store.items()}, torch.cat(logits)


def last_layer_values(model, x, batch_size=500, pooled=True):
    """The real numbers whose signs form the last-layer code, and the logits.

    FFNN, ConvNet  pre-activation of the last hidden layer.
    ResNet         pooled=True (Sections 3 and 5-7): activations inside the last block's branch and at its output, each
                   average-pooled to 2x2, giving 2 * C * 4 values. pooled=False (Section 4): the pre-activation at the
                   output of the last block, all channels and positions.
    ViT            residual stream after the last block at the [CLS] token and the first patch token.
    """
    if isinstance(model, ViT):
        names = [f"block{len(model.blocks)}.out"]
        values, logits = record(model, x, names, batch_size, lambda _, z: z[:, :2].flatten(1).float())
    elif isinstance(model, ResNet) and pooled:
        names = model.sites[-2:]
        values, logits = record(model, x, names, batch_size,
                                lambda _, z: F.adaptive_avg_pool2d(model.phi(z).float(), 2).flatten(1))
    else:
        names = model.sites[-1:]
        values, logits = record(model, x, names, batch_size, lambda _, z: z.flatten(1).float())
    return torch.cat([values[n] for n in names], 1), logits


def last_layer_code(model, x, batch_size=500, pooled=True):
    """Last-layer sign code in {-1, +1} (int8) and the logits."""
    values, logits = last_layer_values(model, x, batch_size, pooled)
    return sign(values).to(torch.int8), logits


def all_layer_code(model, x, batch_size=500):
    """Concatenated sign code of every activation site (int8)."""
    codes, _ = record(model, x, model.sites, batch_size, lambda _, z: sign(z).flatten(1).to(torch.int8))
    return torch.cat([codes[n] for n in model.sites], 1)
