"""Training loops and the recipes of App. E and F.

``fit_epochs`` trains for a number of epochs, with an optional stop at a training accuracy (Sections 3, 5 and 6).
``fit_steps`` trains for a number of steps and returns the checkpoint with the best validation loss (Section 4).
"""
import copy
import math
import random

import numpy as np
import torch
import torch.nn.functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, x, y, batch_size=1000):
    """Mean cross-entropy and accuracy in eval mode."""
    model.eval()
    loss, correct = 0.0, 0
    for a, b in zip(x.split(batch_size), y.split(batch_size)):
        logits = model(a).float()
        loss += float(F.cross_entropy(logits, b, reduction="sum"))
        correct += int((logits.argmax(1) == b).sum())
    return loss / len(y), correct / len(y)


# ---------------------------------------------------------------------------------------------- learning-rate rules
def clipped_lr(base, width, depth, width_power=0.5, low=0.1, ref_width=1024, ref_depth=6):
    """base * clip((ref_width / width)^p (ref_depth / depth)^(1/2), low, 1): the rule of the width/depth sweeps."""
    return base * min(max((ref_width / width) ** width_power * (ref_depth / depth) ** 0.5, low), 1.0)


def warmup_cosine(optimizer, total, warmup, floor=0.0):
    """Linear warm-up over ``warmup`` steps (or epochs), then cosine decay to ``floor`` times the base rate."""
    def factor(t):
        if t < warmup:
            return (t + 1) / warmup
        progress = min((t - warmup + 1) / max(total - warmup, 1), 1.0)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def mup_param_groups(model, lr, weight_decay=0.01, ref_width=128, readout_only=False):
    """AdamW parameter groups of muP for an FFNN of the given width; biases are not decayed.

    The learning rate of every weight matrix except the first is scaled by ref_width / width. With ``readout_only`` only
    the readout (weights and bias) is scaled: the variant used for the SVHN grid.
    """
    factor = ref_width / model.output_layer.in_features
    groups = []
    for name, p in model.named_parameters():
        bias = name.endswith("bias")
        if readout_only:
            scaled = name.startswith("output_layer.")
        else:
            scaled = not bias and not name.startswith("hidden_layers.0.")
        groups.append(dict(params=[p], lr=lr * (factor if scaled else 1.0), weight_decay=0.0 if bias else weight_decay))
    return groups


def split_decay(model, weight_decay):
    """Weight decay on matrices only: not on biases, norms, the [CLS] token or the position embedding."""
    decayed = lambda n, p: p.ndim >= 2 and n not in ("cls_token", "pos_embed")               # noqa: E731
    return [dict(params=[p for n, p in model.named_parameters() if decayed(n, p)], weight_decay=weight_decay),
            dict(params=[p for n, p in model.named_parameters() if not decayed(n, p)], weight_decay=0.0)]


# ---------------------------------------------------------------------------------------------- loops
def fit_epochs(model, optimizer, x, y, epochs, batch_size, seed=0, scheduler=None, transform=None, extra_loss=None,
               stop_accuracy=None, clip=None, label_smoothing=0.0, amp=True, on_epoch=None):
    """Train for ``epochs`` epochs, or until the training accuracy reaches ``stop_accuracy``.

    scheduler     a torch learning-rate scheduler, stepped after every epoch
    transform     batch augmentation, called as transform(images, generator)
    extra_loss    called as extra_loss(preactivations, labels, epoch), added to the cross-entropy (epoch is 1-based)
    on_epoch      called as on_epoch(epoch, model) after every epoch
    Returns the number of epochs trained.
    """
    device = x.device
    amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    order_rng = torch.Generator().manual_seed(1000 + seed)
    aug_rng = torch.Generator(device=device).manual_seed(2000 + seed)
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(y), generator=order_rng).to(device).split(batch_size):
            xb = x[idx] if transform is None else transform(x[idx], aug_rng)
            preactivations = []
            tap = (lambda _, z: preactivations.append(z)) if extra_loss else None
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(xb, tap=tap), y[idx], label_smoothing=label_smoothing)
            if extra_loss:
                loss = loss + extra_loss([z.float() for z in preactivations], y[idx], epoch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        if scheduler:
            scheduler.step()
        if on_epoch:
            on_epoch(epoch, model)
        if stop_accuracy is not None and evaluate(model, x, y)[1] >= stop_accuracy:
            break
    return epoch


def fit_steps(model, optimizer, x, y, x_val, y_val, steps, batch_size, eval_steps, seed=0, scheduler=None, transform=None,
              clip=None, autocast=False):
    """Train for ``steps`` steps and load the state with the best validation loss among ``eval_steps``.

    ``scheduler`` is a torch learning-rate scheduler, stepped after every step."""
    device = x.device
    order_rng = torch.Generator().manual_seed(1000 + seed)
    aug_rng = torch.Generator(device=device).manual_seed(2000 + seed)
    batch_size = min(batch_size, len(y))
    eval_steps = set(eval_steps)
    best, best_state, step = float("inf"), None, 0
    while step < steps:
        order = torch.randperm(len(y), generator=order_rng).to(device)
        for idx in order[:len(y) // batch_size * batch_size].split(batch_size):
            model.train()
            xb = x[idx] if transform is None else transform(x[idx], aug_rng)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=autocast):
                loss = F.cross_entropy(model(xb), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            if scheduler:
                scheduler.step()
            step += 1
            if step in eval_steps:
                val_loss = evaluate(model, x_val, y_val)[0]
                if val_loss < best:
                    best, best_state = val_loss, copy.deepcopy(model.state_dict())
            if step == steps:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best
