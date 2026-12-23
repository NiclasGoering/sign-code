"""Destroying the sign code or the magnitudes in every hidden layer (Section 5, Fig. 4)."""
import torch

from .activations import sign


def flip_signs(model, x, alpha, generator):
    """Intervention 1: a unit flips with probability alpha, i.e. it outputs phi(-z) instead of phi(z).

    The size |z| of the pre-activation is kept. The perturbed activations feed the next layer, so the errors propagate.
    """
    def act(name, z):
        flipped = torch.rand(z.shape, device=z.device, generator=generator) < alpha
        return model.phi(torch.where(flipped, -z, z))
    return model(x, act=act)


def replace_magnitudes(model, x, alpha, generator):
    """Intervention 2: a unit's magnitude is replaced by |eta|, eta ~ N(0, 1), with probability alpha.

    Projected replacement: the sign code of the clean forward pass is recorded first and enforced at every site, so the
    replaced magnitudes cannot flip signs further down. Units that are not replaced keep the magnitude they have in the
    perturbed pass. For ReLU the clean sign acts as the gate 1[z > 0]; for the other activations as the factor sgn(z).
    """
    clean = {}
    model(x, tap=lambda name, z: clean.setdefault(name, sign(z)))
    relu = model.activation == "relu"

    def act(name, z):
        if name not in clean:
            return model.phi(z)
        magnitude = z.abs() if relu else model.phi(z).abs()
        replaced = torch.rand(z.shape, device=z.device, generator=generator) < alpha
        noise = torch.randn(z.shape, device=z.device, generator=generator).abs()
        routing = (clean[name] > 0).to(z.dtype) if relu else clean[name]
        return routing * torch.where(replaced, noise, magnitude)
    return model(x, act=act)
