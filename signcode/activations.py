"""Activations and the sign convention used throughout the paper."""
import torch
import torch.nn.functional as F

ACTIVATIONS = {"relu": F.relu, "silu": F.silu, "gelu": F.gelu, "tanh": torch.tanh}


def sign(z):
    """Sign code of a tensor, in {-1, +1}, with sgn(0) = -1.

    All four activations preserve the sign of the pre-activation z, so the code can be read before or after
    the nonlinearity. We read it from z: GELU(z) underflows to exactly 0 for z below about -5.
    """
    return torch.where(z > 0, torch.ones_like(z), -torch.ones_like(z))
