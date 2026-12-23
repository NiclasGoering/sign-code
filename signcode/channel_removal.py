"""Removing the sign or the magnitude channel fairly (App. G, Table 2).

A random share alpha of the units of every layer is reduced to a few bits per unit. What is lost is replaced by its
conditional expectation, estimated as a linear predictor from training data, given (i) what each reduced unit keeps and
(ii) the untouched rest of the layer. The network then runs forward from the replaced activations.

    channel "sign"        a reduced unit keeps sgn(z)                              (1 bit)
    channel "magnitude1"  it keeps whether |z| is above its median                 (1 bit)
    channel "magnitude4"  it keeps which of 16 equal-count bins |z| falls into     (4 bits)

Units are the channels of a convolutional layer and the hidden units of a ViT's MLP. The covariance is pooled over
spatial positions (tokens), the means are kept per position.
"""
import torch

from .codes import record

BINS = {"magnitude1": 2, "magnitude4": 16}


def _units_first(x, unit_dim):
    """(batch, units, positions) view of an activation."""
    x = x.movedim(unit_dim, 1)
    return x.reshape(x.shape[0], x.shape[1], -1)


class _KeptBits:
    """The mean activation of each unit (at each position) given what the channel keeps, estimated on the bank."""

    def __init__(self, z, h, channel):
        self.channel, self.shape = channel, z.shape[1:]
        z, h = z.flatten(1), h.flatten(1)
        if channel == "sign":
            on = z > 0
            overall = h.mean(0)
            mean = lambda m: torch.where(m.any(0), (h * m).sum(0) / m.sum(0).clamp_min(1), overall)  # noqa: E731
            self.table = torch.stack([mean(~on), mean(on)], 1)
        else:
            n, k = len(z), BINS[channel]
            size, order = z.abs().sort(0)
            h = h.gather(0, order)
            cut = [n * i // k for i in range(k + 1)]
            self.edges = torch.stack([size[c] for c in cut[1:-1]], 1).contiguous()
            self.table = torch.stack([h[a:b].mean(0) for a, b in zip(cut[:-1], cut[1:])], 1)

    def __call__(self, z):
        z = z.flatten(1)
        if self.channel == "sign":
            index = (z > 0).long()
        else:
            index = torch.searchsorted(self.edges, z.abs().T.contiguous()).T
        return self.table.gather(1, index.T).T.reshape(-1, *self.shape)


class LayerRemoval:
    """Linear conditional expectation of the reduced units of one site."""

    def __init__(self, z_bank, phi, channel, unit_dim=1, batch_size=128, device=None):
        """``z_bank``: pre-activations of the site on the bank (kept on the CPU if large)."""
        self.unit_dim = unit_dim
        device = device or z_bank.device
        # per-unit tables, computed in column blocks because sorting the bank needs memory
        flat = z_bank.flatten(1)
        blocks = [flat[:, i:i + 8192].to(device) for i in range(0, flat.shape[1], 8192)]
        parts = [_KeptBits(b, phi(b), channel) for b in blocks]
        self.kept = parts[0]
        self.kept.shape = z_bank.shape[1:]
        self.kept.table = torch.cat([p.table for p in parts])
        if channel != "sign":
            self.kept.edges = torch.cat([p.edges for p in parts]).contiguous()
        del blocks, parts
        # joint second moments of v = (activation, kept feature)
        first = second = 0.0
        for i in range(0, len(z_bank), batch_size):
            z = z_bank[i:i + batch_size].to(device)
            v = torch.cat([_units_first(phi(z), unit_dim), _units_first(self.kept(z), unit_dim)], 1).double()
            first = first + v.sum(0)
            second = second + torch.einsum("nap,nbp->ab", v, v)
        n, self.positions = len(z_bank), first.shape[1]
        self.units = first.shape[0] // 2
        mean = first / n
        self.covariance = second / (n * self.positions) - mean @ mean.T / self.positions
        self.ridge = 1e-4 * float(self.covariance.diagonal().mean())
        self.mean = mean.float()

    def draw(self, alpha, generator):
        """Choose which units are reduced (one set for all images) and solve for the predictor."""
        dev, shape = self.mean.device, (self.units, self.positions)
        self.reduced = (torch.rand(shape, generator=generator, device=dev) < alpha) if alpha < 1 else \
            torch.ones(shape, dtype=torch.bool, device=dev)
        maps = []
        for p in range(0, self.positions, 8):                                     # a few positions at a time
            r = self.reduced[:, p:p + 8]
            seen = torch.cat([~r, r]).T.double()                                  # h outside B, kept feature inside B
            system = self.covariance * (seen[:, :, None] * seen[:, None, :])
            system = system + torch.diag_embed(1 - seen + self.ridge * seen)
            solution = torch.linalg.solve(system, seen[:, :, None] * self.covariance[None, :, :self.units])
            maps.append((seen[:, :, None] * solution).transpose(1, 2).float())
        self.map = torch.cat(maps)                                                # (positions, units, 2 * units)

    def __call__(self, z, h):
        h_units = _units_first(h, self.unit_dim)
        v = torch.cat([h_units, _units_first(self.kept(z), self.unit_dim)], 1)
        predicted = self.mean[None, :self.units] + torch.einsum("pcq,nqp->ncp", self.map, v - self.mean)
        out = torch.where(self.reduced, predicted, h_units)
        moved = h.movedim(self.unit_dim, 1)
        return out.reshape(moved.shape).movedim(1, self.unit_dim).contiguous()


def fit(model, bank, channel, batch_size=250):
    """One LayerRemoval per activation site, fitted on ``bank`` images."""
    unit_dim = 2 if model.sites[0].endswith(".mlp") else 1                        # ViT activations are (batch, token, unit)
    removal = {}
    for site in model.sites:                                                     # one site at a time, to save memory
        z, _ = record(model, bank, [site], batch_size, lambda _, t: t.float().cpu())
        removal[site] = LayerRemoval(z[site], model.phi, channel, unit_dim, device=bank.device)
    return removal


@torch.no_grad()
def predictions(model, x, removal, batch_size=250):
    """Class predictions with the drawn units of every layer reduced to the kept channel."""
    act = lambda name, z: removal[name](z, model.phi(z))                         # noqa: E731
    return torch.cat([model(b, act=act).argmax(1) for b in x.split(batch_size)])
