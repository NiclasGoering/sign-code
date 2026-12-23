"""Statistics of a layer and its sign code (Section 7, Apps. B.2, I, J and K)."""
import torch
import torch.nn.functional as F

from .activations import sign


# ------------------------------------------------------------------------- resolution: random hyperplanes (Fig. 6a, d)
@torch.no_grad()
def random_hyperplane_codes(bank, queries, n, seed, block=512):
    """Read a layer with n random hyperplanes instead of its own units.

    ``bank`` and ``queries`` are pre-activations. Directions are Gaussian. Each offset is a quantile of the projected
    bank, chosen so that the hyperplane is active as often as a randomly drawn unit of the layer. Returns {-1, +1} codes
    (int8) of the bank and of the queries.
    """
    g = torch.Generator().manual_seed(seed)
    dev, (m, width) = bank.device, bank.shape
    directions = torch.randn(width, n, generator=g).to(dev)
    unit = torch.randint(0, width, (n,), generator=g).to(dev)
    activity = (bank > 0).float().mean(0)[unit]
    position = ((1 - activity) * (m - 1)).round().long()
    bank_code, query_code = [], []
    for j in range(0, n, block):
        p = bank @ directions[:, j:j + block]
        a = activity[j:j + block]
        ordered = p.sort(0).values
        offset = ordered.gather(0, position[None, j:j + block])[0]
        offset = torch.where(a <= 0, ordered[-1] + 1, offset)          # units that never fire
        offset = torch.where(a >= 1, ordered[0] - 1, offset)           # units that always fire
        bank_code.append(sign(p - offset).to(torch.int8))
        query_code.append(sign(queries @ directions[:, j:j + block] - offset).to(torch.int8))
    return torch.cat(bank_code, 1), torch.cat(query_code, 1)


# ------------------------------------------------------------------------- separation of the classes (Fig. 6b, c)
@torch.no_grad()
def class_scatter(x, labels, num_classes=10):
    """Class means, between-class scatter S_B = sum_c p_c |mu_c - mu|^2 and within-class scatter S_W = E |x - mu_y|^2."""
    x = x.double()
    y = F.one_hot(labels, num_classes).double()
    count = y.sum(0)
    means = (y.T @ x) / count.clamp_min(1)[:, None]
    p = count / count.sum()
    s_b = float((p[:, None] * (means - p @ means).square()).sum())
    s_w = float(x.square().sum() / len(x) - (p * means.square().sum(1)).sum())
    return means, s_b, s_w


def class_contrast(code, labels, num_classes=10):
    """r = S_B / S_W of the 0/1 sign code."""
    _, s_b, s_w = class_scatter((code > 0).float(), labels, num_classes)
    return s_b / max(s_w, 1e-300)


@torch.no_grad()
def class_margin(query_code, query_labels, bank_code, bank_labels):
    """Median over queries of (d_other - d_same) / (d_other + d_same), with d the Hamming distance to the nearest bank
    code of another class and of the query's own class."""
    distance = (bank_code.shape[1] - query_code.float() @ bank_code.float().T) / 2
    same = query_labels[:, None] == bank_labels[None, :]
    d_same = distance.masked_fill(~same, float("inf")).min(1).values
    d_other = distance.masked_fill(same, float("inf")).min(1).values
    return float(((d_other - d_same) / (d_other + d_same).clamp_min(1)).median())


# ------------------------------------------------------------------------- neural collapse (Fig. 7)
@torch.no_grad()
def neural_collapse(features, labels, readout, test_features, test_labels, num_classes=10):
    """The four neural-collapse diagnostics of the last hidden activations.

    nc1  S_W / S_B                                                                   (collapse: -> 0)
    nc2  |mean cosine between centred class means + 1 / (C - 1)|                     (collapse: -> 0)
    nc3  mean cosine between readout weights and centred class means                 (collapse: -> 1)
    nc4  test accuracy of the nearest-class-mean classifier                          (collapse: -> network accuracy)
    """
    means, s_b, s_w = class_scatter(features, labels, num_classes)
    centred = F.normalize(means - features.double().mean(0), dim=1)
    cosines = (centred @ centred.T)[~torch.eye(num_classes, dtype=torch.bool, device=means.device)]
    ncm = torch.cdist(test_features.double(), means).argmin(1)
    return dict(nc1=s_w / s_b, nc2=abs(float(cosines.mean()) + 1 / (num_classes - 1)),
                nc3=float((F.normalize(readout.double(), dim=1) * centred).sum(1).mean()),
                nc4=float((ncm == test_labels).float().mean()))


@torch.no_grad()
def sign_purity(code, labels):
    """Fraction of points whose exact code is shared only with points of the same class."""
    _, cell = torch.unique(code, dim=0, return_inverse=True)
    n_cells = int(cell.max()) + 1
    low = torch.full((n_cells,), 10 ** 6, device=labels.device).scatter_reduce_(0, cell, labels, "amin")
    high = torch.full((n_cells,), -1, device=labels.device).scatter_reduce_(0, cell, labels, "amax")
    return float((low == high)[cell].float().mean())


# ------------------------------------------------------------------------- rotating a layer (App. J)
def haar_rotation(n, seed):
    """Random orthogonal matrix from the Haar measure."""
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()


def rotated_activation(phi, rotation, unit_dim=1):
    """h = Q^T phi(Q z) along the unit axis: every distance and angle of z is kept, the units are not."""
    def act(z):
        z = z.movedim(unit_dim, -1)
        return (phi(z @ rotation.T) @ rotation).movedim(-1, unit_dim).contiguous()
    return act


# ------------------------------------------------------------------------- activation asymmetry (App. K)
@torch.no_grad()
def activation_asymmetry(z, phi):
    """Per unit, the mean magnitude |phi(z)| given an active and an inactive sign, and
    delta = (mu(+1) - mu(-1)) / (mu(+1) + mu(-1)) (Eq. 18), set to 0 where both means vanish."""
    magnitude, active = phi(z).abs(), z > 0
    mu_pos = (magnitude * active).sum(0) / active.sum(0).clamp_min(1)
    mu_neg = (magnitude * ~active).sum(0) / (~active).sum(0).clamp_min(1)
    total = mu_pos + mu_neg
    delta = torch.where(total > 0, (mu_pos - mu_neg) / total.clamp_min(1e-30), torch.zeros_like(total))
    return mu_pos, mu_neg, delta
