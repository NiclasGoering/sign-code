"""The four architectures of the paper: FFNN, small conv net, ResNet and ViT.

Every model has the signature ``model(x, act=None, tap=None)``.

    act(name, z) -> h   replaces the nonlinearity at activation site ``name`` (default: the network's own).
                        All interventions on signs and magnitudes are written as such a function.
    tap(name, z)        is called with every pre-activation z and, in the ViT, with every block output.
                        This is how sign codes are read.

Parameter names follow torchvision for the ResNet.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activations import ACTIVATIONS


def _site(name, z, phi, act, tap):
    if tap is not None:
        tap(name, z)
    return phi(z) if act is None else act(name, z)


class FFNN(nn.Module):
    """Fully connected network. Activation sites: "layer1" ... "layer{depth}".

    head="xavier" is the standard parameterisation. head="mup" draws the readout with standard deviation
    sqrt(128)/width; use it together with ``train.mup_param_groups``.
    """

    def __init__(self, width, depth, activation="silu", in_dim=3072, num_classes=10, head="xavier"):
        super().__init__()
        self.activation = activation
        self.phi = ACTIVATIONS[activation]
        dims = [in_dim] + [width] * depth
        self.hidden_layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.output_layer = nn.Linear(width, num_classes)
        for layer in self.hidden_layers:
            if activation == "tanh":
                nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("tanh"))
            else:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        if head == "mup":
            nn.init.normal_(self.output_layer.weight, 0.0, math.sqrt(128) / width)
        else:
            nn.init.xavier_normal_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        self.sites = [f"layer{i + 1}" for i in range(depth)]

    def forward(self, x, act=None, tap=None):
        h = x.flatten(1)
        for name, layer in zip(self.sites, self.hidden_layers):
            h = _site(name, layer(h), self.phi, act, tap)
        return self.output_layer(h)


class ConvNet(nn.Module):
    """Six 3x3 convolutions (max-pool after every second one), a 512-unit hidden layer "fc" and the readout."""

    def __init__(self, activation="relu", num_classes=10):
        super().__init__()
        self.activation = activation
        self.phi = ACTIVATIONS[activation]
        channels = [3, 64, 64, 128, 128, 256, 256]
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in zip(channels[:-1], channels[1:]))
        self.fc = nn.Linear(256 * 4 * 4, 512)
        self.out = nn.Linear(512, num_classes)
        for m in [*self.convs, self.fc]:
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
        self.sites = [f"conv{i + 1}" for i in range(6)] + ["fc"]

    def forward(self, x, act=None, tap=None):
        for i, conv in enumerate(self.convs):
            x = _site(f"conv{i + 1}", conv(x), self.phi, act, tap)
            if i % 2 == 1:
                x = F.max_pool2d(x, 2)
        return self.out(_site("fc", self.fc(x.flatten(1)), self.phi, act, tap))


class BasicBlock(nn.Module):
    """Residual block with two sites: "<block>.branch" (after bn1) and "<block>.out" (after the addition)."""

    def __init__(self, c_in, c_out, stride, branch_scale):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.branch_scale = branch_scale
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x, name, phi, act, tap):
        h = _site(f"{name}.branch", self.bn1(self.conv1(x)), phi, act, tap)
        skip = x if self.downsample is None else self.downsample(x)
        return _site(f"{name}.out", skip + self.branch_scale * self.bn2(self.conv2(h)), phi, act, tap)


class ResNet(nn.Module):
    """CIFAR-style ResNet: 3x3 stem with stride 1, no max-pooling, four stages of basic blocks.

    ResNet(64) is ResNet-18. In the width/depth sweep, width is the width of the first stage, the blocks are
    spread over the stages in round-robin order (``resnet_layout``), and the residual branch is scaled by
    1/sqrt(number of blocks).
    """

    def __init__(self, width=64, layout=(2, 2, 2, 2), activation="relu", num_classes=10, branch_scale=1.0, in_channels=3):
        super().__init__()
        self.activation = activation
        self.phi = ACTIVATIONS[activation]
        self.conv1 = nn.Conv2d(in_channels, width, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.sites, c_in = ["stem"], width
        for s, n_blocks in enumerate(layout):
            blocks, c_out = [], width * 2 ** s
            for b in range(n_blocks):
                blocks.append(BasicBlock(c_in, c_out, 2 if (s > 0 and b == 0) else 1, branch_scale))
                self.sites += [f"layer{s + 1}.{b}.branch", f"layer{s + 1}.{b}.out"]
                c_in = c_out
            setattr(self, f"layer{s + 1}", nn.Sequential(*blocks))
        self.fc = nn.Linear(c_in, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x, act=None, tap=None):
        x = _site("stem", self.bn1(self.conv1(x)), self.phi, act, tap)
        for s in range(1, 5):
            for b, block in enumerate(getattr(self, f"layer{s}")):
                x = block(x, f"layer{s}.{b}", self.phi, act, tap)
        return self.fc(x.mean(dim=(2, 3)))


def resnet_layout(depth):
    """Distribute ``depth`` residual blocks over the four stages in round-robin order, e.g. 6 -> (2, 2, 1, 1)."""
    return tuple(depth // 4 + (s < depth % 4) for s in range(4))


def scaled_resnet(width, depth, activation="silu", num_classes=10, in_channels=3):
    """ResNet of the width/depth sweep (Fig. 2a)."""
    net = ResNet(width, resnet_layout(depth), activation, num_classes, 1 / math.sqrt(depth), in_channels)
    nn.init.normal_(net.fc.weight, 0.0, 0.01)
    nn.init.zeros_(net.fc.bias)
    return net


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_ratio * dim)
        self.fc2 = nn.Linear(mlp_ratio * dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, name, phi, act, tap):
        u = self.norm1(x)
        x = x + self.attn(u, u, u, need_weights=False)[0]
        h = _site(f"{name}.mlp", self.fc1(self.norm2(x)), phi, act, tap)
        x = x + self.drop(self.fc2(self.drop(h)))
        if tap is not None:
            tap(f"{name}.out", x)
        return x


class ViT(nn.Module):
    """Pre-norm vision transformer with a [CLS] token and learned positions.

    Activation sites are the MLP hidden layers "block{i}.mlp". The residual stream after block i is passed to
    ``tap`` as "block{i}.out"; its sign at the last block is the sign code used in the paper.
    """

    def __init__(self, dim=256, depth=6, heads=8, activation="gelu", patch=4, mlp_ratio=4, dropout=0.0, num_classes=10,
                 in_channels=3, image_size=32):
        super().__init__()
        self.activation = activation
        self.phi = ACTIVATIONS[activation]
        self.patch_embed = nn.Conv2d(in_channels, dim, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, (image_size // patch) ** 2 + 1, dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(ViTBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.sites = [f"block{i + 1}.mlp" for i in range(depth)]
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x, act=None, tap=None):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1)
        x = self.pos_drop(x + self.pos_embed)
        for i, block in enumerate(self.blocks):
            x = block(x, f"block{i + 1}", self.phi, act, tap)
        return self.head(self.norm(x)[:, 0])
