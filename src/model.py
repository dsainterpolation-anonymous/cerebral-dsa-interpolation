"""The NeRV decoder: maps a time t in [0, 1] to a whole single-channel frame."""

import math

import torch
import torch.nn as nn


# Sines and cosines of t at geometric frequencies.
class PositionalEncoding(nn.Module):

    # Frequencies pi * b^k for k < levels.
    def __init__(self, b=1.25, levels=80):
        super().__init__()
        self.register_buffer("freqs", b ** torch.arange(levels) * math.pi)
        self.out_dim = 2 * levels

    # (B,) times -> (B, 2 * levels) features.
    def forward(self, t):
        x = t[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(x), torch.cos(x)], dim=1)


# Fastest time-code frequency (rad/s) on a run of `span` seconds.
def top_frequency(span, levels, base=1.25):
    return math.pi * base ** (levels - 1) / float(span)


# Most encoding levels whose fastest frequency stays at or below omega_max (rad/s).
def time_levels(span, base=1.25, omega_max=1.0, tol=1e-9):
    ratio = float(omega_max) * float(span) / math.pi
    if ratio <= 1.0:
        return 1
    return 1 + int(math.floor(math.log(ratio) / math.log(base) + tol))


# Conv -> PixelShuffle upsampling -> GELU.
class NeRVBlock(nn.Module):

    # A block that upsamples by `stride`.
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * stride * stride, 3, 1, 1)
        self.up = nn.PixelShuffle(stride) if stride > 1 else nn.Identity()
        self.act = nn.GELU()

    # Apply the block.
    def forward(self, x):
        return self.act(self.up(self.conv(x)))


# Upscale factors (each at most 5) taking base to target.
def factorise(target, base, max_factor=5):
    if target % base != 0:
        raise ValueError(f"{target} is not a multiple of {base}")
    ratio, factors = target // base, []
    while ratio > 1:
        f = next((k for k in range(max_factor, 1, -1) if ratio % k == 0), None)
        if f is None:
            raise ValueError(f"cannot factorise {target}/{base} with factors <= {max_factor}")
        factors.append(f)
        ratio //= f
    return factors


# The NeRV: time -> (B, 1, H, W) frame, plus a learned static image.
class NeRV(nn.Module):

    # Stem MLP, upsampling blocks and one output head.
    def __init__(self, size=(512, 512), base=8, fc_dim=112, stem_dim=512,
                 stem_layers=2, expansion=1.0, reduction=2, lower_width=12,
                 pe_base=1.25, pe_levels=80):
        super().__init__()
        if size[0] != size[1]:
            raise ValueError("square outputs only; resize beforehand")
        self.size, self.base, self.fc_dim = size, base, fc_dim
        self.pe = PositionalEncoding(pe_base, pe_levels)
        # the static image, added after the sigmoid: it carries fine
        # background detail and adds nothing to the time derivative
        self.static = nn.Parameter(torch.zeros(1, 1, *size))

        dims = ([self.pe.out_dim] + [stem_dim] * stem_layers
                + [base * base * fc_dim])
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.GELU()]
        self.stem = nn.Sequential(*layers)

        strides = factorise(size[0], base)
        chans, ch = [], fc_dim
        for i, s in enumerate(strides):
            ch = (int(ch * expansion) if i == 0
                  else max(ch // reduction, lower_width))
            chans.append(ch)
        self.blocks, ch = nn.ModuleList(), fc_dim
        for s, new_ch in zip(strides, chans):
            self.blocks.append(NeRVBlock(ch, new_ch, s))
            ch = new_ch
        self.heads = nn.ModuleList([nn.Conv2d(chans[-1], 1, 1)])

    # (B,) times in [0, 1] -> (B, 1, H, W) frames.
    def forward(self, t):
        x = self.stem(self.pe(t))
        x = x.view(-1, self.fc_dim, self.base, self.base)
        for blk in self.blocks:
            x = blk(x)
        out = torch.sigmoid(self.heads[0](x))
        return out + self.static


# Start the output at the targets' mean (head bias = logit(mean)).
def start_output(model, mean, clamp=1e-4):
    m = min(max(float(mean), clamp), 1 - clamp)
    with torch.no_grad():
        model.heads[0].bias.fill_(math.log(m / (1 - m)))
    return model


# A NeRV from the config's model section.
def build(m):
    return NeRV(size=tuple(m["size"]), base=m["base"], fc_dim=m["fc_dim"],
                stem_dim=m["stem_dim"], stem_layers=m["stem_layers"],
                expansion=m["expansion"], reduction=m["reduction"],
                lower_width=m["lower_width"], pe_base=m["pe_base"],
                pe_levels=m["pe_levels"])
