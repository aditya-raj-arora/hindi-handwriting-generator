"""The generator: a U-Net on VAE latents, told which word and which writer.

Trained with flow matching: x_t = (1 - t) * latent + t * noise, and the network
predicts noise - latent. Sampling walks from noise (t = 1) back to a latent (t = 0).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from hhw.text_encoder import TextEncoder

LATENT = (4, 8, 32)


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Residual(nn.Module):
    def __init__(self, c_in, c_out, c_emb, dropout):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(c_emb, 2 * c_out)
        self.norm2, self.drop = nn.GroupNorm(32, c_out), nn.Dropout(dropout)
        self.conv2 = zero(nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, 1)
        h = F.silu(self.norm2(h) * (1 + scale) + shift)
        return self.skip(x) + self.conv2(self.drop(h))


class Attention(nn.Module):
    def __init__(self, c, c_context, heads):
        super().__init__()
        self.heads = heads
        self.q, self.kv = nn.Linear(c, c), nn.Linear(c_context, 2 * c)
        self.out = nn.Linear(c, c)

    def forward(self, x, context, mask=None):
        def split(y):
            return y.unflatten(2, (self.heads, -1)).transpose(1, 2)
        k, v = self.kv(context).chunk(2, 2)
        mask = None if mask is None else mask[:, None, None]
        y = F.scaled_dot_product_attention(split(self.q(x)), split(k), split(v), attn_mask=mask)
        return self.out(y.transpose(1, 2).flatten(2))


class Attend(nn.Module):
    """Image positions look at each other, then at the text."""

    def __init__(self, c, c_text, shape, heads=8):
        super().__init__()
        self.norm_in = nn.GroupNorm(32, c)
        self.position = nn.Parameter(torch.randn(shape[0] * shape[1], c) * 0.02)
        self.norm1, self.self_attention = nn.LayerNorm(c), Attention(c, c, heads)
        self.norm2, self.text_attention = nn.LayerNorm(c), Attention(c, c_text, heads)
        self.norm3 = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, 4 * c), nn.GELU(), nn.Linear(4 * c, c))
        self.out = zero(nn.Linear(c, c))

    def forward(self, x, text, mask):
        h = self.norm_in(x).flatten(2).transpose(1, 2) + self.position
        y = self.norm1(h)
        h = h + self.self_attention(y, y)
        h = h + self.text_attention(self.norm2(h), text, mask)
        h = h + self.mlp(self.norm3(h))
        return x + self.out(h).transpose(1, 2).reshape(x.shape)


class Stage(nn.Module):
    def __init__(self, c_in, c_out, c_emb, c_text, shape, dropout):
        super().__init__()
        self.residual = Residual(c_in, c_out, c_emb, dropout)
        self.attend = Attend(c_out, c_text, shape)

    def forward(self, x, emb, text, mask):
        return self.attend(self.residual(x, emb), text, mask)


class Generator(nn.Module):
    def __init__(self, text_input, channels=(256, 512), c_text=384, writers=12, blocks=2, dropout=0.0):
        super().__init__()
        c0, c1 = channels
        c_emb = 4 * c0
        full, half = LATENT[1:], (LATENT[1] // 2, LATENT[2] // 2)
        args = (c_emb, c_text)
        self.text = TextEncoder(text_input, c_text)
        self.writer = nn.Embedding(writers + 1, c_emb)  # 0 means no writer given
        self.time = nn.Sequential(nn.Linear(c0, c_emb), nn.SiLU(), nn.Linear(c_emb, c_emb))
        self.conv_in = nn.Conv2d(LATENT[0], c0, 3, padding=1)
        self.down0 = nn.ModuleList(Stage(c0, c0, *args, full, dropout) for _ in range(blocks))
        self.shrink = nn.Conv2d(c0, c0, 3, stride=2, padding=1)
        self.down1 = nn.ModuleList(Stage(c0 if i == 0 else c1, c1, *args, half, dropout) for i in range(blocks))
        self.middle = Stage(c1, c1, *args, half, dropout)
        self.up1 = nn.ModuleList(Stage(2 * c1, c1, *args, half, dropout) for _ in range(blocks))
        self.grow = nn.Conv2d(c1, c0, 3, padding=1)
        self.up0 = nn.ModuleList(Stage(2 * c0, c0, *args, full, dropout) for _ in range(blocks))
        self.norm_out, self.conv_out = nn.GroupNorm(32, c0), zero(nn.Conv2d(c0, LATENT[0], 3, padding=1))

    def time_embedding(self, t):
        half = self.time[0].in_features // 2
        angles = 1000 * t[:, None] * torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        return self.time(torch.cat([angles.cos(), angles.sin()], 1))

    def forward(self, x, t, text, mask, writer):
        emb = self.time_embedding(t) + self.writer(writer)
        x, kept = self.conv_in(x), []
        for stage in self.down0:
            x = stage(x, emb, text, mask)
            kept.append(x)
        x = self.shrink(x)
        for stage in self.down1:
            x = stage(x, emb, text, mask)
            kept.append(x)
        x = self.middle(x, emb, text, mask)
        for stage in self.up1:
            x = stage(torch.cat([x, kept.pop()], 1), emb, text, mask)
        x = self.grow(F.interpolate(x, scale_factor=2.0, mode="nearest"))
        for stage in self.up0:
            x = stage(torch.cat([x, kept.pop()], 1), emb, text, mask)
        return self.conv_out(F.silu(self.norm_out(x)))


def flow_loss(net, latents, prepared, writer, drop_text=0.1, drop_writer=0.1):
    n, dev = len(latents), latents.device
    t = torch.randn(n, device=dev).sigmoid()  # more practice at middle noise levels
    noise = torch.randn_like(latents)
    x = torch.lerp(latents, noise, t[:, None, None, None])
    text, mask = net.text(prepared, torch.rand(n, device=dev) < drop_text)
    writer = torch.where(torch.rand(n, device=dev) < drop_writer, 0, writer)
    return F.mse_loss(net(x, t, text, mask, writer).float(), noise - latents)


@torch.no_grad()
def sample(net, prepared, writer, steps=30, guidance=2.0, generator=None):
    """Latents for the given words and writers. guidance > 1 follows the text more strictly."""
    n, dev = len(writer), writer.device
    x = torch.randn(n, *LATENT, device=dev, generator=generator)
    fast = {"device_type": dev.type, "dtype": torch.bfloat16, "enabled": dev.type == "cuda"}
    with torch.autocast(**fast):
        text, mask = net.text(prepared, torch.zeros(n, dtype=torch.bool, device=dev))
        free, free_mask = net.text(prepared, torch.ones(n, dtype=torch.bool, device=dev))
    both, both_mask = torch.cat([text, free]), torch.cat([mask, free_mask])

    def velocity(x, t):
        with torch.autocast(**fast):
            v = net(x.repeat(2, 1, 1, 1), t.expand(2 * n), both, both_mask, writer.repeat(2)).float()
        with_text, without = v.chunk(2)
        return without + guidance * (with_text - without)

    times = torch.linspace(1, 0, steps + 1, device=dev)
    for now, after in zip(times[:-1], times[1:]):
        v = velocity(x, now)
        guess = x + (after - now) * v
        if after > 0:  # Heun's method: average the slope at both ends
            v = (v + velocity(guess, after)) / 2
            guess = x + (after - now) * v
        x = guess
    return x
