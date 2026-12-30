"""The Stable Diffusion image autoencoder (f=8, 4 latent channels) in plain PyTorch.

Module names follow the published weight files, so they load with strict=True.
"""

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

CHANNELS = (128, 256, 512, 512)


def norm(c):
    return nn.GroupNorm(32, c, eps=1e-6)


class Resnet(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.norm1, self.conv1 = norm(c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2, self.conv2 = norm(c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        if c_in != c_out:
            self.conv_shortcut = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + (self.conv_shortcut(x) if hasattr(self, "conv_shortcut") else x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.group_norm = norm(c)
        self.query, self.key, self.value, self.proj_attn = (nn.Linear(c, c) for _ in range(4))

    def forward(self, x):
        y = self.group_norm(x).flatten(2).mT
        y = F.scaled_dot_product_attention(self.query(y), self.key(y), self.value(y))
        return x + self.proj_attn(y).mT.reshape(x.shape)


class Resample(nn.Module):
    def __init__(self, c, down):
        super().__init__()
        self.down = down
        self.conv = nn.Conv2d(c, c, 3, stride=2) if down else nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        if self.down:
            return self.conv(F.pad(x, (0, 1, 0, 1)))
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Block(nn.Module):
    def __init__(self, c_in, c_out, n, resample):
        super().__init__()
        self.resnets = nn.ModuleList(Resnet(c_in if i == 0 else c_out, c_out) for i in range(n))
        if resample:
            name = "downsamplers" if resample == "down" else "upsamplers"
            setattr(self, name, nn.ModuleList([Resample(c_out, resample == "down")]))

    def forward(self, x):
        for layer in self.resnets:
            x = layer(x)
        for layer in (*getattr(self, "downsamplers", ()), *getattr(self, "upsamplers", ())):
            x = layer(x)
        return x


class Middle(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.resnets = nn.ModuleList([Resnet(c, c), Resnet(c, c)])
        self.attentions = nn.ModuleList([Attention(c)])

    def forward(self, x):
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, CHANNELS[0], 3, padding=1)
        c_ins = (CHANNELS[0], *CHANNELS[:-1])
        self.down_blocks = nn.ModuleList(
            Block(a, b, 2, "down" if i < 3 else None) for i, (a, b) in enumerate(zip(c_ins, CHANNELS)))
        self.mid_block = Middle(CHANNELS[-1])
        self.conv_norm_out, self.conv_out = norm(CHANNELS[-1]), nn.Conv2d(CHANNELS[-1], 8, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        return self.conv_out(F.silu(self.conv_norm_out(self.mid_block(x))))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        outs = CHANNELS[::-1]
        c_ins = (outs[0], *outs[:-1])
        self.conv_in = nn.Conv2d(4, outs[0], 3, padding=1)
        self.mid_block = Middle(outs[0])
        self.up_blocks = nn.ModuleList(
            Block(a, b, 3, "up" if i < 3 else None) for i, (a, b) in enumerate(zip(c_ins, outs)))
        self.conv_norm_out, self.conv_out = norm(outs[-1]), nn.Conv2d(outs[-1], 3, 3, padding=1)

    def forward(self, z):
        x = self.mid_block(self.conv_in(z))
        for block in self.up_blocks:
            x = block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class VAE(nn.Module):
    """Works on grayscale images in [-1, 1], shape (n, 1, h, w), h and w divisible by 8."""

    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()
        self.quant_conv, self.post_quant_conv = nn.Conv2d(8, 8, 1), nn.Conv2d(4, 4, 1)

    @classmethod
    def from_file(cls, path):
        renames = {"to_q.": "query.", "to_k.": "key.", "to_v.": "value.", "to_out.0.": "proj_attn."}
        state = {}
        for name, value in load_file(path).items():
            for new, old in renames.items():
                name = name.replace(new, old)
            state[name] = value
        vae = cls()
        vae.load_state_dict(state, strict=True)
        return vae.eval()

    def encode(self, x):
        """Mean of the latent distribution (unscaled)."""
        return self.quant_conv(self.encoder(x.expand(-1, 3, -1, -1))).chunk(2, dim=1)[0]

    def decode(self, z):
        return self.decoder(self.post_quant_conv(z)).mean(1, keepdim=True).clamp(-1, 1)

    @torch.no_grad()
    def to_uint8(self, z, batch_size=64):
        """Decode unscaled latents to uint8 images (n, h, w)."""
        with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.device.type == "cuda"):
            y = torch.cat([self.decode(b) for b in z.split(batch_size)]).float()
        return ((y[:, 0] + 1) * 127.5).round().byte()
