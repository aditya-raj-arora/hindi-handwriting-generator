"""CRNN + CTC word recogniser: a CNN reads columns, an LSTM adds context.

It outputs Unicode characters rather than aksharas, so it can spell aksharas that
never occur in training.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn


class Residual(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out))
        self.skip = nn.Conv2d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class Recogniser(nn.Module):
    """uint8 images (n, 64, 256) -> log-probabilities (64 steps, n, characters + blank)."""

    def __init__(self, characters: str, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.characters = characters
        self.cnn = nn.Sequential(
            # One light layer at full size, so dots are seen before any shrinking
            nn.Conv2d(1, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),  # 32 x 128
            Residual(32, 64), nn.MaxPool2d(2),  # 16 x 64
            Residual(64, 128), Residual(128, 128), nn.MaxPool2d((2, 1)),  # 8 x 64
            Residual(128, 256), Residual(256, 256), nn.MaxPool2d((2, 1)),  # 4 x 64
            nn.Dropout2d(dropout / 2))
        self.squeeze = nn.Sequential(nn.Linear(256 * 4, 2 * hidden), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(2 * hidden, hidden, num_layers=2, bidirectional=True, dropout=dropout)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, len(characters) + 1))

    def forward(self, ink):
        x = self.cnn(ink[:, None])
        x = self.squeeze(x.flatten(1, 2).permute(2, 0, 1))
        return self.out(self.lstm(x)[0]).float().log_softmax(2)

    def encode(self, texts):
        """Targets for CTC: all labels joined, and their lengths. 0 is the blank."""
        index = {c: i + 1 for i, c in enumerate(self.characters)}
        return (torch.tensor([index[c] for t in texts for c in t]),
                torch.tensor([len(t) for t in texts]))

    def decode(self, log_probs):
        """Most likely character per step, repeats merged, blanks dropped."""
        best = log_probs.argmax(2).T.tolist()
        return ["".join(self.characters[c - 1] for c, before in zip(row, [0, *row]) if c and c != before)
                for row in best]


def to_ink(images):
    """uint8 grayscale -> 0 for paper, about 1 for dark ink, whatever the paper shade."""
    x = images.float()
    paper = x.flatten(1).median(1).values[:, None, None]
    return ((paper - x) / 100).clamp(-0.5, 2)


def augment(ink, max_angle=2.0, max_shear=0.25, min_scale=0.75, wobble=1.0):
    """Random shrink, slant, rotation, shift, wobble, pen strength and noise.

    Nothing is flipped or cut off: the moved writing box is always placed fully
    inside the image, with room for the wobble.
    """
    n, h, w = ink.shape
    dev = ink.device

    def rand(low, high):
        return torch.rand(n, device=dev) * (high - low) + low

    angle, shear = torch.deg2rad(rand(-max_angle, max_angle)), rand(-max_shear, max_shear)
    sx, sy = rand(min_scale, 1.0), rand(min_scale, 1.0)
    # Forward matrix, writing box -> output pixels: rotation * slant * scale
    cos, sin = angle.cos(), angle.sin()
    a = torch.stack([torch.stack([cos * sx, (cos * shear - sin) * sy], 1),
                     torch.stack([sin * sx, (sin * shear + cos) * sy], 1)], 1)
    # Writing starts at the left; its right end is the last column holding ink
    columns = (ink > 0.15).any(1)
    right = (columns * torch.arange(1, w + 1, device=dev)).amax(1).clamp(min=8).float()
    zero = torch.zeros(n, device=dev)
    corners = torch.stack([torch.stack([x, zero + y], 1) for x in (zero, right) for y in (0, h)], 2)
    moved = a @ corners
    low, size = moved.amin(2), moved.amax(2) - moved.amin(2)
    room = torch.tensor([w, h], device=dev) - 2 * (wobble + 1)
    fit = (room / size).amin(1).clamp(max=1)
    a, low, size = a * fit[:, None, None], low * fit[:, None], size * fit[:, None]
    shift = torch.rand(n, 2, device=dev) * (room - size).clamp(min=0) + wobble + 1 - low

    # For every output pixel, where to read from
    ys, xs = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    out = torch.stack([xs, ys], 2).expand(n, h, w, 2)
    bend = F.interpolate(torch.rand(n, 2, 4, 12, device=dev) * 2 - 1, (h, w), mode="bicubic").clamp(-1, 1)
    out = out + wobble * bend.permute(0, 2, 3, 1) - shift[:, None, None]
    source = out @ torch.linalg.inv(a.float()).mT[:, None]
    grid = source / torch.tensor([w, h], device=dev) * 2 - 1
    x = F.grid_sample(ink[:, None], grid, padding_mode="zeros", align_corners=False)[:, 0]
    x = x * rand(0.7, 1.3)[:, None, None]
    return x + torch.randn_like(x) * rand(0, 0.06)[:, None, None]


def load_recogniser(config_path):
    """The trained recogniser, ready to read."""
    cfg = yaml.safe_load(open(config_path))
    result = json.loads((Path(cfg["out_dir"]) / "result.json").read_text(encoding="utf-8"))
    net = Recogniser(result["characters"], cfg["hidden"], cfg["dropout"])
    net.load_state_dict(torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)["objects"]["net"])
    return net.cuda().eval()


@torch.no_grad()
def read_words(net, images, batch_size=512):
    """Text read from uint8 images (n, 64, 256)."""
    net.eval()
    words = []
    for batch in images.split(batch_size):
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.device.type == "cuda"):
            log_probs = net(to_ink(batch))
        words += net.decode(log_probs)
    return words
