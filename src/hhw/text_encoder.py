"""Two ways to turn words into tokens for the generator, for comparison.

AksharaInput  one token per akshara, built from its characters. Because the token is
              composed, an akshara that never occurs in training still gets a sensible one.
CanineInput   one token per character: frozen features of google/canine-c, made
              beforehand by scripts/canine_features.py.

Both end in the same small transformer, so only the input differs.
"""

import numpy as np
import torch
from torch import nn

from hhw.text import split_aksharas

# All of the Devanagari block, hyphen and the two joiners; 0 is padding, 1 is unknown
CHARACTERS = {chr(c): i + 2 for i, c in enumerate([*range(0x0900, 0x0980), ord("-"), 0x200C, 0x200D])}
MAX_AKSHARAS, MAX_PARTS = 20, 10


class AksharaInput(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.character = nn.Embedding(len(CHARACTERS) + 2, width, padding_idx=0)
        self.place = nn.Embedding(MAX_PARTS, width)
        self.part = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.whole = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    @staticmethod
    def prepare(words):
        """Character numbers, shape (words, aksharas, parts)."""
        out = torch.zeros(len(words), MAX_AKSHARAS, MAX_PARTS, dtype=torch.long)
        for w, word in enumerate(words):
            for a, akshara in enumerate(split_aksharas(word)):
                for p, c in enumerate(akshara):
                    out[w, a, p] = CHARACTERS.get(c, 1)  # an IndexError here means a longer limit is needed
        return out

    def forward(self, ids):
        there = ids > 0
        # Character times place, so that the same sign in another place differs
        x = self.character(ids) * (1 + self.place.weight) + self.place.weight
        x = (self.part(x) * there[..., None]).sum(2)
        return self.whole(x), there.any(2)


CLS, SEP = 0xE000, 0xE001  # CANINE's own marks for the start and end of a text


@torch.no_grad()
def canine_features(canine, words, longest):
    """Frozen CANINE features, one per character: (words, longest, 768), zero = padding."""
    ids = torch.zeros(len(words), 64, dtype=torch.long)
    for i, w in enumerate(words):
        ids[i, : len(w) + 2] = torch.tensor([CLS, *map(ord, w), SEP])
    ids = ids.to(canine.device)
    hidden = canine(input_ids=ids, attention_mask=(ids > 0).long()).last_hidden_state.float()
    out = torch.zeros(len(words), longest, 768, device=canine.device)
    for i, w in enumerate(words):
        out[i, : len(w)] = hidden[i, 1 : len(w) + 1]
    return out


class CanineInput(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width), nn.SiLU(), nn.Linear(width, width))

    @staticmethod
    def prepare(words, path="data/processed/canine.npz"):
        saved = np.load(path)
        row = {w: i for i, w in enumerate(saved["words"].tolist())}
        return torch.from_numpy(saved["features"][[row[w] for w in words]])

    def forward(self, features):
        return self.project(features.float()), features.abs().sum(2) > 0


INPUTS = {"akshara": AksharaInput, "canine": CanineInput}


class TextEncoder(nn.Module):
    """Words -> (tokens, mask). A dropped word becomes one learned 'no text' token."""

    def __init__(self, kind, width, layers=3, heads=8, max_tokens=64):
        super().__init__()
        self.input = INPUTS[kind](width)
        self.position = nn.Parameter(torch.randn(max_tokens, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, 0.0, "gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.no_text = nn.Parameter(torch.randn(width) * 0.02)

    def forward(self, prepared, drop):
        x, there = self.input(prepared)
        x = x + self.position[: x.shape[1]]
        x = self.norm(self.layers(x, src_key_padding_mask=~there))
        first = torch.zeros_like(there)
        first[:, 0] = True
        x = torch.where(drop[:, None, None], self.no_text.expand_as(x), x)
        return x, torch.where(drop[:, None], first, there)
