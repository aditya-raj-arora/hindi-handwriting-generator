"""Draw handwritten Hindi words with the released model.

    writer = Handwriter.load("release")          # a folder, or a Hugging Face repo id
    images = writer.draw(["नमस्ते"], writer=5)    # uint8 array (1, 64, 256)
"""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import CanineModel

from hhw.generator import Generator, sample
from hhw.recogniser import Recogniser, read_words
from hhw.text import label_problems, reorder_signs, split_aksharas
from hhw.text_encoder import canine_features
from hhw.vae import VAE

MAX_CHARACTERS = 40
_MESSAGES = {
    "empty": "Type a Hindi word.",
    "whitespace": "One word at a time, without spaces.",
    "non_devanagari": "Only Devanagari letters, with a hyphen inside the word if needed.",
}


def check_word(text):
    """The word in the spelling the model was trained on. ValueError says what is wrong."""
    word = reorder_signs(text)
    problems = label_problems(word)
    for name, message in _MESSAGES.items():
        if name in problems:
            raise ValueError(message)
    if problems:
        raise ValueError(f"The signs in this word don't fit together ({', '.join(problems).replace('_', ' ')}).")
    if len(word) > MAX_CHARACTERS:
        raise ValueError(f"The word is too long (at most {MAX_CHARACTERS} characters).")
    return word


class Handwriter:
    def __init__(self, folder, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        folder = Path(folder)
        self.cfg = cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.known = set(cfg["training_aksharas"])
        g, r = cfg["generator"], cfg["recogniser"]
        self.net = Generator(g["text_input"], tuple(g["channels"]), g["c_text"], blocks=g["blocks"])
        self.net.load_state_dict(load_file(folder / "generator.safetensors"))
        self.reader = Recogniser(r["characters"], r["hidden"], r["dropout"])
        self.reader.load_state_dict(load_file(folder / "recogniser.safetensors"))

        def fetch(part):  # exact public versions, see config.json
            return Path(snapshot_download(part["repo"], revision=part["revision"], allow_patterns=part["files"]))
        self.vae = VAE.from_file(fetch(cfg["vae"]) / cfg["vae"]["files"][-1])
        self.canine = CanineModel.from_pretrained(fetch(cfg["canine"]))
        for net in (self.net, self.reader, self.vae, self.canine):
            net.to(self.device).eval().requires_grad_(False)
        self.mean, self.std = (torch.tensor(cfg["latents"][k], device=self.device)[:, None, None] for k in ("mean", "std"))

    @classmethod
    def load(cls, source, device=None):
        return cls(source if Path(source).is_dir() else snapshot_download(source), device)

    def new_aksharas(self, word):
        """Aksharas of the word that never occurred in training; these fail more often."""
        return [a for a in split_aksharas(word) if a not in self.known]

    @torch.no_grad()
    def draw(self, words, writer, seed=0, steps=None, guidance=None):
        """uint8 images (n, 64, 256). writer: 1 to 12, one for all words or one each."""
        words = [check_word(w) for w in words]
        writers = [writer] * len(words) if isinstance(writer, int) else list(writer)
        if len(writers) != len(words) or not all(1 <= w <= 12 for w in writers):
            raise ValueError("Give one writer from 1 to 12, or one for each word.")
        noise = torch.Generator(self.device).manual_seed(seed)
        text = canine_features(self.canine, words, max(map(len, words)))
        latents = sample(self.net, text, torch.tensor(writers, device=self.device), generator=noise,
                         steps=steps or self.cfg["sample_steps"], guidance=guidance or self.cfg["guidance"])
        return self.vae.to_uint8(latents * self.std + self.mean).cpu().numpy()

    def read(self, images):
        """What the recogniser reads in images made by draw."""
        return read_words(self.reader, torch.from_numpy(images).to(self.device))
