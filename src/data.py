"""Flickr8k: captions, official splits, vocabulary and image cache."""
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

SPLIT_FILES = {
    "train": "Flickr_8k.trainImages.txt",
    "val": "Flickr_8k.devImages.txt",
    "test": "Flickr_8k.testImages.txt",
}
PAD, UNK = 0, 1


def load_split(root, split):
    """Return the image names and, for each image, its 5 captions."""
    root = Path(root)
    captions = {}
    for line in (root / "Flickr8k.token.txt").read_text(encoding="utf-8").splitlines():
        key, text = line.split("\t")
        captions.setdefault(key.split("#")[0], []).append(text.strip())
    names = (root / SPLIT_FILES[split]).read_text().split()
    return names, [captions[n] for n in names]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(captions, min_count):
    """Words seen at least min_count times in the TRAINING captions."""
    counts = Counter(w for five in captions for c in five for w in tokenize(c))
    words = sorted(w for w, n in counts.items() if n >= min_count)
    return {w: i + 2 for i, w in enumerate(words)}


def encode(texts, vocab, max_words):
    out = np.full((len(texts), max_words), PAD, dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [vocab.get(w, UNK) for w in tokenize(text)][:max_words] or [UNK]
        out[i, : len(ids)] = ids
    return out


def load_images(root, names, size, split):
    """Square images (resize + centre crop) as uint8, cached on disk."""
    cache = Path(root) / f"cache_{split}_{size}_{len(names)}.npy"
    if cache.exists():
        return np.load(cache)
    out = np.empty((len(names), size, size, 3), dtype=np.uint8)
    for i, name in enumerate(names):
        im = Image.open(Path(root) / "Flicker8k_Dataset" / name).convert("RGB")
        scale = size / min(im.size)
        im = im.resize((max(size, round(im.width * scale)), max(size, round(im.height * scale))), Image.BILINEAR)
        left, top = (im.width - size) // 2, (im.height - size) // 2
        out[i] = np.asarray(im.crop((left, top, left + size, top + size)))
    np.save(cache, out)
    return out
