"""Fixed train/validation/test splits by word, across all writers."""

import random


def split_words(keys, val_fraction: float, test_fraction: float, seed: int) -> dict[str, str]:
    """Assign each distinct word to 'train', 'val' or 'test'.

    Depends only on the set of words and the seed, not on their order.
    """
    words = sorted(set(keys))
    random.Random(seed).shuffle(words)
    n_test, n_val = round(len(words) * test_fraction), round(len(words) * val_fraction)
    return {
        w: "test" if i < n_test else "val" if i < n_test + n_val else "train"
        for i, w in enumerate(words)
    }
