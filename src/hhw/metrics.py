"""Error rates for word recognition."""

from hhw.text import split_aksharas


def edit_distance(a, b) -> int:
    """Insertions, deletions and substitutions needed to turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def error_rates(truth: list[str], read: list[str]) -> dict:
    """CER over Unicode characters, AER over aksharas, WER over whole words. In percent."""
    pairs = list(zip(truth, read, strict=True))
    cer = sum(edit_distance(t, r) for t, r in pairs) / sum(len(t) for t in truth)
    aks = [(split_aksharas(t), split_aksharas(r)) for t, r in pairs]
    aer = sum(edit_distance(t, r) for t, r in aks) / sum(len(t) for t, _ in aks)
    wer = sum(t != r for t, r in pairs) / len(pairs)
    return {"n": len(pairs), "cer": round(100 * cer, 2), "aer": round(100 * aer, 2), "wer": round(100 * wer, 2)}
