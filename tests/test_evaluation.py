import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
pytest.importorskip("pytorch_fid")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from evaluation_report import frechet_distance, gap, kid  # noqa: E402


def test_frechet_distance_matches_the_known_answer():
    x = np.random.default_rng(0).normal(size=(200, 8))
    assert frechet_distance(x, x) == pytest.approx(0, abs=1e-6)
    # Shifting by 3 in 8 directions gives 9 * 8; doubling also adds the trace of the covariance
    assert frechet_distance(x, x + 3) == pytest.approx(72, abs=1e-6)
    spread = np.trace(np.cov(x, rowvar=False)) + np.square(x.mean(0)).sum()
    assert frechet_distance(x, 2 * x) == pytest.approx(spread, abs=1e-6)


def test_kid_is_near_zero_for_the_same_source_and_large_for_another():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(size=(500, 16)), rng.normal(size=(500, 16)), rng.normal(size=(500, 16)) + 1
    assert abs(kid(a, b, size=300)[0]) < 50 < kid(a, c, size=300)[0]


def test_gap_counts_generated_minus_real():
    items = [{"truth": "कम", "real_vae": "कम", "generated": "कल"}, {"truth": "घर", "real_vae": "घर", "generated": "घर"}]
    result = gap(items, draws=200)
    assert result["wer"][0] == 50 and result["cer"][0] == 25
