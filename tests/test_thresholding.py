"""Otsu 和自适应阈值。"""

import numpy as np
import pytest

from src.thresholding import adaptive_threshold, otsu_threshold


def test_otsu_splits_a_two_level_image() -> None:
    # 使用 40 和 200 两级灰度，门槛会落在两级之间，便于检查。
    image = np.full((80, 80), 40, dtype=np.uint8)
    image[:, 40:] = 200
    mask, threshold = otsu_threshold(image)
    assert 40 <= threshold < 200
    assert mask[10, 10] == 0
    assert mask[10, 70] == 255
    assert set(np.unique(mask)).issubset({0, 255})


def test_adaptive_threshold_shape_and_block_size() -> None:
    ramp = np.tile(np.linspace(0, 255, 60, dtype=np.uint8), (40, 1))
    mask = adaptive_threshold(ramp, block_size=11, c=2, method="mean")
    assert mask.shape == ramp.shape
    assert set(np.unique(mask)).issubset({0, 255})
    with pytest.raises(ValueError):
        adaptive_threshold(ramp, block_size=10)
