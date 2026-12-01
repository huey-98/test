"""在合成平纹上检查缺陷检测：干净布不报警，疵点要被框住。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detector import detect_defects
from src.samples import (
    HOLE_CENTER,
    SAMPLE_HEIGHT,
    SAMPLE_WIDTH,
    SCRATCH_MIDPOINT,
    STAIN_CENTER,
    make_clean_fabric,
    make_defect_fabric,
    make_hole_fabric,
)


def test_clean_fabric_has_no_boxes() -> None:
    result = detect_defects(make_clean_fabric())
    assert result.boxes == []
    assert result.mask.shape == (SAMPLE_HEIGHT, SAMPLE_WIDTH)
    assert result.residual.shape == result.mask.shape
    assert result.annotated.shape == (SAMPLE_HEIGHT, SAMPLE_WIDTH, 3)


def test_single_hole_is_boxed() -> None:
    image = make_hole_fabric()
    original = image.copy()
    result = detect_defects(image, min_area=80)
    assert np.array_equal(image, original)
    assert len(result.boxes) == 1
    assert result.boxes[0].contains(*HOLE_CENTER)
    assert result.threshold is not None and result.threshold > 0


def test_three_defect_types_are_covered() -> None:
    result = detect_defects(make_defect_fabric(), min_area=80)
    assert len(result.boxes) == 3
    assert result.method == "difference"
    for point in (HOLE_CENTER, STAIN_CENTER, SCRATCH_MIDPOINT):
        assert any(box.contains(*point) for box in result.boxes)


def test_area_limits_drop_candidates() -> None:
    image = make_defect_fabric()
    assert detect_defects(image, min_area=5000).boxes == []
    assert detect_defects(image, min_area=80, max_area=100).boxes == []
    limited = detect_defects(image, min_area=80, max_area=2000)
    assert limited.boxes
    assert all(80 <= box.area <= 2000 for box in limited.boxes)


def test_fixed_threshold_and_gabor() -> None:
    defects = make_defect_fabric()
    clean = make_clean_fabric()
    fixed = detect_defects(defects, threshold_mode="fixed", threshold=18)
    assert len(fixed.boxes) == 3
    assert detect_defects(clean, threshold_mode="fixed", threshold=18).boxes == []

    gabor = detect_defects(defects, method="gabor", min_area=80)
    assert gabor.method == "gabor"
    assert detect_defects(clean, method="gabor").boxes == []
    for point in (HOLE_CENTER, STAIN_CENTER, SCRATCH_MIDPOINT):
        assert any(box.contains(*point) for box in gabor.boxes)


def test_constant_image_auto_threshold_is_empty() -> None:
    image = np.full((80, 80, 3), 128, dtype=np.uint8)
    result = detect_defects(image)
    assert result.boxes == []


def test_saved_samples_match_the_generator() -> None:
    root = Path(__file__).resolve().parents[1] / "samples"
    pairs = {
        "fabric_clean.png": make_clean_fabric(),
        "fabric_hole.png": make_hole_fabric(),
        "fabric_defects.png": make_defect_fabric(),
    }
    for name, expected in pairs.items():
        loaded = cv2.imread(str(root / name), cv2.IMREAD_COLOR)
        assert loaded is not None, name
        assert np.array_equal(loaded, expected)


def test_invalid_arguments() -> None:
    image = make_clean_fabric()
    with pytest.raises(ValueError):
        detect_defects(image, method="deep")
    with pytest.raises(ValueError):
        detect_defects(image, texture_ksize=4)
    with pytest.raises(ValueError):
        detect_defects(image, min_area=100, max_area=10)
