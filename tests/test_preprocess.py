"""预处理模块的基本检查。"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocess import (
    apply_clahe,
    denoise,
    equalize_hist,
    load_image,
    preprocess,
    save_image,
    to_grayscale,
)


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_load_and_save_roundtrip(tmp_path: Path) -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    image[:, :, 1] = 180
    path = tmp_path / "nested" / "cloth.png"
    save_image(path, image)
    loaded = load_image(path)
    assert loaded.shape == image.shape
    assert loaded.dtype == np.uint8


def test_to_grayscale_color_and_gray() -> None:
    color = np.zeros((12, 16, 3), dtype=np.uint8)
    color[:, :, 0] = 10
    color[:, :, 1] = 20
    color[:, :, 2] = 30
    gray = to_grayscale(color)
    assert gray.shape == (12, 16)
    assert np.array_equal(to_grayscale(gray), gray)


def test_denoise_keeps_shape_and_median_removes_salt() -> None:
    rng = np.random.default_rng(0)
    image = np.full((40, 40), 100, dtype=np.uint8)
    image[rng.random((40, 40)) < 0.05] = 255
    blurred = denoise(image, "gaussian", 5)
    assert blurred.shape == image.shape
    median = denoise(image, "median", 3)
    assert int((median == 255).sum()) < int((image == 255).sum())
    with pytest.raises(ValueError):
        denoise(image, "gaussian", 4)


def test_equalize_and_clahe_stretch_narrow_range() -> None:
    ramp = np.tile(np.linspace(100, 130, 64, dtype=np.uint8), (64, 1))
    equalized = equalize_hist(ramp)
    enhanced = apply_clahe(ramp, clip_limit=4.0, tile_size=8)
    assert equalized.shape == ramp.shape
    assert enhanced.shape == ramp.shape
    assert equalized.max() > ramp.max()
    assert float(enhanced.std()) > float(ramp.std())


def test_preprocess_contrast_options() -> None:
    color = np.dstack([np.full((32, 32), value, dtype=np.uint8) for value in (80, 90, 100)])
    gray = preprocess(color, denoise_method="none", contrast="none")
    assert gray.ndim == 2
    assert preprocess(color, contrast="clahe").shape == gray.shape
    assert preprocess(color, contrast="equalize").shape == gray.shape
    with pytest.raises(ValueError):
        preprocess(color, contrast="unknown")
