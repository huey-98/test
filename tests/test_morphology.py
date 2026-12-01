"""形态学运算会按预期缩小、放大或去掉孤立点。"""

import numpy as np
import pytest

from src.morphology import closing, dilate, erode, opening


def _square_with_speck() -> np.ndarray:
    image = np.zeros((40, 40), dtype=np.uint8)
    image[10:22, 10:22] = 255
    image[0, 0] = 255
    return image


def test_opening_removes_single_pixel_and_keeps_square() -> None:
    opened = opening(_square_with_speck(), ksize=3)
    assert opened[0, 0] == 0
    assert opened[15, 15] == 255


def test_erode_shrinks_and_dilate_grows() -> None:
    image = np.zeros((30, 30), dtype=np.uint8)
    image[10:20, 10:20] = 255
    assert int((erode(image, ksize=3) == 255).sum()) < int((image == 255).sum())
    assert int((dilate(image, ksize=3) == 255).sum()) > int((image == 255).sum())


def test_closing_fills_a_hole() -> None:
    image = np.zeros((30, 30), dtype=np.uint8)
    image[8:22, 8:22] = 255
    image[14:16, 14:16] = 0
    closed = closing(image, ksize=5)
    assert closed[15, 15] == 255
    with pytest.raises(ValueError):
        closing(image, iterations=0)
