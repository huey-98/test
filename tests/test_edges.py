"""边缘检测：阶跃处应该比平坦区域更强。"""

import numpy as np
import pytest

from src.edges import canny_edges, sobel_edges


def _step_image() -> np.ndarray:
    image = np.zeros((40, 40), dtype=np.uint8)
    image[:, 20:] = 255
    return image


def test_sobel_is_stronger_on_the_step() -> None:
    magnitude = sobel_edges(_step_image(), ksize=3)
    assert magnitude.dtype == np.uint8
    assert float(magnitude[:, 19:22].mean()) > float(magnitude[:, 2:8].mean())
    with pytest.raises(ValueError):
        sobel_edges(_step_image(), ksize=2)


def test_canny_marks_the_step_and_not_the_flat_side() -> None:
    edges = canny_edges(_step_image(), threshold1=50, threshold2=150)
    assert set(np.unique(edges)).issubset({0, 255})
    assert edges[:, 19:22].max() == 255
    assert edges[:, 5].max() == 0
    with pytest.raises(ValueError):
        canny_edges(_step_image(), threshold1=100, threshold2=40)
