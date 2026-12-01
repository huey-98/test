"""形态学运算：腐蚀、膨胀、开运算、闭运算。

二值掩膜上：
开运算先腐蚀再膨胀，去掉比结构元更小的亮点；
闭运算先膨胀再腐蚀，把同一个疵点里断开的小缝补上。
"""

from __future__ import annotations

import cv2
import numpy as np

from .common import require_odd_ksize
from .preprocess import to_grayscale

_SHAPES = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def structuring_element(ksize: int = 3, shape: str = "rect") -> np.ndarray:
    """生成方形结构元。shape 可以是 rect、ellipse 或 cross。"""
    require_odd_ksize(ksize, "ksize")
    if shape not in _SHAPES:
        names = "、".join(_SHAPES)
        raise ValueError(f"shape 应为 {names}")
    return cv2.getStructuringElement(_SHAPES[shape], (ksize, ksize))


def _prepare(image: np.ndarray, ksize: int, iterations: int, shape: str) -> tuple[np.ndarray, np.ndarray]:
    if iterations < 1:
        raise ValueError("iterations 至少为 1")
    kernel = structuring_element(ksize, shape)
    gray = to_grayscale(image)
    return gray, kernel


def erode(
    image: np.ndarray,
    ksize: int = 3,
    iterations: int = 1,
    shape: str = "rect",
) -> np.ndarray:
    """腐蚀。二值图里的白色区域会变小。"""
    gray, kernel = _prepare(image, ksize, iterations, shape)
    return cv2.erode(gray, kernel, iterations=iterations)


def dilate(
    image: np.ndarray,
    ksize: int = 3,
    iterations: int = 1,
    shape: str = "rect",
) -> np.ndarray:
    """膨胀。二值图里的白色区域会变大。"""
    gray, kernel = _prepare(image, ksize, iterations, shape)
    return cv2.dilate(gray, kernel, iterations=iterations)


def opening(
    image: np.ndarray,
    ksize: int = 3,
    iterations: int = 1,
    shape: str = "rect",
) -> np.ndarray:
    """开运算：去掉细碎亮噪声，较大的缺陷区域会留下来。"""
    gray, kernel = _prepare(image, ksize, iterations, shape)
    return cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=iterations)


def closing(
    image: np.ndarray,
    ksize: int = 3,
    iterations: int = 1,
    shape: str = "rect",
) -> np.ndarray:
    """闭运算：填上缺陷掩膜内部的小孔，并连接靠得很近的断裂。"""
    gray, kernel = _prepare(image, ksize, iterations, shape)
    return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=iterations)
