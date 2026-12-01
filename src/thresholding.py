"""阈值分割：Otsu 全局阈值和自适应阈值。

残差图上，缺陷是较亮的一小块，正常纹理接近暗背景。
阈值的作用就是把“亮多少算疵点”变成一张二值掩膜。
"""

from __future__ import annotations

import cv2
import numpy as np

from .common import require_odd_ksize
from .preprocess import to_grayscale


def otsu_threshold(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Otsu 阈值。返回二值图，以及自动选出的阈值。

    Otsu 假设灰度直方图有两个峰。残差图常常只有一个很矮的峰，
    这时它会把正常纹理也分进去。检测流程因此另外提供了均值加标准差的门槛。
    """
    gray = to_grayscale(image)
    value, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, float(value)


def adaptive_threshold(
    image: np.ndarray,
    block_size: int = 11,
    c: float = 2,
    method: str = "gaussian",
) -> np.ndarray:
    """局部自适应阈值。每个像素和它周围一块区域的亮度比较。

    method 为 gaussian 时，邻域中心的权重更大；为 mean 时，邻域一视同仁。
    c 会从局部均值里减去。c 越大，像素越难被判成白色。
    """
    require_odd_ksize(block_size, "block_size")
    if block_size < 3:
        raise ValueError("block_size 至少为 3")
    if method == "gaussian":
        method_flag = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    elif method == "mean":
        method_flag = cv2.ADAPTIVE_THRESH_MEAN_C
    else:
        raise ValueError("method 应为 gaussian 或 mean")
    gray = to_grayscale(image)
    return cv2.adaptiveThreshold(
        gray,
        255,
        method_flag,
        cv2.THRESH_BINARY,
        block_size,
        c,
    )
