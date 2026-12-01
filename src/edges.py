"""边缘检测：Sobel 梯度幅值和 Canny。

平纹布本身就有很密的纱线边缘，所以缺陷检测没有直接用边缘图做判决。
这两个函数留给课程实验：先看清纹理边缘长什么样，再决定要不要抑制它。
"""

from __future__ import annotations

import cv2
import numpy as np

from .preprocess import to_grayscale


def sobel_edges(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """计算 Sobel 梯度幅值，并线性拉伸到 0–255。

    ksize 只能是 1、3、5、7。数值越大，对细纱线越不敏感，也越容易糊掉小疵点。
    """
    if ksize not in (1, 3, 5, 7):
        raise ValueError("Sobel 的 ksize 只能是 1、3、5 或 7")
    gray = to_grayscale(image)
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    magnitude = cv2.magnitude(gradient_x, gradient_y)
    normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)


def canny_edges(
    image: np.ndarray,
    threshold1: float = 50,
    threshold2: float = 150,
    aperture_size: int = 3,
) -> np.ndarray:
    """Canny 边缘。输出只有 0 和 255。

    threshold2 是强边缘门槛，threshold1 用来把和强边缘连在一起的弱边缘接上。
    教学示例里要求 threshold1 < threshold2，避免两个门槛写反后不好解释。
    """
    if threshold1 < 0 or threshold2 < 0 or threshold1 >= threshold2:
        raise ValueError("需要满足 0 <= threshold1 < threshold2")
    if aperture_size not in (3, 5, 7):
        raise ValueError("aperture_size 只能是 3、5 或 7")
    gray = to_grayscale(image)
    return cv2.Canny(
        gray,
        threshold1,
        threshold2,
        apertureSize=aperture_size,
    )
