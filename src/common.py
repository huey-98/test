"""各模块共用的小检查，避免 OpenCV 因核大小报一长串英文错误。"""

from __future__ import annotations

import numpy as np


def require_odd_ksize(ksize: int, name: str = "ksize") -> int:
    """高斯核、中值核和结构元的边长必须是正奇数。"""
    if isinstance(ksize, bool) or not isinstance(ksize, int):
        raise ValueError(f"{name} 必须是正奇数，当前值为 {ksize!r}")
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError(f"{name} 必须是正奇数，当前值为 {ksize}")
    return ksize


def require_image(image: np.ndarray) -> np.ndarray:
    """确认输入是非空的 numpy 图像。"""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("需要一幅非空的 numpy 图像")
    return image
