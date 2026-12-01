"""读图和预处理：灰度、去噪、直方图均衡、CLAHE。

布匹图像里，光照不匀和纱线纹理都会干扰后面的缺陷分割。
这一步先把图像整理成比较干净的单通道图。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .common import require_image, require_odd_ksize


def load_image(path: str | Path) -> np.ndarray:
    """按 BGR 彩色方式读取图像。路径不存在或文件损坏时抛出异常。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到图像文件: {file_path}")
    image = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"文件不是可读取的图像: {file_path}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """保存图像，并自动创建所在目录。"""
    require_image(image)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(file_path), image):
        raise OSError(f"无法写入图像: {file_path}")
    return file_path


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """把 BGR、BGRA 或灰度图统一成 uint8 单通道。"""
    require_image(image)
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"无法识别的图像形状: {image.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def denoise(image: np.ndarray, method: str = "gaussian", ksize: int = 5) -> np.ndarray:
    """去噪。

    gaussian：高斯模糊，适合抑制轻微随机噪声。
    median：中值滤波，适合去掉孤立的椒盐点，同时比较保住边缘。
    none：原样复制，方便和后面的步骤对比。
    """
    require_image(image)
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("denoise 需要 uint8 的灰度图或彩色图")
    if method == "none":
        return image.copy()
    require_odd_ksize(ksize, "ksize")
    if method == "gaussian":
        return cv2.GaussianBlur(image, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(image, ksize)
    raise ValueError("method 应为 gaussian、median 或 none")


def equalize_hist(image: np.ndarray) -> np.ndarray:
    """全局直方图均衡。整幅图对比度偏低时，把灰度拉开。"""
    gray = to_grayscale(image)
    return cv2.equalizeHist(gray)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:
    """对比度受限的自适应直方图均衡（CLAHE）。

    布面光照常常一边亮一边暗。CLAHE 在每个小块里均衡，
    并用 clip_limit 限制放大倍数，避免把纱线噪声一并放大。
    """
    if clip_limit <= 0:
        raise ValueError("clip_limit 必须大于 0")
    if tile_size < 2:
        raise ValueError("tile_size 至少为 2")
    gray = to_grayscale(image)
    operator = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(tile_size, tile_size),
    )
    return operator.apply(gray)


def preprocess(
    image: np.ndarray,
    denoise_method: str = "gaussian",
    denoise_ksize: int = 5,
    contrast: str = "clahe",
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:
    """预处理入口：灰度，然后去噪，再按需要增强对比度。

    contrast 可以是 clahe、equalize 或 none。
    缺陷检测默认不再增强对比度，因为纱线纹理也会被一起增强；
    这个参数留给单独观察光照不匀的图像。
    """
    gray = to_grayscale(image)
    gray = denoise(gray, denoise_method, denoise_ksize)
    if contrast == "none":
        return gray
    if contrast == "clahe":
        return apply_clahe(gray, clip_limit=clip_limit, tile_size=tile_size)
    if contrast == "equalize":
        return equalize_hist(gray)
    raise ValueError("contrast 应为 clahe、equalize 或 none")
