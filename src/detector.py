"""布匹缺陷检测流程。

正常平纹在一个小范围内明暗交替，看起来像重复的背景。
破洞、油污和断纱会让局部灰度偏离这个背景。流程是：

1. 转成灰度，按需要去噪。
2. 用模糊差分或 Gabor 能量抑制纹理，得到残差图。
3. 对残差做阈值分割。
4. 开运算去掉小噪声，闭运算补上缺损区域里的裂缝。
5. 找轮廓，丢掉面积过小或过大的区域。
6. 在原图上画出外接矩形。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .common import require_odd_ksize
from .morphology import closing, opening
from .preprocess import denoise, preprocess
from .thresholding import adaptive_threshold, otsu_threshold

_METHODS = ("difference", "gabor")
_THRESHOLD_MODES = ("auto", "fixed", "otsu", "adaptive")


@dataclass(frozen=True)
class DefectBox:
    """一个候选缺陷的外接矩形。坐标原点在图像左上角。"""

    x: int
    y: int
    width: int
    height: int
    area: float

    def contains(self, px: int, py: int) -> bool:
        """点是否落在矩形内部。右边界和下边界不算在内。"""
        return self.x <= px < self.x + self.width and self.y <= py < self.y + self.height


@dataclass
class DetectionResult:
    """一次检测的中间结果和标注图，方便上课时逐步查看。"""

    boxes: list[DefectBox]
    mask: np.ndarray
    residual: np.ndarray
    annotated: np.ndarray
    threshold: float | None
    method: str


def blur_difference(
    gray: np.ndarray,
    texture_ksize: int = 7,
    background_ksize: int = 51,
) -> np.ndarray:
    """用两级高斯模糊抑制平纹。

    小核大约盖住一个纱线周期，把黑白纱线抹成平稳的灰色。
    大核再估计缓慢变化的光照。两者相减后，纱线几乎消失，
    比纱线更大的破洞和污渍会留在残差里。
    """
    require_odd_ksize(texture_ksize, "texture_ksize")
    require_odd_ksize(background_ksize, "background_ksize")
    if background_ksize <= texture_ksize:
        raise ValueError("background_ksize 必须大于 texture_ksize")
    smooth = denoise(gray, "gaussian", texture_ksize)
    background = denoise(smooth, "gaussian", background_ksize)
    return cv2.absdiff(smooth, background)


def gabor_residual(
    gray: np.ndarray,
    background_ksize: int = 51,
    ksize: int = 21,
    sigma: float = 3.0,
    lambd: float = 10.0,
    gamma: float = 0.5,
) -> np.ndarray:
    """多方向 Gabor 能量相对局部背景的偏差，结果拉伸到 0–255。

    Gabor 核对某个方向、某个粗细的条纹响应最强。
    波长 lambd 取接近纱线周期的值（示例图大约 8 到 10 个像素）。
    四个方向取最大响应后，再减去大核模糊，周期纹理被压低，
    打断纹理的区域留在残差中。
    """
    require_odd_ksize(ksize, "ksize")
    require_odd_ksize(background_ksize, "background_ksize")
    if sigma <= 0 or lambd <= 0 or gamma <= 0:
        raise ValueError("sigma、lambd 和 gamma 都必须大于 0")
    energy: np.ndarray | None = None
    for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        kernel = cv2.getGaborKernel(
            (ksize, ksize),
            sigma,
            theta,
            lambd,
            gamma,
            0,
            ktype=cv2.CV_32F,
        )
        response = np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kernel))
        energy = response if energy is None else np.maximum(energy, response)
    background = cv2.GaussianBlur(energy, (background_ksize, background_ksize), 0)
    residual = np.abs(energy - background)
    normalized = cv2.normalize(residual, None, 0, 255, cv2.NORM_MINMAX)
    return normalized.astype(np.uint8)


def _auto_threshold(residual: np.ndarray, std_k: float) -> tuple[np.ndarray, float]:
    """门槛取残差的均值加若干倍标准差。

    正常纹理的残差集中在较低的值附近，缺陷是少数偏大的点。
    标准差倍数越大，越不容易把纹理误报成缺陷，也很可能漏掉浅色污渍。
    """
    if std_k <= 0:
        raise ValueError("std_k 必须大于 0")
    mean = float(residual.mean())
    std = float(residual.std())
    if std == 0:
        return np.zeros_like(residual), mean
    cutoff = mean + std_k * std
    mask = np.where(residual >= cutoff, 255, 0).astype(np.uint8)
    return mask, cutoff


def segment_residual(
    residual: np.ndarray,
    mode: str = "auto",
    threshold: float | None = None,
    std_k: float = 4.0,
    adaptive_block_size: int = 31,
    adaptive_c: float = 5,
) -> tuple[np.ndarray, float | None]:
    """把残差图变成二值掩膜，并返回使用的全局阈值（自适应模式没有单一阈值）。"""
    if mode not in _THRESHOLD_MODES:
        names = "、".join(_THRESHOLD_MODES)
        raise ValueError(f"threshold_mode 应为 {names}")
    if mode == "auto":
        return _auto_threshold(residual, std_k)
    if mode == "fixed":
        if threshold is None:
            raise ValueError("fixed 模式需要提供 threshold")
        mask = np.where(residual >= threshold, 255, 0).astype(np.uint8)
        return mask, float(threshold)
    if mode == "otsu":
        return otsu_threshold(residual)
    return (
        adaptive_threshold(
            residual,
            block_size=adaptive_block_size,
            c=adaptive_c,
            method="gaussian",
        ),
        None,
    )


def _close_ksize(morph_ksize: int) -> int:
    """闭运算的核略大于开运算，用来连接缺陷内部的小断裂。"""
    if morph_ksize >= 5:
        return morph_ksize
    return morph_ksize + 2


def find_defect_boxes(
    mask: np.ndarray,
    min_area: float = 80,
    max_area: float | None = None,
) -> list[DefectBox]:
    """从二值掩膜提取外接矩形，并按面积过滤。面积大的排在前面。"""
    if min_area < 0:
        raise ValueError("min_area 不能为负数")
    if max_area is not None and max_area < min_area:
        raise ValueError("max_area 不能小于 min_area")
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[DefectBox] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        boxes.append(DefectBox(int(x), int(y), int(width), int(height), area))
    boxes.sort(key=lambda box: box.area, reverse=True)
    return boxes


def annotate(image: np.ndarray, boxes: list[DefectBox]) -> np.ndarray:
    """在原图副本上用红框标出候选缺陷，不改动输入图像。"""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()
    for index, box in enumerate(boxes, start=1):
        end_x = box.x + box.width
        end_y = box.y + box.height
        cv2.rectangle(canvas, (box.x, box.y), (end_x, end_y), (0, 0, 255), 2)
        label = f"{index}:{int(round(box.area))}"
        text_y = box.y - 6
        if text_y < 14:
            text_y = min(box.y + 16, canvas.shape[0] - 4)
        cv2.putText(
            canvas,
            label,
            (box.x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def detect_defects(
    image: np.ndarray,
    method: str = "difference",
    min_area: float = 80,
    max_area: float | None = None,
    texture_ksize: int = 7,
    background_ksize: int = 51,
    threshold_mode: str = "auto",
    threshold: float | None = None,
    std_k: float = 4.0,
    morph_ksize: int = 3,
    denoise_method: str = "none",
    denoise_ksize: int = 5,
    contrast: str = "none",
) -> DetectionResult:
    """对一幅布匹图像做缺陷检测，返回框、掩膜、残差和标注图。"""
    if method not in _METHODS:
        raise ValueError("method 应为 difference 或 gabor")
    require_odd_ksize(morph_ksize, "morph_ksize")

    gray = preprocess(
        image,
        denoise_method=denoise_method,
        denoise_ksize=denoise_ksize,
        contrast=contrast,
    )
    if method == "difference":
        residual = blur_difference(gray, texture_ksize, background_ksize)
    else:
        residual = gabor_residual(gray, background_ksize=background_ksize)

    mask, used_threshold = segment_residual(
        residual,
        mode=threshold_mode,
        threshold=threshold,
        std_k=std_k,
    )
    # 先开运算去掉孤立噪点，再用稍大的核把同一疵点的碎片连起来。
    mask = opening(mask, ksize=morph_ksize, shape="ellipse")
    mask = closing(mask, ksize=_close_ksize(morph_ksize), shape="ellipse")
    boxes = find_defect_boxes(mask, min_area=min_area, max_area=max_area)
    return DetectionResult(
        boxes=boxes,
        mask=mask,
        residual=residual,
        annotated=annotate(image, boxes),
        threshold=used_threshold,
        method=method,
    )
