"""生成带平纹的合成布匹图像，方便没有现场样本时运行和测试。

纹理是简单的平纹方格，再加一点缓慢的光照变化和轻微噪声。
缺陷模仿论文里提到的几类外观：破洞、油污，以及细长的断纱。
这些图只用于演示算法，不能代替真实布匹数据。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

SAMPLE_WIDTH = 480
SAMPLE_HEIGHT = 320
WEAVE_PERIOD = 8

# 下面的坐标以 SAMPLE_WIDTH x SAMPLE_HEIGHT 为准，测试会检查这些点落在框内。
HOLE_CENTER = (150, 110)
HOLE_RADIUS = 16
HOLE_VALUE = 30

STAIN_CENTER = (340, 210)
STAIN_AXES = (26, 14)
STAIN_ANGLE = 25
STAIN_VALUE = 50

SCRATCH_START = (210, 40)
SCRATCH_END = (260, 170)
SCRATCH_THICKNESS = 3
SCRATCH_VALUE = 25
SCRATCH_MIDPOINT = (
    (SCRATCH_START[0] + SCRATCH_END[0]) // 2,
    (SCRATCH_START[1] + SCRATCH_END[1]) // 2,
)


def plain_weave(
    height: int = SAMPLE_HEIGHT,
    width: int = SAMPLE_WIDTH,
    period: int = WEAVE_PERIOD,
    seed: int = 0,
) -> np.ndarray:
    """生成一幅 uint8 灰度平纹图。"""
    if height < 16 or width < 16:
        raise ValueError("图像高和宽至少为 16")
    if period < 2:
        raise ValueError("period 至少为 2")
    half = max(period // 2, 1)
    y_index, x_index = np.indices((height, width))
    warp = (x_index // half) % 2
    weft = (y_index // half) % 2
    # 经纬同色的格子稍亮，交错的格子稍暗，近似平纹的明暗周期。
    weave = np.where(warp == weft, 168, 142).astype(np.float32)
    illumination = 8.0 * (x_index / width) - 6.0 * (y_index / height)
    noise = np.random.default_rng(seed).normal(0.0, 3.0, (height, width))
    return np.clip(weave + illumination + noise, 0, 255).astype(np.uint8)


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def make_clean_fabric(
    seed: int = 0,
    width: int = SAMPLE_WIDTH,
    height: int = SAMPLE_HEIGHT,
) -> np.ndarray:
    """没有缺陷的平纹图，BGR 三通道，方便直接交给检测程序。"""
    return _to_bgr(plain_weave(height, width, seed=seed))


def make_hole_fabric(
    seed: int = 0,
    width: int = SAMPLE_WIDTH,
    height: int = SAMPLE_HEIGHT,
) -> np.ndarray:
    """在平纹上画一个较暗的圆形破洞。"""
    gray = plain_weave(height, width, seed=seed)
    cv2.circle(gray, HOLE_CENTER, HOLE_RADIUS, HOLE_VALUE, thickness=-1)
    return _to_bgr(gray)


def make_defect_fabric(
    seed: int = 0,
    width: int = SAMPLE_WIDTH,
    height: int = SAMPLE_HEIGHT,
) -> np.ndarray:
    """平纹上同时放入破洞、油污和一条断纱。"""
    gray = plain_weave(height, width, seed=seed)
    cv2.circle(gray, HOLE_CENTER, HOLE_RADIUS, HOLE_VALUE, thickness=-1)
    cv2.ellipse(
        gray,
        STAIN_CENTER,
        STAIN_AXES,
        STAIN_ANGLE,
        0,
        360,
        STAIN_VALUE,
        thickness=-1,
    )
    cv2.line(gray, SCRATCH_START, SCRATCH_END, SCRATCH_VALUE, SCRATCH_THICKNESS)
    return _to_bgr(gray)


def save_samples(output_dir: str | Path = "samples") -> list[Path]:
    """把三张演示图写到目录里。"""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    images = {
        "fabric_clean.png": make_clean_fabric(),
        "fabric_hole.png": make_hole_fabric(),
        "fabric_defects.png": make_defect_fabric(),
    }
    paths: list[Path] = []
    for name, image in images.items():
        path = directory / name
        if not cv2.imwrite(str(path), image):
            raise OSError(f"无法写入示例图: {path}")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成合成平纹布匹示例图")
    parser.add_argument("--output-dir", default="samples", help="示例图输出目录，默认 samples")
    args = parser.parse_args(argv)
    paths = save_samples(args.output_dir)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
