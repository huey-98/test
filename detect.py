"""命令行入口：读入一张布匹图像，画出候选缺陷并保存。

在仓库根目录运行，例如：

    python detect.py -i samples/fabric_defects.png -o outputs/fabric_defects.png
"""

from __future__ import annotations

import argparse
import sys

from src.detector import detect_defects
from src.preprocess import load_image, save_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用经典图像处理检测布匹图像中的候选缺陷，并保存带红框的结果。"
    )
    parser.add_argument("-i", "--input", required=True, help="输入图像路径")
    parser.add_argument("-o", "--output", required=True, help="标注图保存路径")
    parser.add_argument("--mask", default=None, help="可选，把二值掩膜另存到这个路径")
    parser.add_argument(
        "--method",
        choices=("difference", "gabor"),
        default="difference",
        help="纹理抑制方法：difference 为模糊差分，gabor 为多方向 Gabor，默认 difference",
    )
    parser.add_argument("--min-area", type=float, default=80, help="保留轮廓的最小面积，默认 80")
    parser.add_argument(
        "--max-area",
        type=float,
        default=0,
        help="轮廓面积上限，小于等于 0 表示不限制，默认 0",
    )
    parser.add_argument(
        "--threshold-mode",
        choices=("auto", "fixed", "otsu", "adaptive"),
        default=None,
        help="阈值方式。不写时：给了 --threshold 就用 fixed，否则用 auto",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="固定残差阈值。残差大于等于该值的像素视为缺陷",
    )
    parser.add_argument(
        "--std-k",
        type=float,
        default=4.0,
        help="auto 模式的标准差倍数，门槛为均值 + k 倍标准差，默认 4",
    )
    parser.add_argument("--texture-ksize", type=int, default=7, help="抹平纱线的高斯核边长，默认 7")
    parser.add_argument("--background-ksize", type=int, default=51, help="估计背景的高斯核边长，默认 51")
    parser.add_argument("--morph-ksize", type=int, default=3, help="形态学结构元边长，默认 3")
    parser.add_argument(
        "--denoise",
        choices=("none", "gaussian", "median"),
        default="none",
        help="分割前的额外去噪，默认 none。纹理抑制本身会做高斯模糊",
    )
    parser.add_argument("--denoise-ksize", type=int, default=5, help="额外去噪的核边长，默认 5")
    parser.add_argument(
        "--contrast",
        choices=("none", "clahe", "equalize"),
        default="none",
        help="分割前的对比度增强，默认 none",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    threshold_mode = args.threshold_mode
    if threshold_mode is None:
        threshold_mode = "fixed" if args.threshold is not None else "auto"
    if threshold_mode == "fixed" and args.threshold is None:
        parser.error("fixed 模式需要同时提供 --threshold")

    max_area = None if args.max_area <= 0 else args.max_area
    try:
        image = load_image(args.input)
        result = detect_defects(
            image,
            method=args.method,
            min_area=args.min_area,
            max_area=max_area,
            texture_ksize=args.texture_ksize,
            background_ksize=args.background_ksize,
            threshold_mode=threshold_mode,
            threshold=args.threshold,
            std_k=args.std_k,
            morph_ksize=args.morph_ksize,
            denoise_method=args.denoise,
            denoise_ksize=args.denoise_ksize,
            contrast=args.contrast,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1

    save_image(args.output, result.annotated)
    if args.mask:
        save_image(args.mask, result.mask)

    if result.threshold is None:
        threshold_text = "自适应阈值"
    else:
        threshold_text = f"{result.threshold:.1f}"
    print(f"检测到 {len(result.boxes)} 个候选缺陷（方法 {result.method}，阈值 {threshold_text}）")
    for index, box in enumerate(result.boxes, start=1):
        print(
            f"  {index}. x={box.x}, y={box.y}, w={box.width}, h={box.height}, "
            f"area={box.area:.0f}"
        )
    print(f"已保存标注图: {args.output}")
    if args.mask:
        print(f"已保存掩膜: {args.mask}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
