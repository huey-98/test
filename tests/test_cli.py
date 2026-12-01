"""命令行要把标注图写出来，并在找不到文件时返回失败。"""

from pathlib import Path

import cv2

from detect import main
from src.samples import make_defect_fabric


def test_cli_on_synthetic_image(tmp_path: Path, capsys) -> None:
    source = tmp_path / "fabric.png"
    output = tmp_path / "out" / "annotated.png"
    mask = tmp_path / "out" / "mask.png"
    assert cv2.imwrite(str(source), make_defect_fabric())
    code = main(
        [
            "-i",
            str(source),
            "-o",
            str(output),
            "--mask",
            str(mask),
            "--min-area",
            "80",
        ]
    )
    assert code == 0
    annotated = cv2.imread(str(output), cv2.IMREAD_COLOR)
    binary = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    assert annotated is not None and annotated.ndim == 3
    assert binary is not None and set(binary.reshape(-1).tolist()).issubset({0, 255})
    printed = capsys.readouterr().out
    assert "检测到 3 个候选缺陷" in printed


def test_cli_missing_file(tmp_path: Path) -> None:
    code = main(["-i", str(tmp_path / "none.png"), "-o", str(tmp_path / "out.png")])
    assert code == 1
