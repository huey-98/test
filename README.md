# test
None
hello everyone
h1 heg
' readmind hell
  df
h
#1 this is one
## new
\n gg
#### >jfj
hgsjg
"""python"""
a = 1


---

# 布匹缺陷检测示例（经典图像处理）

本目录中的 `paper.docx` 是测控技术与仪器专业的课程论文，讨论视觉检测，并以布匹缺陷检测（断经、断纬、破洞、油污、折痕）为例。这里补充一条可以运行的传统图像处理基线，便于对照论文里关于纹理滤波和形态学的建议。示例使用灰度、去噪、直方图均衡、纹理抑制、阈值、形态学和轮廓面积筛选。

`paper.docx` 保持原样。检测程序只读写自己的图像文件。

## 环境

需要 Python 3.9 及以上。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` 包含 `opencv-python`、`numpy` 和用于测试的 `pytest`。

## 目录

| 路径 | 作用 |
| --- | --- |
| `src/preprocess.py` | 读图、灰度、高斯/中值去噪、直方图均衡、CLAHE |
| `src/edges.py` | Sobel 梯度幅值、Canny 边缘 |
| `src/thresholding.py` | Otsu 与自适应阈值 |
| `src/morphology.py` | 腐蚀、膨胀、开运算、闭运算 |
| `src/detector.py` | 纹理抑制、分割、轮廓和外接矩形 |
| `src/samples.py` | 合成平纹和疵点 |
| `detect.py` | 命令行入口 |
| `samples/` | 已生成的示例图 |
| `tests/` | pytest 测试 |

## 处理流程

1. 转为灰度。需要时再做去噪或 CLAHE。检测默认不再增强对比度，以免把纱线纹理一并放大。
2. 抑制平纹背景。`difference` 先用小核高斯模糊抹平纱线，再用大核估计缓慢变化的光照，两者相减得到残差。`gabor` 计算四个方向的 Gabor 能量，再减去局部背景。
3. 对残差做阈值。默认门槛是残差均值加 4 倍标准差。也可以改用固定阈值、Otsu 或自适应阈值。
4. 开运算去掉细碎亮点，闭运算连接同一疵点里的小断裂。
5. 提取外轮廓，按面积丢掉过小的噪声和过大的区域，在原图上画红色外接矩形。

平纹本身边缘很密，所以主流程不用 Canny 做判决。`src/edges.py` 用来单独观察纱线边缘。

## 示例图

仓库里已经放了三张合成图，不需要外部数据：

- `samples/fabric_clean.png`：只有平纹
- `samples/fabric_hole.png`：一个破洞
- `samples/fabric_defects.png`：破洞、油污和一条断纱

重新生成：

```bash
python -m src.samples --output-dir samples
```

## 命令行

在仓库根目录执行：

```bash
python detect.py -i samples/fabric_defects.png -o outputs/fabric_defects.png
python detect.py -i samples/fabric_hole.png -o outputs/fabric_hole.png --mask outputs/fabric_hole_mask.png
python detect.py -i samples/fabric_defects.png -o outputs/fabric_gabor.png --method gabor
```

常用参数：

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--min-area` | 80 | 小于该面积的轮廓视为噪声 |
| `--max-area` | 0 | 面积上限，小于等于 0 表示不限制 |
| `--threshold-mode` | 自动选择 | `auto`、`fixed`、`otsu`、`adaptive`。给出 `--threshold` 时默认变成 `fixed` |
| `--threshold` | 无 | 固定残差阈值 |
| `--std-k` | 4 | `auto` 模式：均值 + k 倍标准差 |
| `--texture-ksize` | 7 | 抹平纱线的高斯核边长，须为正奇数 |
| `--background-ksize` | 51 | 背景高斯核边长，差分法中必须大于 `--texture-ksize` |
| `--morph-ksize` | 3 | 形态学结构元边长 |
| `--method` | `difference` | `difference` 或 `gabor` |
| `--denoise` | `none` | 分割前额外去噪：`none`、`gaussian`、`median` |
| `--contrast` | `none` | `none`、`clahe`、`equalize` |

程序会打印每个框的位置和面积。正常平纹上应当是 0 个框；`fabric_defects.png` 在默认的差分法下是 3 个框。`auto` 门槛等于整幅残差的均值加若干倍标准差，缺陷越多，标准差越大，门槛也越高，同一个破洞的掩膜面积会变小。Gabor 有时会把一块油污分成两个相邻的框。

在 Python 里调用：

```python
import cv2
from src.detector import detect_defects
from src.samples import make_defect_fabric

image = make_defect_fabric()
result = detect_defects(image, min_area=80)
print(len(result.boxes), result.threshold)
cv2.imwrite("outputs/demo.png", result.annotated)
```

## 测试

```bash
pytest
```

测试使用合成平纹，不依赖 `samples/` 里的文件。干净图像不应产生候选框；破洞、油污和断纱的中心应落在对应矩形内。

合成纹理比真实布匹规则得多。换到现场图片时，需要按纱线粗细调整两个高斯核，并按允许的误报重新选择面积门槛和 `--std-k`。光照突变、褶皱和运动模糊仍然会使这条基线失效，这也是论文里强调标定、光源和漏检/误报不能只看一张效果图的原因。
