"""布匹缺陷检测的经典图像处理示例。

对应测控技术与仪器里视觉检测模块的一条可解释基线：
去噪、纹理抑制、阈值分割、形态学和轮廓筛选。
"""

from .detector import DefectBox, DetectionResult, detect_defects

__all__ = ["DefectBox", "DetectionResult", "detect_defects"]
