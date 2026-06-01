#!/usr/bin/env python3
"""
精细调整偏移量工具
分析网格线的真实边界，优化填充位置
"""

import numpy as np
import cv2
from pathlib import Path
from grid_detection_system.utils.cv_unicode_io import imread_unicode

def analyze_precise_grid_boundaries(image_path):
    """精确分析网格边界"""
    image = imread_unicode(image_path)
    if image is None:
        print(f"无法读取图像: {image_path}")
        return

    # 转换为灰度图
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    h, w = gray.shape
    print(f"图像尺寸: {w}x{h}")

    # 检测白色网格线
    white_mask = gray > 250

    # 分析第一条水平网格线的精确边界
    horizontal_projection = np.sum(white_mask, axis=1)

    # 找到第一条强度最高的水平线区域
    max_strength = np.max(horizontal_projection)
    threshold = max_strength * 0.3

    high_strength_rows = np.where(horizontal_projection > threshold)[0]

    # 检查是否找到了高强度的行
    if len(high_strength_rows) == 0:
        print("未能检测到网格线")
        return None, None

    # 找到第一个连续区域
    first_line_start = None
    first_line_end = None

    for i, row in enumerate(high_strength_rows):
        if i == 0:
            first_line_start = row
            continue

        if row - high_strength_rows[i-1] > 2:  # 发现间断
            first_line_end = high_strength_rows[i-1]
            break

    if first_line_end is None:
        first_line_end = high_strength_rows[-1]

    # 确保我们有有效的线条位置
    if first_line_start is None or first_line_end is None:
        print("未能检测到有效的网格线")
        return None, None

    print(f"\n=== 第一条水平网格线详细分析 ===")
    print(f"线条范围: 行 {first_line_start} 到 {first_line_end}")
    print(f"线条宽度: {first_line_end - first_line_start + 1} 像素")
    print(f"检测到的中心: {(first_line_start + first_line_end) // 2}")

    # 分析线条两侧的蓝色区域
    pre_line_rows = list(range(max(0, first_line_start - 50), first_line_start))
    post_line_rows = list(range(first_line_end + 1, min(h, first_line_end + 51)))

    # 检查蓝色区域（非白色，非黑色）
    def is_blue_region(row):
        row_pixels = gray[row, :]
        blue_pixels = ((row_pixels > 100) & (row_pixels < 250)).sum()
        return blue_pixels > w * 0.5  # 超过50%是蓝色

    # 找到线条上方的蓝色区域边界
    upper_blue_boundary = first_line_start
    for row in reversed(pre_line_rows):
        if is_blue_region(row):
            upper_blue_boundary = row
        else:
            break

    # 找到线条下方的蓝色区域边界
    lower_blue_boundary = first_line_end
    for row in post_line_rows:
        if is_blue_region(row):
            lower_blue_boundary = row
        else:
            break

    print(f"上方蓝色区域边界: 行 {upper_blue_boundary}")
    print(f"下方蓝色区域边界: 行 {lower_blue_boundary}")

    # 计算最优偏移
    upper_gap = first_line_start - upper_blue_boundary
    lower_gap = lower_blue_boundary - first_line_end

    print(f"上方间隙: {upper_gap} 像素")
    print(f"下方间隙: {lower_gap} 像素")

    # 建议的非对称偏移
    if upper_gap != lower_gap:
        print(f"\n=== 建议使用非对称偏移 ===")
        suggested_upper_offset = (first_line_start - upper_blue_boundary) // 2 + 2
        suggested_lower_offset = (lower_blue_boundary - first_line_end) // 2 + 2
        print(f"建议上偏移: {suggested_upper_offset} 像素")
        print(f"建议下偏移: {suggested_lower_offset} 像素")

        return suggested_upper_offset, suggested_lower_offset
    else:
        suggested_offset = (first_line_end - first_line_start) // 2 + 2
        print(f"建议对称偏移: {suggested_offset} 像素")
        return suggested_offset, suggested_offset

if __name__ == "__main__":
    image_path = Path("membrane_outputs/30_corrected_membrane.png")
    if image_path.exists():
        print(f"精细分析图像: {image_path}")
        analyze_precise_grid_boundaries(image_path)
    else:
        print(f"图像文件不存在: {image_path}")