#!/usr/bin/env python3
"""
网格线宽度分析工具
分析原始图像中网格线的实际宽度和特征
"""

import numpy as np
import cv2
from pathlib import Path
from grid_detection_system.utils.cv_unicode_io import imread_unicode
import matplotlib.pyplot as plt

def analyze_grid_line_width(image_path):
    """分析网格线宽度"""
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

    # 分析水平网格线
    print("\n=== 水平网格线分析 ===")
    horizontal_projection = np.sum(white_mask, axis=1)

    # 找到强度较高的行（可能的网格线区域）
    max_strength = np.max(horizontal_projection)
    threshold = max_strength * 0.3

    # 找到连续的高强度区域
    high_strength_rows = np.where(horizontal_projection > threshold)[0]

    # 分析连续区域
    line_groups = []
    current_group = []

    for i, row in enumerate(high_strength_rows):
        if i == 0 or row - high_strength_rows[i-1] <= 2:  # 连续或相邻
            current_group.append(row)
        else:
            if current_group:
                line_groups.append(current_group)
            current_group = [row]

    if current_group:
        line_groups.append(current_group)

    print(f"检测到 {len(line_groups)} 个水平线段组")

    # 分析每个线段组的宽度
    line_widths = []
    for i, group in enumerate(line_groups[:5]):  # 只分析前5个
        width = len(group)
        center = group[len(group)//2]
        strength = horizontal_projection[center]
        line_widths.append(width)
        print(f"线段组 {i+1}: 行 {group[0]}-{group[-1]}, 宽度={width}像素, 中心行={center}, 强度={strength}")

    # 分析垂直网格线
    print("\n=== 垂直网格线分析 ===")
    vertical_projection = np.sum(white_mask, axis=0)

    max_strength = np.max(vertical_projection)
    threshold = max_strength * 0.3

    high_strength_cols = np.where(vertical_projection > threshold)[0]

    line_groups = []
    current_group = []

    for i, col in enumerate(high_strength_cols):
        if i == 0 or col - high_strength_cols[i-1] <= 2:
            current_group.append(col)
        else:
            if current_group:
                line_groups.append(current_group)
            current_group = [col]

    if current_group:
        line_groups.append(current_group)

    print(f"检测到 {len(line_groups)} 个垂直线段组")

    v_line_widths = []
    for i, group in enumerate(line_groups[:5]):
        width = len(group)
        center = group[len(group)//2]
        strength = vertical_projection[center]
        v_line_widths.append(width)
        print(f"线段组 {i+1}: 列 {group[0]}-{group[-1]}, 宽度={width}像素, 中心列={center}, 强度={strength}")

    # 统计结果
    all_widths = line_widths + v_line_widths
    if all_widths:
        avg_width = np.mean(all_widths)
        min_width = np.min(all_widths)
        max_width = np.max(all_widths)

        print(f"\n=== 网格线宽度统计 ===")
        print(f"平均宽度: {avg_width:.1f} 像素")
        print(f"最小宽度: {min_width} 像素")
        print(f"最大宽度: {max_width} 像素")
        print(f"建议偏移量: {max_width//2 + 1} 像素")

        # 可视化投影
        plt.figure(figsize=(15, 5))

        plt.subplot(1, 2, 1)
        plt.plot(horizontal_projection)
        plt.title('水平投影 (每行白色像素数)')
        plt.xlabel('行号')
        plt.ylabel('白色像素数')
        plt.axhline(y=threshold, color='r', linestyle='--', label=f'阈值 ({threshold:.0f})')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(vertical_projection)
        plt.title('垂直投影 (每列白色像素数)')
        plt.xlabel('列号')
        plt.ylabel('白色像素数')
        plt.axhline(y=threshold, color='r', linestyle='--', label=f'阈值 ({threshold:.0f})')
        plt.legend()

        plt.tight_layout()
        output_path = Path(image_path).parent.parent / "grid_filter_imgs" / "grid_line_analysis.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n投影分析图已保存至: {output_path}")

        return avg_width, min_width, max_width

    return None, None, None

if __name__ == "__main__":
    # 分析30号图像
    image_path = Path("membrane_outputs/30_corrected_membrane.png")
    if image_path.exists():
        print(f"分析图像: {image_path}")
        analyze_grid_line_width(image_path)
    else:
        print(f"图像文件不存在: {image_path}")