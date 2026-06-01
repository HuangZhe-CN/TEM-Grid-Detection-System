#!/usr/bin/env python3
"""
精确网格扶正算法 - 专门针对网格图像设计
正确识别中心白色十字标记和角落白色正方形
"""

import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import glob
from dataclasses import dataclass
from typing import Tuple, List, Dict, Any, Optional

from grid_detection_system.utils.cv_unicode_io import imread_unicode, imwrite_unicode
from grid_detection_system.core.grid_filter import detect_grid_lines


@dataclass
class CornerSquare:
    """角落白色正方形的检测结果"""

    name: str
    center: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    area: float
    score: float

    def to_dict(self) -> Dict[str, Any]:
        x, y, w, h = self.bbox
        return {
            "name": self.name,
            "center_x": float(self.center[0]),
            "center_y": float(self.center[1]),
            "bbox": {
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
            },
            "area": float(self.area),
            "score": float(self.score),
        }

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial']
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False


def estimate_background_color(image: np.ndarray, strip: int = 80) -> Tuple[int, int, int]:
    """估算边缘背景色用于旋转填充"""
    h, w = image.shape[:2]
    band = max(5, min(strip, min(h, w) // 8))

    top = image[:band, :].reshape(-1, 3)
    bottom = image[h - band :, :].reshape(-1, 3)
    left = image[:, :band].reshape(-1, 3)
    right = image[:, w - band :].reshape(-1, 3)

    samples = np.vstack([top, bottom, left, right])
    median_color = np.median(samples, axis=0)

    # Ensure we return exactly 3 RGB values
    if len(median_color) >= 3:
        r, g, b = median_color[:3]
    else:
        # Fallback to default values if somehow we don't have 3 channels
        r, g, b = 255, 255, 255  # Default white background

    return (int(r), int(g), int(b))


class GridCrossCorrector:
    """
    精确的网格十字扶正算法
    专门针对具有中心十字标记和角落白色正方形的网格图像
    """

    def __init__(self, target_angle_deg: float = 45.0, tolerance_deg: float = 0.5):
        self.target_angle_deg = target_angle_deg
        self.target_angle_rad = math.radians(target_angle_deg)
        self.tolerance_deg = tolerance_deg
        self.debug_info = {}

    def detect_white_cross_center(self, image: np.ndarray) -> Tuple[float, float]:
        """检测中心的白色十字标记"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        height, width = gray.shape

        print(f"  图像尺寸: {width}x{height}")

        # 1. 检测白色区域
        _, white_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        # 2. 创建十字形结构元素进行形态学操作
        cross_size = max(15, min(width, height) // 200)
        if cross_size % 2 == 0:
            cross_size += 1

        # 十字形内核
        cross_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (cross_size, cross_size))

        # 形态学开运算，保留十字形状
        cross_enhanced = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, cross_kernel)

        # 3. 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cross_enhanced, connectivity=8)

        # 寻找最可能的十字标记
        img_center_x, img_center_y = width // 2, height // 2
        best_cross_center = (img_center_x, img_center_y)
        best_score = 0

        print(f"  检测到 {num_labels-1} 个白色连通域")

        for i in range(1, num_labels):  # 跳过背景
            area = stats[i, cv2.CC_STAT_AREA]
            cx, cy = centroids[i]

            # 距离图像中心的距离
            dist_to_center = math.hypot(cx - img_center_x, cy - img_center_y)

            # 面积过滤：十字标记应该有合理的大小
            min_area = (cross_size * cross_size) * 0.5
            max_area = (width * height) * 0.05

            if min_area <= area <= max_area:
                # 计算分数：面积适中且靠近中心
                center_factor = max(0, 1 - dist_to_center / (min(width, height) * 0.2))
                area_factor = min(1, area / max_area)
                score = area * center_factor * area_factor

                print(f"    候选 {i}: 中心({cx:.1f}, {cy:.1f}), 面积:{area}, 距离中心:{dist_to_center:.1f}, 分数:{score:.1f}")

                if score > best_score:
                    best_score = score
                    best_cross_center = (cx, cy)

        self.debug_info['cross_detection'] = {
            'candidates': num_labels - 1,
            'best_score': best_score,
            'final_center': best_cross_center
        }

        print(f"  十字中心定位: ({best_cross_center[0]:.2f}, {best_cross_center[1]:.2f})")
        return best_cross_center

    def detect_corner_white_squares(self, image: np.ndarray, *, update_debug: bool = True) -> List[CornerSquare]:
        """检测四个角落的白色正方形"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        height, width = gray.shape

        # 检测白色区域
        _, white_mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

        # 形态学操作增强白色区域连通性
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(white_mask, connectivity=8)

        corners: List[CornerSquare] = []
        corner_regions = {
            'top_left': (0, 0, width//3, height//3),
            'top_right': (width*2//3, 0, width, height//3),
            'bottom_left': (0, height*2//3, width//3, height),
            'bottom_right': (width*2//3, height*2//3, width, height)
        }

        print(f"  检测角落白色正方形，总连通域: {num_labels-1}")

        for corner_name, (x1, y1, x2, y2) in corner_regions.items():
            best_candidate: Optional[CornerSquare] = None
            best_score = 0

            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                cx, cy = centroids[i]

                # 检查是否在对应角落区域
                if x1 <= cx <= x2 and y1 <= cy <= y2:
                    # 面积过滤：角落正方形应该有一定大小
                    min_area = 1000
                    max_area = (width * height) * 0.1

                    if min_area <= area <= max_area:
                        # 计算宽高比，角落应该接近正方形
                        w_rect = stats[i, cv2.CC_STAT_WIDTH]
                        h_rect = stats[i, cv2.CC_STAT_HEIGHT]
                        aspect_ratio = min(w_rect, h_rect) / max(w_rect, h_rect) if max(w_rect, h_rect) > 0 else 0

                        # 位置分数：越靠近角落越好
                        if corner_name == 'top_left':
                            pos_score = 1 / (1 + math.hypot(cx - x1, cy - y1))
                        elif corner_name == 'top_right':
                            pos_score = 1 / (1 + math.hypot(cx - x2, cy - y1))
                        elif corner_name == 'bottom_left':
                            pos_score = 1 / (1 + math.hypot(cx - x1, cy - y2))
                        else:  # bottom_right
                            pos_score = 1 / (1 + math.hypot(cx - x2, cy - y2))

                        score = area * aspect_ratio * pos_score

                        if score > best_score:
                            best_score = score
                            left = int(stats[i, cv2.CC_STAT_LEFT])
                            top = int(stats[i, cv2.CC_STAT_TOP])
                            best_candidate = CornerSquare(
                                name=corner_name,
                                center=(float(cx), float(cy)),
                                bbox=(left, top, int(w_rect), int(h_rect)),
                                area=float(area),
                                score=float(score)
                            )

            if best_candidate:
                corners.append(best_candidate)
                print(
                    f"    {corner_name}: ({best_candidate.center[0]:.1f}, {best_candidate.center[1]:.1f}), "
                    f"分数:{best_candidate.score:.1f}"
                )

        if update_debug:
            self.debug_info['corner_detection'] = {
                'total_found': len(corners),
                'corners': [corner.to_dict() for corner in corners]
            }

        return corners

    def find_top_right_corner(self, corners: List[CornerSquare], image: np.ndarray) -> Tuple[float, float]:
        """从检测到的角落中找到右上角"""
        for corner in corners:
            if corner.name == 'top_right':
                cx, cy = corner.center
                print(f"  找到右上角白色正方形: ({cx:.2f}, {cy:.2f})")
                return (cx, cy)

        # 如果没有检测到右上角，使用几何推算
        print("  警告：未检测到右上角白色正方形，使用估算位置")

        # 寻找其他角落作为参考
        if corners:
            # 基于其他角落的位置推算
            corner_dict = {corner.name: corner for corner in corners}

            if 'top_left' in corner_dict and 'bottom_left' in corner_dict:
                tl = corner_dict['top_left']
                bl = corner_dict['bottom_left']
                estimated_width = abs(bl.center[1] - tl.center[1])
                return (tl.center[0] + estimated_width, tl.center[1])

            if 'top_left' in corner_dict and 'bottom_right' in corner_dict:
                tl = corner_dict['top_left']
                br = corner_dict['bottom_right']
                return (br.center[0], tl.center[1])

        # 最后的备选方案
        return (image.shape[1] * 0.85, image.shape[0] * 0.15)

    def calculate_angle_and_rotation(self, cross_center: Tuple[float, float],
                                   corner_point: Tuple[float, float]) -> Tuple[float, float, float]:
        """精确计算当前角度和所需旋转角度"""
        cx, cy = cross_center
        rx, ry = corner_point

        # 计算向量
        dx = rx - cx
        dy = ry - cy

        print(f"  向量: dx={dx:.2f}, dy={dy:.2f}")

        # 在图像坐标系中计算角度（y轴向下为正）
        # 转换到标准数学坐标系：将y坐标翻转
        dy_math = -dy  # 转换到数学坐标系

        # 计算角度（从正x轴逆时针测量）
        current_angle_rad = math.atan2(dy_math, dx)
        current_angle_deg = math.degrees(current_angle_rad)

        # 确保角度在[0, 360)范围内
        if current_angle_deg < 0:
            current_angle_deg += 360

        # 计算需要旋转的角度
        angle_diff = self.target_angle_deg - current_angle_deg

        # 选择最小旋转角度
        if angle_diff > 180:
            angle_diff -= 360
        elif angle_diff < -180:
            angle_diff += 360

        rotation_rad = math.radians(angle_diff)

        self.debug_info.update({
            'vector_dx': dx,
            'vector_dy': dy,
            'dy_math': dy_math,
            'current_angle_deg': current_angle_deg,
            'target_angle_deg': self.target_angle_deg,
            'rotation_needed_deg': angle_diff,
            'rotation_needed_rad': rotation_rad
        })

        print(f"  当前角度: {current_angle_deg:.2f}°")
        print(f"  目标角度: {self.target_angle_deg:.2f}°")
        print(f"  需要旋转: {angle_diff:.2f}°")

        return current_angle_deg, angle_diff, rotation_rad

    def rotate_image_precise(self, image: np.ndarray, angle_rad: float,
                           center: Tuple[float, float], border_color=None) -> Tuple[np.ndarray, np.ndarray]:
        """精确的图像旋转"""
        angle_deg = math.degrees(angle_rad)
        cx, cy = center

        # 创建旋转矩阵
        rotation_matrix = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

        # 获取背景色
        if border_color is None:
            border_color = estimate_background_color(image)

        # 执行旋转
        h, w = image.shape[:2]
        rotated = cv2.warpAffine(
            image,
            rotation_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_color
        )

        return rotated, rotation_matrix

    def apply_transform(self, point: Tuple[float, float], rotation_matrix: np.ndarray) -> Tuple[float, float]:
        """应用变换矩阵"""
        x, y = point
        new_x = rotation_matrix[0, 0] * x + rotation_matrix[0, 1] * y + rotation_matrix[0, 2]
        new_y = rotation_matrix[1, 0] * x + rotation_matrix[1, 1] * y + rotation_matrix[1, 2]
        return (new_x, new_y)

    def apply_grid_mask(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """保留9×9网格和角落白色正方形，其他区域填充为黑色"""

        mask_info: Dict[str, Any] = {
            'success': False,
            'grid_bounds': None,
            'corner_regions': [],
            'line_counts': {'horizontal': 0, 'vertical': 0}
        }

        if image is None or image.size == 0:
            mask_info['error'] = 'empty_image'
            return image, mask_info

        try:
            h_lines, v_lines = detect_grid_lines(image)
        except Exception as exc:
            mask_info['error'] = f'detect_grid_lines_failed: {exc}'
            return image, mask_info

        mask_info['line_counts'] = {'horizontal': len(h_lines), 'vertical': len(v_lines)}

        if len(h_lines) < 2 or len(v_lines) < 2:
            mask_info['error'] = 'insufficient_grid_lines'
            return image, mask_info

        height, width = image.shape[:2]

        h_boundaries = sorted(h_lines[:10]) if len(h_lines) >= 10 else sorted(h_lines)
        v_boundaries = sorted(v_lines[:10]) if len(v_lines) >= 10 else sorted(v_lines)

        top = max(0, h_boundaries[0])
        bottom = min(height, h_boundaries[-1])
        left = max(0, v_boundaries[0])
        right = min(width, v_boundaries[-1])

        margin = 2
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[max(0, top - margin):min(height, bottom + margin),
             max(0, left - margin):min(width, right + margin)] = 1

        corner_infos = self.detect_corner_white_squares(image, update_debug=False)
        corner_regions = []
        for corner in corner_infos:
            x, y, w, h = corner.bbox
            expand = max(2, int(max(w, h) * 0.15))
            x1 = max(0, x - expand)
            y1 = max(0, y - expand)
            x2 = min(width, x + w + expand)
            y2 = min(height, y + h + expand)

            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            if roi.ndim == 3:
                gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            else:
                gray_roi = roi.copy()

            _, binary_roi = cv2.threshold(gray_roi, 210, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            binary_roi = cv2.morphologyEx(binary_roi, cv2.MORPH_CLOSE, kernel, iterations=1)
            white_pixels = int(np.count_nonzero(binary_roi))

            if white_pixels > 0:
                mask_slice = mask[y1:y2, x1:x2]
                mask_slice[binary_roi > 0] = 1
                corner_regions.append({
                    'name': corner.name,
                    'mode': 'threshold',
                    'white_pixels': white_pixels,
                    'region': [int(x1), int(y1), int(x2), int(y2)]
                })
            else:
                fx1 = max(0, x)
                fy1 = max(0, y)
                fx2 = min(width, x + w)
                fy2 = min(height, y + h)
                mask[fy1:fy2, fx1:fx2] = 1
                corner_regions.append({
                    'name': corner.name,
                    'mode': 'fallback',
                    'region': [int(fx1), int(fy1), int(fx2), int(fy2)]
                })

        masked_image = image.copy()
        if image.ndim == 3:
            masked_image[mask == 0] = (0, 0, 0)
        else:
            masked_image[mask == 0] = 0

        mask_info.update({
            'success': True,
            'grid_bounds': {
                'top': int(top),
                'bottom': int(bottom),
                'left': int(left),
                'right': int(right)
            },
            'corner_regions': corner_regions
        })

        return masked_image, mask_info

    def create_detailed_comparison(self, original: np.ndarray, corrected: np.ndarray,
                                 cross_center: Tuple[float, float], corner_point: Tuple[float, float],
                                 rotated_cross: Tuple[float, float], rotated_corner: Tuple[float, float],
                                 current_angle: float, final_angle: float,
                                 rotation_applied: float, all_corners: List[CornerSquare],
                                 output_path: str):
        """创建详细的对比图"""

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

        # === 原始图像 ===
        ax1.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        ax1.set_title(f'原始图像\n连线角度: {current_angle:.2f}° (目标: {self.target_angle_deg}°)',
                     fontsize=14, fontweight='bold')

        # 绘制十字中心
        ax1.plot(cross_center[0], cross_center[1], 'r+', markersize=20, markeredgewidth=4, label='十字中心')

        # 绘制所有检测到的角落
        colors = {'top_left': 'purple', 'top_right': 'blue', 'bottom_left': 'orange', 'bottom_right': 'green'}
        for corner in all_corners:
            cx, cy = corner.center
            corner_name = corner.name
            color = colors.get(corner_name, 'gray')
            label = f'{corner_name.replace("_", " ").title()}'
            if corner_name == 'top_right':
                ax1.plot(cx, cy, 'bo', markersize=12, markeredgewidth=2, label=label)
            else:
                ax1.plot(cx, cy, 'o', color=color, markersize=8, alpha=0.7, label=label)

        # 绘制连线（十字中心到右上角）
        ax1.plot([cross_center[0], corner_point[0]], [cross_center[1], corner_point[1]],
                'cyan', linewidth=4, label=f'关键连线 ({current_angle:.1f}°)')

        # 绘制坐标系
        axis_length = 150
        ax1.arrow(cross_center[0], cross_center[1], axis_length, 0,
                 head_width=15, head_length=20, fc='red', ec='red', alpha=0.8, label='X轴')
        ax1.arrow(cross_center[0], cross_center[1], 0, axis_length,
                 head_width=15, head_length=20, fc='green', ec='green', alpha=0.8, label='Y轴')

        # 绘制目标45°参考线
        target_x = cross_center[0] + axis_length * math.cos(math.radians(45))
        target_y = cross_center[1] - axis_length * math.sin(math.radians(45))
        ax1.plot([cross_center[0], target_x], [cross_center[1], target_y],
                'orange', linewidth=3, linestyle='--', alpha=0.8, label='目标45°方向')

        ax1.legend(loc='lower left', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.axis('off')

        # === 扶正后图像 ===
        ax2.imshow(cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB))
        ax2.set_title(f'扶正后图像\n连线角度: {final_angle:.2f}° (旋转了 {rotation_applied:.2f}°)',
                     fontsize=14, fontweight='bold')

        # 绘制旋转后的特征点
        ax2.plot(rotated_cross[0], rotated_cross[1], 'r+', markersize=20, markeredgewidth=4, label='十字中心')
        ax2.plot(rotated_corner[0], rotated_corner[1], 'bo', markersize=12, markeredgewidth=2, label='右上角正方形')

        # 绘制旋转后的连线
        ax2.plot([rotated_cross[0], rotated_corner[0]], [rotated_cross[1], rotated_corner[1]],
                'cyan', linewidth=4, label=f'扶正后连线 ({final_angle:.1f}°)')

        # 绘制扶正后的坐标系
        ax2.arrow(rotated_cross[0], rotated_cross[1], axis_length, 0,
                 head_width=15, head_length=20, fc='red', ec='red', alpha=0.8, label='X轴')
        ax2.arrow(rotated_cross[0], rotated_cross[1], 0, axis_length,
                 head_width=15, head_length=20, fc='green', ec='green', alpha=0.8, label='Y轴')

        # 绘制理想45°参考线
        ideal_target_x = rotated_cross[0] + axis_length * math.cos(math.radians(45))
        ideal_target_y = rotated_cross[1] - axis_length * math.sin(math.radians(45))
        ax2.plot([rotated_cross[0], ideal_target_x], [rotated_cross[1], ideal_target_y],
                'orange', linewidth=3, linestyle='--', alpha=0.8, label='理想45°方向')

        # 显示精度信息
        angle_error = abs(final_angle - self.target_angle_deg)
        precision_text = f'角度误差: {angle_error:.2f}°'
        if angle_error <= self.tolerance_deg:
            precision_text += ' ✓ 达标'
            precision_color = 'green'
        else:
            precision_text += ' ✗ 超差'
            precision_color = 'red'

        ax2.text(0.02, 0.98, precision_text, transform=ax2.transAxes,
                fontsize=12, fontweight='bold', color=precision_color,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax2.legend(loc='lower left', fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.axis('off')

        # 添加总标题
        error_status = "精确扶正" if angle_error <= self.tolerance_deg else "需要调整"
        fig.suptitle(f'网格图像精确扶正对比 - {error_status}\n'
                    f'旋转角度: {rotation_applied:.2f}°，最终误差: {angle_error:.2f}°',
                    fontsize=16, fontweight='bold')

        plt.tight_layout()
        plt.subplots_adjust(top=0.88)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    def get_original_grid_boundaries(self, image: np.ndarray) -> Dict[str, List[int]]:
        """获取原始图像的网格边界（扶正前）"""
        try:
            h_lines, v_lines = detect_grid_lines(image)
            h, w = image.shape[:2]

            h_boundaries = self._prepare_boundaries_static(h_lines, h)
            v_boundaries = self._prepare_boundaries_static(v_lines, w)

            return {
                "horizontal": h_boundaries,
                "vertical": v_boundaries
            }
        except Exception as e:
            print(f"获取原始网格边界失败: {e}")
            return {"horizontal": [], "vertical": []}

    @staticmethod
    def _prepare_boundaries_static(lines: List[int], max_size: int) -> List[int]:
        """准备网格边界（静态方法）"""
        if not lines:
            # 均匀划分 9×9 网格（10条边界线）
            step = max_size / 9
            return [int(round(step * i)) for i in range(10)]

        sorted_lines = sorted(set(lines))

        # 确保起点与终点存在
        if sorted_lines[0] > 0:
            sorted_lines.insert(0, 0)
        if sorted_lines[-1] < max_size:
            sorted_lines.append(max_size)

        if len(sorted_lines) >= 10:
            return sorted_lines[:10]

        # 补全缺失的边界
        while len(sorted_lines) < 10:
            sorted_lines.append(max_size)
        return sorted_lines

    def process_single_image(self, image_path: str, output_dir: str = "./corrected_images") -> Dict:
        """处理单张图像"""
        os.makedirs(output_dir, exist_ok=True)

        filename = os.path.basename(image_path)
        base_name = os.path.splitext(filename)[0]

        print(f"\n{'='*80}")
        print(f"处理图像: {filename}")
        print(f"{'='*80}")

        # 重置调试信息
        self.debug_info = {}

        try:
            # 读取图像
            image = imread_unicode(image_path)
            if image is None:
                raise ValueError(f"无法读取图像: {filename}")

            # 0. 获取扶正前的网格边界
            print("0. 检测原始网格边界...")
            original_grid_boundaries = self.get_original_grid_boundaries(image)
            print(f"   原始网格边界 - 水平: {len(original_grid_boundaries['horizontal'])}条, 垂直: {len(original_grid_boundaries['vertical'])}条")

            # 1. 检测十字中心
            print("1. 检测中心白色十字标记...")
            cross_center = self.detect_white_cross_center(image)

            # 2. 检测角落白色正方形
            print("2. 检测角落白色正方形...")
            all_corners = self.detect_corner_white_squares(image)

            # 3. 找到右上角特征点
            print("3. 定位右上角白色正方形...")
            corner_point = self.find_top_right_corner(all_corners, image)

            # 4. 计算角度和旋转
            print("4. 计算角度和旋转量...")
            current_angle, rotation_deg, rotation_rad = self.calculate_angle_and_rotation(
                cross_center, corner_point)

            # 5. 执行旋转
            print("5. 执行图像旋转...")
            corrected, rotation_matrix = self.rotate_image_precise(
                image, rotation_rad, cross_center)

            # 6. 计算旋转后的坐标
            rotated_cross = self.apply_transform(cross_center, rotation_matrix)
            rotated_corner = self.apply_transform(corner_point, rotation_matrix)

            # 7. 验证旋转效果
            final_angle, _, _ = self.calculate_angle_and_rotation(rotated_cross, rotated_corner)
            angle_error = abs(final_angle - self.target_angle_deg)

            print(f"6. 验证旋转效果...")
            print(f"   旋转后角度: {final_angle:.2f}°")
            print(f"   角度误差: {angle_error:.2f}°")
            print(f"   是否达标: {'是' if angle_error <= self.tolerance_deg else '否'}")

            # 7+. 应用网格遮罩，仅保留9×9网格和角落白色正方形
            masked_corrected, mask_info = self.apply_grid_mask(corrected)
            if mask_info.get('success'):
                print("   已应用网格遮罩，背景填充为黑色")
            else:
                print(f"   网格遮罩失败，使用原始扶正结果 (原因: {mask_info.get('error', '未知')})")
            self.debug_info['grid_mask'] = mask_info
            corrected = masked_corrected

            # 8. 保存结果
            corrected_path = os.path.join(output_dir, f"{base_name}_grid_corrected.png")
            imwrite_unicode(corrected_path, corrected)

            comparison_path = os.path.join(output_dir, f"{base_name}_grid_comparison.png")
            self.create_detailed_comparison(
                image, corrected, cross_center, corner_point,
                rotated_cross, rotated_corner, current_angle, final_angle,
                rotation_deg, all_corners, comparison_path
            )

            print(f"7. 保存完成:")
            print(f"   扶正图像: {base_name}_grid_corrected.png")
            print(f"   对比图像: {base_name}_grid_comparison.png")

            # 返回结果
            result = {
                'success': True,
                'filename': filename,
                'original_angle': current_angle,
                'final_angle': final_angle,
                'rotation_applied': rotation_deg,
                'angle_error': angle_error,
                'within_tolerance': angle_error <= self.tolerance_deg,
                'cross_center': cross_center,
                'corner_point': corner_point,
                'all_corners': [corner.to_dict() for corner in all_corners],
                'debug_info': self.debug_info.copy(),
                'corrected_image': corrected,  # 添加扶正后的图像数组
                'original_grid_boundaries': original_grid_boundaries,  # 添加扶正前的网格边界
                'rotation_matrix': rotation_matrix.tolist()  # 添加旋转矩阵
            }

            return result

        except Exception as e:
            print(f"处理失败: {e}")
            import traceback
            traceback.print_exc()

            return {
                'success': False,
                'filename': filename,
                'error': str(e)
            }

    def process_images(self, input_dir: str = "./images", output_dir: str = "./corrected_images"):
        """批量处理图像"""
        # 获取图像文件
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tiff']
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(input_dir, ext)))
            image_files.extend(glob.glob(os.path.join(input_dir, ext.upper())))

        image_files = list(set(image_files))

        if not image_files:
            print(f"在 {input_dir} 中未找到图像文件")
            return []

        print(f"{'='*80}")
        print(f"精确网格扶正算法 - 批量处理")
        print(f"{'='*80}")
        print(f"目标角度: {self.target_angle_deg}°")
        print(f"容差范围: ±{self.tolerance_deg}°")
        print(f"图像数量: {len(image_files)}")

        results = []
        successful_count = 0
        precise_count = 0

        for i, image_path in enumerate(image_files):
            print(f"\n[{i+1}/{len(image_files)}]", end=" ")
            result = self.process_single_image(image_path, output_dir)
            results.append(result)

            if result['success']:
                successful_count += 1
                if result['within_tolerance']:
                    precise_count += 1

        # 打印总结
        print(f"\n{'='*80}")
        print(f"批量处理完成")
        print(f"{'='*80}")
        print(f"总图像数: {len(image_files)}")
        print(f"成功处理: {successful_count}")
        print(f"精确扶正: {precise_count}")
        print(f"成功率: {successful_count/len(image_files)*100:.1f}%")
        print(f"精确率: {precise_count/successful_count*100:.1f}%" if successful_count > 0 else "精确率: 0%")

        if successful_count > 0:
            errors = [r['angle_error'] for r in results if r['success']]
            avg_error = np.mean(errors)
            max_error = max(errors)
            min_error = min(errors)
            print(f"平均误差: {avg_error:.3f}°")
            print(f"最大误差: {max_error:.3f}°")
            print(f"最小误差: {min_error:.3f}°")

        return results


def main():
    # 创建精确网格扶正器
    corrector = GridCrossCorrector(target_angle_deg=45.0, tolerance_deg=0.5)

    # 处理图像
    results = corrector.process_images()

    return results


if __name__ == "__main__":
    main()