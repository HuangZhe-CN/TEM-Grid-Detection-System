#!/usr/bin/env python3
"""
Grid Filtering Script for Membrane Analysis

该脚本用于处理membrane_outputs输出的图片，对9x9网格中的小格子进行膜含量分析和筛选。
深蓝色区域为硅基底，浅蓝色区域为膜区域。
只保留含膜量≥75%的小格子，其余用黑色填充。
"""

import sys
import os
import logging
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional

from grid_detection_system.utils.cv_unicode_io import imread_unicode, imwrite_unicode

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("grid_filtering")

MEMBRANE_THRESHOLD = 0.75  # 膜含量阈值 75%


def list_membrane_images(input_dir: Path) -> List[Path]:
    """获取membrane_outputs目录中的所有图片"""
    if not input_dir.exists():
        return []

    # 查找所有png图片
    patterns = ["*.png", "*.jpg", "*.jpeg"]
    images = []
    for pattern in patterns:
        images.extend(input_dir.glob(pattern))

    return sorted(images)


def detect_grid_lines(image: np.ndarray) -> Tuple[List[int], List[int]]:
    """直接检测白色网格线位置 - 改进的自适应算法"""
    # 转换为灰度图
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    h, w = gray.shape
    logger.info(f"图像尺寸: {w}x{h}")

    # 自适应阈值检测算法
    def adaptive_threshold_detection(gray_img):
        """自适应阈值检测网格线"""
        # 1. 首先分析图像的亮度分布
        hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256])
        total_pixels = gray_img.size

        # 2. 找到合适的阈值范围
        # 计算图像的统计特征
        mean_intensity = np.mean(gray_img)
        std_intensity = np.std(gray_img)
        max_intensity = np.max(gray_img)

        logger.info(f"图像亮度统计: 均值={mean_intensity:.1f}, 标准差={std_intensity:.1f}, 最大值={max_intensity}")

        # 3. 根据图像特征自适应确定阈值序列
        base_threshold = max(mean_intensity + std_intensity, max_intensity * 0.7)

        # 创建阈值序列，从高到低尝试
        thresholds = []
        for i in range(8):
            threshold = base_threshold - i * 15
            if threshold < mean_intensity:
                break
            thresholds.append(int(threshold))

        # 确保包含一些固定的低阈值作为备选
        if thresholds[-1] > 200:
            thresholds.extend([200, 180, 160])

        logger.info(f"自适应阈值序列: {thresholds}")

        return thresholds

    def enhanced_line_detection(gray_img, threshold, min_strength_ratio=0.15, min_distance_ratio=0.05):
        """增强的线条检测算法"""
        # 1. 创建白色掩码
        white_mask = gray_img > threshold

        # 2. 形态学操作增强连续性
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))

        # 对不同方向进行增强
        enhanced_h = cv2.morphologyEx(white_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel_h)
        enhanced_v = cv2.morphologyEx(white_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel_v)

        # 3. 投影分析
        horizontal_projection = np.sum(enhanced_h, axis=1)
        vertical_projection = np.sum(enhanced_v, axis=0)

        # 4. 动态计算参数
        h, w = gray_img.shape
        min_h_distance = max(int(h * min_distance_ratio), 20)
        min_v_distance = max(int(w * min_distance_ratio), 20)

        # 5. 改进的峰值检测
        def find_line_peaks_enhanced(projection, min_strength, min_distance):
            """增强的峰值检测算法"""
            lines = []

            # 首先找到所有可能的候选点
            for i, strength in enumerate(projection):
                if strength > min_strength:
                    # 检查是否为局部最大值
                    window_size = 3
                    is_local_max = True
                    for offset in range(-window_size, window_size + 1):
                        if offset == 0:
                            continue
                        idx = i + offset
                        if 0 <= idx < len(projection):
                            if strength < projection[idx]:
                                is_local_max = False
                                break

                    if is_local_max:
                        lines.append((i, strength))

            # 对候选点按强度排序
            lines.sort(key=lambda x: x[1], reverse=True)

            # 贪心选择，确保最小间距
            selected_lines = []
            for pos, strength in lines:
                if not selected_lines or all(abs(pos - selected_pos) > min_distance for selected_pos in selected_lines):
                    selected_lines.append(pos)
                    if len(selected_lines) >= 12:  # 限制候选数量
                        break

            return selected_lines

        # 6. 找到投影峰值
        max_h_strength = np.max(horizontal_projection)
        max_v_strength = np.max(vertical_projection)

        # 动态调整强度阈值
        min_h_strength = max(max_h_strength * min_strength_ratio, w * 0.1)  # 至少覆盖10%的宽度
        min_v_strength = max(max_v_strength * min_strength_ratio, h * 0.1)  # 至少覆盖10%的高度

        horizontal_candidates = find_line_peaks_enhanced(horizontal_projection, min_h_strength, min_h_distance)
        vertical_candidates = find_line_peaks_enhanced(vertical_projection, min_v_strength, min_v_distance)

        return horizontal_candidates, vertical_candidates, threshold, (max_h_strength, max_v_strength)

    # 获取自适应阈值序列
    thresholds = adaptive_threshold_detection(gray)

    # 尝试不同阈值进行检测
    best_result = None
    best_score = 0

    for threshold in thresholds:
        h_candidates, v_candidates, used_threshold, strengths = enhanced_line_detection(gray, threshold)

        logger.info(f"使用阈值 {used_threshold}: 检测到 {len(h_candidates)} 条水平线候选, {len(v_candidates)} 条垂直线候选")

        # 计算这个结果的评分
        line_count_score = len(h_candidates) + len(v_candidates)
        strength_score = (strengths[0] + strengths[1]) / (gray.shape[0] + gray.shape[1])
        total_score = line_count_score * 0.7 + strength_score * 0.3

        logger.info(f"阈值 {used_threshold} 评分: 线条数={line_count_score}, 强度={strength_score:.3f}, 总分={total_score:.2f}")

        # 保存最佳结果
        if total_score > best_score:
            best_score = total_score
            best_result = (h_candidates, v_candidates, used_threshold)

        # 如果已经检测到足够多的线条，可以提前结束
        if len(h_candidates) >= 10 and len(v_candidates) >= 10:
            logger.info(f"阈值 {used_threshold} 检测到足够线条，停止尝试")
            break

    # 使用最佳结果
    if best_result:
        h_candidates, v_candidates, used_threshold = best_result
    else:
        # 如果所有阈值都失败，使用最后的尝试
        logger.warning("所有阈值检测效果不佳，使用最低阈值重新尝试")
        h_candidates, v_candidates, used_threshold, _ = enhanced_line_detection(
            gray, min(thresholds), min_strength_ratio=0.1, min_distance_ratio=0.03
        )

    # 排序并限制线条数量
    horizontal_lines = sorted(h_candidates[:12])  # 取最多12条候选线
    vertical_lines = sorted(v_candidates[:12])    # 取最多12条候选线

    logger.info(f"最终选择: {len(horizontal_lines)} 条水平线, {len(vertical_lines)} 条垂直线")

    # 确保我们有足够的线条来形成9x9网格
    if len(horizontal_lines) < 10 or len(vertical_lines) < 10:
        logger.warning(f"检测到的网格线不足: {len(horizontal_lines)}条水平线, {len(vertical_lines)}条垂直线")
        logger.warning("尝试更激进的检测参数...")

        # 使用最激进的参数重新检测
        h_candidates, v_candidates, _, _ = enhanced_line_detection(
            gray, min(gray.mean(), 150), min_strength_ratio=0.05, min_distance_ratio=0.02
        )

        horizontal_lines = sorted(h_candidates[:12])
        vertical_lines = sorted(v_candidates[:12])

        logger.info(f"激进检测后: {len(horizontal_lines)} 条水平线, {len(vertical_lines)} 条垂直线")

    # 如果仍然不足，创建均匀分布的虚拟网格线作为备选
    if len(horizontal_lines) < 10 or len(vertical_lines) < 10:
        logger.warning("网格线检测仍然不足，创建备选网格线")

        # 均匀分布的网格线
        if len(horizontal_lines) < 10:
            step_h = h // 9
            horizontal_lines = [i * step_h for i in range(10)]

        if len(vertical_lines) < 10:
            step_v = w // 9
            vertical_lines = [i * step_v for i in range(10)]

        logger.info(f"备选网格线: {len(horizontal_lines)} 条水平线, {len(vertical_lines)} 条垂直线")

    logger.info(f"最终检测结果: {len(horizontal_lines)} 条水平线, {len(vertical_lines)} 条垂直线")
    logger.info(f"水平线位置: {horizontal_lines}")
    logger.info(f"垂直线位置: {vertical_lines}")

    return horizontal_lines, vertical_lines


def refine_line_boundaries(gray: np.ndarray, line_positions: List[int], *, axis: str,
                           white_threshold: int = 245, strength_ratio: float = 0.55,
                           min_ratio: float = 0.02, max_expand: int = 24) -> List[Tuple[int, int]]:
    """根据灰度图精细推断每条网格线的真实上/下或左/右边界。

    Args:
        gray: 灰度图像。
        line_positions: 经过峰值检测的线条中心位置列表。
        axis: 'horizontal' 表示检测水平线（扫描行），'vertical' 表示检测垂直线（扫描列）。
        white_threshold: 判定为网格线的亮度阈值。
        strength_ratio: 相邻像素被视为同一网格线所需的强度比例。
        min_ratio: 防止强度过低导致阈值过小的下限。
        max_expand: 向两侧扩展的最大像素数，避免跨越到下一条网格线。

    Returns:
        每条线的 (start, end) 边界索引列表。
    """

    if gray.ndim != 2:
        raise ValueError("refine_line_boundaries 仅接受灰度图像")

    white_mask = gray >= white_threshold

    if axis == 'horizontal':
        projection = np.sum(white_mask, axis=1)
        span_length = white_mask.shape[1]
    elif axis == 'vertical':
        projection = np.sum(white_mask, axis=0)
        span_length = white_mask.shape[0]
    else:
        raise ValueError("axis 必须是 'horizontal' 或 'vertical'")

    normalized = projection / max(1, span_length)
    total_span = len(projection)

    refined_spans: List[Tuple[int, int]] = []

    for pos in line_positions:
        if total_span == 0:
            refined_spans.append((pos, pos))
            continue

        center = int(np.clip(pos, 0, total_span - 1))
        base_ratio = normalized[center]

        if base_ratio <= 0:
            refined_spans.append((center, center))
            continue

        threshold = max(base_ratio * strength_ratio, min_ratio)

        start = center
        steps = 0
        while start > 0 and steps < max_expand:
            if normalized[start - 1] >= threshold:
                start -= 1
                steps += 1
            else:
                break

        end = center
        steps = 0
        while end + 1 < total_span and steps < max_expand:
            if normalized[end + 1] >= threshold:
                end += 1
                steps += 1
            else:
                break

        refined_spans.append((start, end))

    return refined_spans


def extract_grid_cells(image: np.ndarray, h_lines: List[int], v_lines: List[int]) -> List[List[np.ndarray]]:
    """提取9x9网格的所有小格子"""
    if len(h_lines) < 10 or len(v_lines) < 10:
        logger.error("网格线数量不足，无法形成9x9网格")
        return []

    # 取前10条线（9个格子需要10条边界线）
    h_boundaries = sorted(h_lines[:10])
    v_boundaries = sorted(v_lines[:10])

    grid_cells = []

    for row in range(9):
        cell_row = []
        y1, y2 = h_boundaries[row], h_boundaries[row + 1]

        for col in range(9):
            x1, x2 = v_boundaries[col], v_boundaries[col + 1]

            # 提取小格子内容（不包含边界线）
            cell = image[y1+1:y2, x1+1:x2]
            cell_row.append(cell)

        grid_cells.append(cell_row)

    logger.info(f"成功提取 {len(grid_cells)}x{len(grid_cells[0])} 网格")
    return grid_cells


def analyze_membrane_content(cell: np.ndarray, row: int = -1, col: int = -1) -> float:
    """分析小格子中的膜含量

    基于BGR颜色空间精准区分深浅蓝色：
    - 深蓝色基底：B高，G/R低，整体较暗
    - 浅蓝色膜：B中等，G/R较高，整体较亮

    Args:
        cell: 小格子的图像

    Returns:
        膜含量比例 (0.0 - 1.0)
    """
    if cell.size == 0:
        return 0.0

    if len(cell.shape) == 3:
        # 分离BGR通道
        b, g, r = cv2.split(cell.astype(np.float32))

        # 计算总亮度
        total_intensity = (b + g + r) / 3

        # 排除黑色背景（总亮度过低）和白色网格线（总亮度过高）
        valid_mask = (total_intensity > 80) & (total_intensity < 230)

        if np.sum(valid_mask) == 0:
            return 1.0  # 没有有效区域，默认为膜区域

        # 在有效区域内分析
        valid_total = total_intensity[valid_mask]
        valid_b = b[valid_mask]
        valid_g = g[valid_mask]
        valid_r = r[valid_mask]

        # 计算蓝色占比
        blue_ratio = valid_b / (valid_b + valid_g + valid_r + 1e-6)

        # 深蓝色基底特征：蓝色占比高且总亮度低
        # 浅蓝色膜特征：蓝色占比中等且总亮度高

        # 简化的HSV亮度分析
        hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
        value = hsv[:, :, 2]  # 只使用亮度通道

        # 排除黑色背景和白色网格线
        valid_mask = (value > 80) & (value < 240)

        if np.sum(valid_mask) == 0:
            return 1.0

        # 计算有效区域的平均亮度
        valid_brightness = value[valid_mask]
        avg_brightness = float(np.mean(valid_brightness))  # type: ignore

        # 调试输出：显示亮度值
        logger.debug(f"平均亮度: {avg_brightness:.1f}")

        # 基于图像内容的膜含量分析
        # 计算颜色标准差作为纹理特征
        color_std = float(np.std(valid_brightness))  # type: ignore

        # 计算BGR通道的方差
        b_std = float(np.std(valid_b))  # type: ignore
        g_std = float(np.std(valid_g))  # type: ignore
        r_std = float(np.std(valid_r))  # type: ignore

        # 计算颜色均匀性 - 标准差越大说明颜色变化越大
        color_uniformity = (b_std + g_std + r_std) / 3.0

        # 计算蓝色通道占比的方差
        blue_ratio_std = float(np.std(blue_ratio))  # type: ignore

        logger.debug(f"颜色标准差: {color_std:.1f}, 颜色均匀性: {color_uniformity:.1f}, 蓝色比值方差: {blue_ratio_std:.3f}")

        # 多特征判断膜含量
        # 1. 亮度过低或过高的区域可能是问题区域
        # 2. 颜色变化大的区域可能是问题区域
        # 3. 蓝色比值不稳定的区域可能是问题区域

        problem_indicators = 0

        # 亮度异常
        if avg_brightness < 205 or avg_brightness > 237:
            problem_indicators += 1

        # 颜色变化大
        if color_uniformity > 15:
            problem_indicators += 1

        # 蓝色比值不稳定
        if blue_ratio_std > 0.08:
            problem_indicators += 1

        # 简化判断：基于问题指示器计算膜含量
        # 问题指示器越多，膜含量越低
        membrane_ratio = max(0.0, 1.0 - (problem_indicators * 0.3))
        return membrane_ratio

    else:
        # 灰度图处理
        valid_mask = (cell > 80) & (cell < 230)
        if np.sum(valid_mask) == 0:
            return 1.0

        valid_values = cell[valid_mask]
        threshold = np.percentile(valid_values, 50)

        membrane_pixels = np.sum(cell[valid_mask] >= threshold)
        total_pixels = np.sum(valid_mask)
        membrane_ratio = membrane_pixels / total_pixels

    return membrane_ratio


def filter_grid_by_membrane_content(image: np.ndarray, image_path: str = "") -> Tuple[np.ndarray, List[int], List[int]]:
    """对网格进行膜含量筛选"""
    # 检测网格线
    h_lines, v_lines = detect_grid_lines(image)

    if len(h_lines) < 10 or len(v_lines) < 10:
        logger.error("无法检测到完整的9x9网格")
        # 统一返回三元组，避免调用方解包失败
        return image, h_lines, v_lines

    # 提取网格单元
    grid_cells = extract_grid_cells(image, h_lines, v_lines)
    if not grid_cells:
        return image, h_lines, v_lines

    # 复制原图作为输出
    filtered_image = image.copy()

    # 取前10条线作为网格边界
    h_boundaries = sorted(h_lines[:10])
    v_boundaries = sorted(v_lines[:10])

    # 之前重复三次的相同代码去重
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    horizontal_spans = refine_line_boundaries(gray, h_boundaries, axis='horizontal')
    vertical_spans = refine_line_boundaries(gray, v_boundaries, axis='vertical')
    inner_padding = 1

    # 手动输入需要筛掉的格子
    print(f"\n正在处理图像: {os.path.basename(str(image_path))}")
    print("请输入需要筛掉的格子编号（如：11表示(1,1)，14表示(1,4)，29表示(2,9)）")
    print("多个格子用空格分隔，如：11 14 29")
    print("直接按回车跳过该图像")

    user_input = input("输入格子编号: ").strip()

    if not user_input:
        logger.info("跳过该图像")
        return image, h_boundaries, v_boundaries

    # 解析用户输入
    try:
        cell_numbers = user_input.split()
        cells_to_filter = []

        for cell_num in cell_numbers:
            if len(cell_num) != 2 or not cell_num.isdigit():
                logger.error(f"无效格子编号: {cell_num}，格式应为两位数字如11、29等")
                continue

            row = int(cell_num[0])
            col = int(cell_num[1])

            if row < 1 or row > 9 or col < 1 or col > 9:
                logger.error(f"格子编号超出范围: {cell_num}，行列应在1-9之间")
                continue

            cells_to_filter.append((row, col))

        if not cells_to_filter:
            logger.info("没有有效的格子编号，跳过该图像")
            return image, h_boundaries, v_boundaries

        logger.info(f"将要筛掉的格子: {cells_to_filter}")

    except Exception as e:
        logger.error(f"解析输入失败: {e}")
        return image, h_boundaries, v_boundaries

    # 处理指定的格子
    for row, col in cells_to_filter:
        top_span = horizontal_spans[row - 1]
        bottom_span = horizontal_spans[row]
        left_span = vertical_spans[col - 1]
        right_span = vertical_spans[col]

        fill_y1 = max(0, min(top_span[1] + inner_padding, filtered_image.shape[0]))
        fill_y2 = max(0, min(bottom_span[0] - inner_padding, filtered_image.shape[0]))
        fill_x1 = max(0, min(left_span[1] + inner_padding, filtered_image.shape[1]))
        fill_x2 = max(0, min(right_span[0] - inner_padding, filtered_image.shape[1]))

        logger.info(
            f"格子 ({row},{col}) 边界: 行({top_span[0]}-{bottom_span[1]}), 列({left_span[0]}-{right_span[1]})"
        )

        if fill_y2 > fill_y1 and fill_x2 > fill_x1:
            filtered_image[fill_y1:fill_y2, fill_x1:fill_x2] = 0
            logger.info(f"格子 ({row},{col}) 已填充黑色 [{fill_y1}:{fill_y2}, {fill_x1}:{fill_x2}]")
        else:
            logger.warning(f"格子 ({row},{col}) 填充区域无效: y[{fill_y1}:{fill_y2}], x[{fill_x1}:{fill_x2}]")

    return filtered_image, h_boundaries, v_boundaries


def filter_grid_by_gui_input(image: np.ndarray, grid_cells_input: str = "",
                           image_path: str = "") -> Tuple[np.ndarray, List[int], List[int]]:
    """为GUI界面设计的网格筛选函数

    Args:
        image: 输入图像（通常是扶正后的图像）
        grid_cells_input: GUI输入的格子编号字符串，如 "11 14 29"
        image_path: 图像路径（用于日志）

    Returns:
        过滤后的图像，水平线位置，垂直线位置
    """
    # 检测网格线
    h_lines, v_lines = detect_grid_lines(image)

    if len(h_lines) < 10 or len(v_lines) < 10:
        logger.error("无法检测到完整的9x9网格")
        return image, h_lines, v_lines

    # 提取网格单元
    grid_cells = extract_grid_cells(image, h_lines, v_lines)
    if not grid_cells:
        return image, h_lines, v_lines

    # 复制原图作为输出
    filtered_image = image.copy()

    # 取前10条线作为网格边界
    h_boundaries = sorted(h_lines[:10])
    v_boundaries = sorted(v_lines[:10])

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    horizontal_spans = refine_line_boundaries(gray, h_boundaries, axis='horizontal')
    vertical_spans = refine_line_boundaries(gray, v_boundaries, axis='vertical')
    inner_padding = 1

    # 如果没有输入格子编号，直接返回原图
    if not grid_cells_input.strip():
        logger.info("未指定需要筛选的格子，返回原图")
        return image, h_boundaries, v_boundaries

    # 解析GUI输入的格子编号
    try:
        cells_to_filter = []
        cell_numbers = grid_cells_input.split()

        for cell_num in cell_numbers:
            # 支持两种格式: "11" 或 "(1,1)"
            if cell_num.startswith("(") and cell_num.endswith(")"):
                # 处理 "(1,1)" 格式
                coord_str = cell_num.strip("()")
                parts = coord_str.split(",")
                if len(parts) == 2:
                    try:
                        row = int(parts[0].strip())
                        col = int(parts[1].strip())
                    except ValueError:
                        logger.error(f"无效格子编号: {cell_num}")
                        continue
                else:
                    logger.error(f"无效格子编号格式: {cell_num}")
                    continue
            elif len(cell_num) == 2 and cell_num.isdigit():
                # 处理 "11" 格式
                row = int(cell_num[0])
                col = int(cell_num[1])
            else:
                logger.error(f"无效格子编号: {cell_num}，支持格式: 11 或 (1,1)")
                continue

            if row < 1 or row > 9 or col < 1 or col > 9:
                logger.error(f"格子编号超出范围: {cell_num}，行列应在1-9之间")
                continue

            cells_to_filter.append((row, col))

        if not cells_to_filter:
            logger.info("没有有效的格子编号，返回原图")
            return image, h_boundaries, v_boundaries

        logger.info(f"将要筛掉的格子: {cells_to_filter}")

    except Exception as e:
        logger.error(f"解析格子编号失败: {e}")
        return image, h_boundaries, v_boundaries

    # 处理指定的格子
    for row, col in cells_to_filter:
        top_span = horizontal_spans[row - 1]
        bottom_span = horizontal_spans[row]
        left_span = vertical_spans[col - 1]
        right_span = vertical_spans[col]

        fill_y1 = max(0, min(top_span[1] + inner_padding, filtered_image.shape[0]))
        fill_y2 = max(0, min(bottom_span[0] - inner_padding, filtered_image.shape[0]))
        fill_x1 = max(0, min(left_span[1] + inner_padding, filtered_image.shape[1]))
        fill_x2 = max(0, min(right_span[0] - inner_padding, filtered_image.shape[1]))

        logger.info(
            f"格子 ({row},{col}) 边界: 行({top_span[0]}-{bottom_span[1]}), 列({left_span[0]}-{right_span[1]})"
        )

        if fill_y2 > fill_y1 and fill_x2 > fill_x1:
            filtered_image[fill_y1:fill_y2, fill_x1:fill_x2] = 0
            logger.info(f"格子 ({row},{col}) 已填充黑色 [{fill_y1}:{fill_y2}, {fill_x1}:{fill_x2}]")
        else:
            logger.warning(f"格子 ({row},{col}) 填充区域无效: y[{fill_y1}:{fill_y2}], x[{fill_x1}:{fill_x2}]")

    return filtered_image, h_boundaries, v_boundaries


def process_image(image_path: Path, output_dir: Path) -> Optional[Path]:
    """处理单张图片"""
    image = imread_unicode(image_path)
    if image is None:
        logger.error(f"无法读取图像: {image_path}")
        return None

    logger.info(f"开始处理图像: {image_path.name}")

    # 执行网格筛选
    filtered_image, h_boundaries, v_boundaries = filter_grid_by_membrane_content(image, str(image_path))

    # 保存结果
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_filtered.png"

    success = imwrite_unicode(output_path, filtered_image)
    if not success:
        logger.error(f"保存失败: {output_path}")
        return None

    logger.info(f"处理完成: {image_path.name} -> {output_path.name}")

    # 生成带编号的网格图
    create_grid_annotation(image, h_boundaries, v_boundaries, output_dir, image_path.stem)

    return output_path


def create_grid_annotation(image: np.ndarray, h_lines: List[int], v_lines: List[int],
                          output_dir: Path, image_name: str) -> None:
    """创建带有9×9网格编号标注的图像"""
    # 复制原图
    annotated = image.copy()

    # 在每个格子中心绘制编号
    for row in range(9):
        for col in range(9):
            # 计算格子中心
            y1, y2 = h_lines[row], h_lines[row + 1]
            x1, x2 = v_lines[col], v_lines[col + 1]

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # 格子编号
            grid_number = f"({row+1},{col+1})"

            # 绘制白色背景
            text_size = cv2.getTextSize(grid_number, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            bg_x1 = center_x - text_size[0] // 2 - 5
            bg_y1 = center_y - text_size[1] // 2 - 5
            bg_x2 = center_x + text_size[0] // 2 + 5
            bg_y2 = center_y + text_size[1] // 2 + 5

            cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), (255, 255, 255), -1)

            # 绘制黑色文字
            cv2.putText(annotated, grid_number,
                       (center_x - text_size[0] // 2, center_y + text_size[1] // 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    # 保存标注图
    annotation_path = output_dir / f"{image_name}_grid_numbers.png"
    success = imwrite_unicode(annotation_path, annotated)
    if success:
        logger.info(f"网格编号图已生成: {annotation_path.name}")
    else:
        logger.error(f"网格编号图生成失败: {annotation_path}")


def main():
    """主函数"""
    current_dir = Path(__file__).resolve().parent
    input_dir = current_dir / "membrane_outputs"
    output_dir = current_dir / "grid_filter_imgs"

    # 获取输入图片
    images = list_membrane_images(input_dir)
    if not images:
        print(f"在 {input_dir} 中未找到图片文件")
        return

    print(f"找到 {len(images)} 张图片待处理")

    # 处理所有图片
    for image_path in images:
        try:
            result_path = process_image(image_path, output_dir)
            if result_path:
                print(f"[SUCCESS] 成功处理: {result_path.name}")
            else:
                print(f"[FAILED] 处理失败: {image_path.name}")
        except Exception as e:
            logger.error(f"处理图片 {image_path.name} 时出错: {e}")

    print(f"\n所有图片处理完成，结果保存在: {output_dir}")


def process_single_image(image_path: str, membrane_threshold: float = 0.75,
                        grid_size: int = 9, white_threshold: int = 250,
                        grid_cells_to_filter: str = "") -> Optional[np.ndarray]:
    """
    处理单个图像 - 为GUI界面提供的简化接口

    Args:
        image_path: 图像路径（通常是扶正后的图像）
        membrane_threshold: 膜含量阈值（暂未使用，保留向后兼容）
        grid_size: 网格尺寸（暂未使用，保留向后兼容）
        white_threshold: 白色阈值（暂未使用，保留向后兼容）
        grid_cells_to_filter: 需要筛选的格子编号，如 "11 14 29"

    Returns:
        处理后的图像数组，失败时返回None
    """
    try:
        # 读取图像（通常是扶正后的图像）
        image = imread_unicode(image_path)
        if image is None:
            logger.error(f"无法读取图像: {image_path}")
            return None

        # 执行网格过滤 - 使用GUI友好的函数
        filtered_image, h_lines, v_lines = filter_grid_by_gui_input(
            image, grid_cells_to_filter, image_path
        )

        return filtered_image

    except Exception as e:
        logger.error(f"处理图像 {image_path} 时出错: {e}")
        return None


def process_corrected_image(corrected_image: np.ndarray, grid_cells_to_filter: str = "",
                          image_name: str = "") -> Optional[np.ndarray]:
    """
    处理扶正后的图像 - 直接传入图像数组

    Args:
        corrected_image: 扶正后的图像数组
        grid_cells_to_filter: 需要筛选的格子编号，如 "11 14 29"
        image_name: 图像名称（用于日志）

    Returns:
        处理后的图像数组，失败时返回None
    """
    try:
        if corrected_image is None:
            logger.error("输入图像为空")
            return None

        # 执行网格过滤
        filtered_image, h_lines, v_lines = filter_grid_by_gui_input(
            corrected_image, grid_cells_to_filter, image_name
        )

        return filtered_image

    except Exception as e:
        logger.error(f"处理扶正图像时出错: {e}")
        return None


if __name__ == "__main__":
    main()