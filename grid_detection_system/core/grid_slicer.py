#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强网格切图模块

专为缺陷识别工作流设计的9×9网格切分器，支持：
1. 扶正后图像的精确网格切分
2. 与缺陷检测模块的无缝集成
3. 高质量的子图提取和保存
4. 详细的切分统计和错误处理
"""

import os
import logging
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import json
from datetime import datetime
from dataclasses import dataclass

from grid_detection_system.utils.cv_unicode_io import imread_unicode, imwrite_unicode
from grid_detection_system.core.grid_filter import detect_grid_lines, refine_line_boundaries

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("grid_slicing")


@dataclass
class GridSlice:
    """单个网格切片数据结构"""
    row: int  # 行号 (1-9)
    col: int  # 列号 (1-9)
    cell_image: np.ndarray  # 切片图像数组
    bbox: Tuple[int, int, int, int]  # 在原图中的边界 (x1, y1, x2, y2)
    center: Tuple[int, int]  # 网格中心坐标
    area: int  # 网格面积
    is_valid: bool = True  # 切片是否有效
    error_message: str = ""  # 错误信息（如果有）


@dataclass
class SlicingResult:
    """网格切分结果数据结构"""
    success: bool
    original_image: np.ndarray  # 原始图像
    grid_slices: List[List[Optional[GridSlice]]]  # 9×9的切片数组
    grid_boundaries: Dict[str, List[int]]  # 网格边界信息
    h_lines: List[int]  # 水平线位置
    v_lines: List[int]  # 垂直线位置
    statistics: Dict[str, Any]  # 统计信息
    error_message: str = ""

    def get_all_valid_slices(self) -> List[GridSlice]:
        """获取所有有效的切片"""
        valid_slices = []
        for row in self.grid_slices:
            for slice_obj in row:
                if slice_obj and slice_obj.is_valid:
                    valid_slices.append(slice_obj)
        return valid_slices

    def get_slice_by_position(self, row: int, col: int) -> Optional[GridSlice]:
        """根据位置获取切片"""
        if 1 <= row <= 9 and 1 <= col <= 9:
            return self.grid_slices[row - 1][col - 1]
        return None

    def get_success_rate(self) -> float:
        """获取切分成功率"""
        total = len(self.grid_slices) * len(self.grid_slices[0]) if self.grid_slices else 0
        if total == 0:
            return 0.0
        valid_count = len(self.get_all_valid_slices())
        return valid_count / total


class GridSlicer:
    """
    增强网格切图器

    专为缺陷识别工作流设计，接收扶正后的图像进行精确切分
    """

    def __init__(self, grid_size: int = 9, padding: int = 1, output_format: str = 'png'):
        """
        初始化网格切图器

        Args:
            grid_size: 网格尺寸，固定为9×9
            padding: 切片内边距，避免包含网格线
            output_format: 输出格式，支持'png'或'jpg'
        """
        self.grid_size = grid_size
        self.padding = padding
        self.output_format = output_format.lower()

        # 验证参数
        if grid_size != 9:
            logger.warning("网格切图器专为9×9网格设计，强制使用grid_size=9")
            self.grid_size = 9

        if self.output_format not in ['png', 'jpg', 'jpeg']:
            raise ValueError(f"不支持的输出格式: {output_format}，支持格式: png, jpg")

        logger.info(f"网格切图器初始化完成: {grid_size}×{grid_size}, padding={padding}, format={output_format}")

    def detect_grid_boundaries(self, image: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        检测扶正后图像的网格边界

        Args:
            image: 输入的扶正后图像

        Returns:
            (水平线位置列表, 垂直线位置列表)
        """
        logger.info("开始检测扶正后图像的网格边界...")

        # 使用现有的网格线检测功能
        h_lines, v_lines = detect_grid_lines(image)

        logger.info(f"检测到 {len(h_lines)} 条水平线, {len(v_lines)} 条垂直线")

        # 确保有足够的线条形成9×9网格
        if len(h_lines) < 10 or len(v_lines) < 10:
            logger.warning(f"网格线数量不足: 水平线{len(h_lines)}条, 垂直线{len(v_lines)}条")
            # 尝试补充缺失的线条
            h_lines = self._ensure_complete_grid(h_lines, image.shape[0])
            v_lines = self._ensure_complete_grid(v_lines, image.shape[1])

        return h_lines, v_lines

    def _ensure_complete_grid(self, lines: List[int], max_size: int) -> List[int]:
        """确保网格线完整，补充缺失的线条"""
        if len(lines) >= 10:
            return sorted(lines[:10])

        # 如果线条不足，均匀分布
        step = max_size / 9
        complete_lines = [int(round(step * i)) for i in range(10)]

        # 保留检测到的线条，补充缺失的
        detected_set = set(sorted(lines))
        for i, pos in enumerate(complete_lines):
            if len(detected_set) >= 10:
                break
            if pos not in detected_set:
                detected_set.add(pos)

        return sorted(list(detected_set))[:10]

    def slice_grid_image(self, image: np.ndarray) -> SlicingResult:
        """
        对扶正后的图像进行网格切分

        Args:
            image: 扶正后的图像数组

        Returns:
            详细的切分结果
        """
        if image is None or image.size == 0:
            return SlicingResult(
                success=False,
                original_image=np.array([]),
                grid_slices=[],
                grid_boundaries={"horizontal": [], "vertical": []},
                h_lines=[],
                v_lines=[],
                statistics={"error": "输入图像为空"},
                error_message="输入图像为空"
            )

        logger.info(f"开始切分扶正后图像，尺寸: {image.shape}")

        try:
            # 1. 检测网格边界
            h_lines, v_lines = self.detect_grid_boundaries(image)

            if len(h_lines) < 10 or len(v_lines) < 10:
                error_msg = f"无法检测到完整的9×9网格: 水平线{len(h_lines)}条, 垂直线{len(v_lines)}条"
                logger.error(error_msg)
                return SlicingResult(
                    success=False,
                    original_image=image,
                    grid_slices=[],
                    grid_boundaries={"horizontal": h_lines, "vertical": v_lines},
                    h_lines=h_lines,
                    v_lines=v_lines,
                    statistics={"grid_detection_error": error_msg},
                    error_message=error_msg
                )

            # 2. 精细化边界
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            horizontal_spans = refine_line_boundaries(gray, h_lines, axis='horizontal')
            vertical_spans = refine_line_boundaries(gray, v_lines, axis='vertical')

            # 3. 执行切分
            grid_slices = []
            successful_slices = 0
            failed_slices = 0
            slice_areas = []

            for row in range(9):
                row_slices = []
                for col in range(9):
                    try:
                        # 计算网格边界
                        top_span = horizontal_spans[row]
                        bottom_span = horizontal_spans[row + 1]
                        left_span = vertical_spans[col]
                        right_span = vertical_spans[col + 1]

                        # 提取网格内容（避免包含网格线）
                        y1 = max(0, min(top_span[1] + self.padding, image.shape[0]))
                        y2 = max(0, min(bottom_span[0] - self.padding, image.shape[0]))
                        x1 = max(0, min(left_span[1] + self.padding, image.shape[1]))
                        x2 = max(0, min(right_span[0] - self.padding, image.shape[1]))

                        # 验证边界有效性
                        if y2 <= y1 or x2 <= x1:
                            raise ValueError(f"无效边界: y[{y1}:{y2}], x[{x1}:{x2}]")

                        # 提取切片
                        cell_image = image[y1:y2, x1:x2]

                        if cell_image.size == 0:
                            raise ValueError("提取的切片为空")

                        # 计算网格中心
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2

                        # 计算面积
                        area = (x2 - x1) * (y2 - y1)

                        # 创建切片对象
                        slice_obj = GridSlice(
                            row=row + 1,  # 行号从1开始
                            col=col + 1,  # 列号从1开始
                            cell_image=cell_image,
                            bbox=(x1, y1, x2, y2),
                            center=(center_x, center_y),
                            area=area,
                            is_valid=True
                        )

                        row_slices.append(slice_obj)
                        successful_slices += 1
                        slice_areas.append(area)

                        logger.debug(f"格子 ({row+1},{col+1}) 切分成功: 尺寸 {cell_image.shape}")

                    except Exception as e:
                        # 创建无效切片对象
                        error_slice = GridSlice(
                            row=row + 1,
                            col=col + 1,
                            cell_image=np.array([]),
                            bbox=(0, 0, 0, 0),
                            center=(0, 0),
                            area=0,
                            is_valid=False,
                            error_message=str(e)
                        )
                        row_slices.append(error_slice)
                        failed_slices += 1
                        logger.warning(f"格子 ({row+1},{col+1}) 切分失败: {e}")

                grid_slices.append(row_slices)

            # 4. 计算统计信息
            statistics = {
                "total_cells": 81,
                "successful_slices": successful_slices,
                "failed_slices": failed_slices,
                "success_rate": successful_slices / 81,
                "average_slice_area": np.mean(slice_areas) if slice_areas else 0,
                "min_slice_area": np.min(slice_areas) if slice_areas else 0,
                "max_slice_area": np.max(slice_areas) if slice_areas else 0,
                "slice_area_std": np.std(slice_areas) if slice_areas else 0,
                "image_shape": image.shape,
                "grid_boundaries_count": {
                    "horizontal": len(h_lines),
                    "vertical": len(v_lines)
                }
            }

            # 5. 创建结果对象
            result = SlicingResult(
                success=True,
                original_image=image,
                grid_slices=grid_slices,
                grid_boundaries={
                    "horizontal": h_lines[:10],
                    "vertical": v_lines[:10]
                },
                h_lines=h_lines[:10],
                v_lines=v_lines[:10],
                statistics=statistics
            )

            logger.info(f"网格切分完成: {successful_slices}/81 成功, 成功率: {statistics['success_rate']:.2%}")
            return result

        except Exception as e:
            error_msg = f"网格切分过程中出错: {str(e)}"
            logger.error(error_msg)
            return SlicingResult(
                success=False,
                original_image=image,
                grid_slices=[],
                grid_boundaries={"horizontal": h_lines, "vertical": v_lines},
                h_lines=h_lines,
                v_lines=v_lines,
                statistics={"error": error_msg},
                error_message=error_msg
            )

    def save_slices(self, result: SlicingResult, output_dir: Path,
                    prefix: str = "slice") -> Dict[int, Dict[int, Path]]:
        """
        保存所有切片到文件

        Args:
            result: 切分结果
            output_dir: 输出目录
            prefix: 文件名前缀

        Returns:
            字典形式的文件路径映射 {row: {col: file_path}}
        """
        if not result.success:
            logger.error("切分结果无效，无法保存切片")
            return {}

        output_dir.mkdir(parents=True, exist_ok=True)
        file_paths = {}

        for row_idx, row_slices in enumerate(result.grid_slices):
            file_paths[row_idx + 1] = {}
            for col_idx, slice_obj in enumerate(row_slices):
                if slice_obj and slice_obj.is_valid:
                    # 生成文件名：前缀_行号_列号.格式
                    filename = f"{prefix}_r{slice_obj.row:02d}_c{slice_obj.col:02d}.{self.output_format}"
                    file_path = output_dir / filename

                    # 保存切片
                    success = imwrite_unicode(file_path, slice_obj.cell_image)
                    if success:
                        file_paths[row_idx + 1][col_idx + 1] = file_path
                        logger.debug(f"保存切片: {filename}")
                    else:
                        logger.error(f"保存切片失败: {filename}")
                else:
                    logger.warning(f"跳过无效切片: ({row_idx+1},{col_idx+1})")

        logger.info(f"切片保存完成，输出目录: {output_dir}")
        return file_paths

    def create_grid_overview(self, result: SlicingResult, output_path: Path) -> bool:
        """
        创建网格概览图，显示网格划分情况

        Args:
            result: 切分结果
            output_path: 输出路径

        Returns:
            是否成功
        """
        if not result.success:
            logger.error("切分结果无效，无法创建概览图")
            return False

        try:
            # 复制原图
            overview = result.original_image.copy()

            # 绘制网格线和编号
            for row_slices in result.grid_slices:
                for slice_obj in row_slices:
                    if slice_obj and slice_obj.is_valid:
                        x1, y1, x2, y2 = slice_obj.bbox

                        # 绘制网格边界
                        cv2.rectangle(overview, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        # 绘制网格编号
                        text = f"({slice_obj.row},{slice_obj.col})"
                        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                        text_x = slice_obj.center[0] - text_size[0] // 2
                        text_y = slice_obj.center[1] + text_size[1] // 2

                        # 绘制文字背景
                        cv2.rectangle(overview,
                                    (text_x - 5, text_y - text_size[1] - 5),
                                    (text_x + text_size[0] + 5, text_y + 5),
                                    (255, 255, 255), -1)

                        # 绘制文字
                        cv2.putText(overview, text, (text_x, text_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # 保存概览图
            success = imwrite_unicode(output_path, overview)

            if success:
                logger.info(f"网格概览图保存成功: {output_path}")
                return True
            else:
                logger.error(f"网格概览图保存失败: {output_path}")
                return False

        except Exception as e:
            logger.error(f"创建网格概览图时出错: {str(e)}")
            return False


# 便捷函数接口
def slice_corrected_image(corrected_image: np.ndarray, output_dir: str = "./slices",
                         prefix: str = "slice", padding: int = 1,
                         output_format: str = 'png') -> Optional[SlicingResult]:
    """
    便捷函数：切分扶正后的图像

    Args:
        corrected_image: 扶正后的图像数组
        output_dir: 输出目录
        prefix: 文件名前缀
        padding: 切片内边距
        output_format: 输出格式

    Returns:
        切分结果，失败时返回None
    """
    try:
        # 创建切分器
        slicer = GridSlicer(padding=padding, output_format=output_format)

        # 执行切分
        result = slicer.slice_grid_image(corrected_image)

        if result.success:
            # 保存切片
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            file_paths = slicer.save_slices(result, output_path / "slices", prefix)

            # 创建概览图
            overview_path = output_path / f"{prefix}_grid_overview.png"
            slicer.create_grid_overview(result, overview_path)

            logger.info(f"切分完成，保存到: {output_dir}")
            logger.info(f"统计信息: {result.statistics}")

        return result

    except Exception as e:
        logger.error(f"切分扶正图像失败: {str(e)}")
        return None


def process_and_save_slices(result: SlicingResult, output_dir: str,
                           prefix: str = "slice") -> Dict[int, Dict[int, Path]]:
    """
    处理并保存切分结果

    Args:
        result: 切分结果
        output_dir: 输出目录
        prefix: 文件名前缀

    Returns:
        文件路径映射
    """
    if not result.success:
        logger.error("切分结果无效")
        return {}

    slicer = GridSlicer()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存切片
    file_paths = slicer.save_slices(result, output_path / "slices", prefix)

    # 创建概览图
    overview_path = output_path / f"{prefix}_grid_overview.png"
    slicer.create_grid_overview(result, overview_path)

    return file_paths


def slice_grid_image(image_path: str, output_dir: str, grid_size: int = 9,
                    output_format: str = 'png', auto_correct: bool = True,
                    padding: int = 1) -> Optional[Dict[str, Any]]:
    """
    单个图像的网格切分功能

    Args:
        image_path: 输入图像路径
        output_dir: 输出目录
        grid_size: 网格尺寸 (固定为9)
        output_format: 输出格式
        auto_correct: 是否自动扶正
        padding: 切片内边距

    Returns:
        包含切分结果的字典，失败时返回None
    """
    try:
        from pathlib import Path
        from grid_detection_system.core.grid_corrector import GridCrossCorrector

        if grid_size != 9:
            logger.warning("网格切图功能专为9×9网格设计，强制使用grid_size=9")
            grid_size = 9

        image_path = Path(image_path)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 读取图像
        image = imread_unicode(str(image_path))
        if image is None:
            logger.error(f"无法读取图像: {image_path}")
            return None

        logger.info(f"开始处理图像: {image_path.name}")

        # 根据需要决定是否扶正
        if auto_correct:
            logger.info("启用自动扶正模式")
            try:
                # 创建扶正器
                corrector = GridCrossCorrector()
                correction_result = corrector.process_single_image(str(image_path))

                if correction_result and correction_result.get('success'):
                    corrected_image = correction_result['corrected_image']
                    was_corrected = True
                    logger.info("图像扶正成功，开始切分扶正后的图像")
                    image_to_slice = corrected_image
                else:
                    logger.warning("图像扶正失败，直接切分原始图像")
                    was_corrected = False
                    image_to_slice = image
            except Exception as e:
                logger.warning(f"扶正过程出错: {e}，直接切分原始图像")
                was_corrected = False
                image_to_slice = image
        else:
            logger.info("跳过扶正，直接切分原图像")
            was_corrected = False
            image_to_slice = image

        # 创建切分器
        slicer = GridSlicer(padding=padding, output_format=output_format)

        # 执行切分
        slicing_result = slicer.slice_grid_image(image_to_slice)

        if not slicing_result.success:
            logger.error(f"网格切分失败: {slicing_result.error_message}")
            return None

        # 保存切片
        prefix = image_path.stem
        file_paths = slicer.save_slices(slicing_result, output_path / "slices", prefix)

        # 创建概览图
        overview_path = output_path / f"{prefix}_grid_overview.png"
        slicer.create_grid_overview(slicing_result, overview_path)

        # 准备返回结果
        result = {
            'image_name': image_path.name,
            'was_corrected': was_corrected,
            'total_cells': slicing_result.statistics['total_cells'],
            'successful_slices': slicing_result.statistics['successful_slices'],
            'failed_slices': slicing_result.statistics['failed_slices'],
            'success_rate': slicing_result.statistics['success_rate'],
            'output_dir': str(output_path),
            'slicing_result': slicing_result,
            'file_paths': file_paths,
            'overview_path': str(overview_path)
        }

        logger.info(f"图像 {image_path.name} 处理完成: {result['successful_slices']}/81 成功")
        return result

    except Exception as e:
        logger.error(f"处理图像 {image_path} 时出错: {str(e)}")
        return None


def batch_slice_grid_images(input_dir: str, output_dir: str, grid_size: int = 9,
                           output_format: str = 'png', file_pattern: str = '*.png',
                           auto_correct: bool = True) -> Optional[Dict[str, Any]]:
    """
    批量网格切分功能

    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        grid_size: 网格尺寸 (固定为9)
        output_format: 输出格式
        file_pattern: 文件匹配模式
        auto_correct: 是否自动扶正

    Returns:
        包含批量处理结果的字典，失败时返回None
    """
    try:
        from pathlib import Path
        import glob

        if grid_size != 9:
            logger.warning("批量网格切图功能专为9×9网格设计，强制使用grid_size=9")
            grid_size = 9

        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 查找匹配的文件
        search_pattern = input_path / file_pattern
        image_files = list(glob.glob(str(search_pattern)))

        if not image_files:
            logger.warning(f"在目录 {input_dir} 中未找到匹配模式 {file_pattern} 的文件")
            return {'error': f'未找到匹配文件: {file_pattern}'}

        logger.info(f"找到 {len(image_files)} 个图像文件进行处理")

        # 统计变量
        total_images = len(image_files)
        processed_images = 0
        total_cells = 0
        successful_slices = 0
        failed_slices = 0
        failed_images = []

        # 逐个处理图像
        for i, image_file in enumerate(image_files, 1):
            logger.info(f"处理图像 {i}/{total_images}: {Path(image_file).name}")

            # 为每个图像创建单独的输出子目录
            image_stem = Path(image_file).stem
            image_output_dir = output_path / image_stem

            # 处理单个图像
            result = slice_grid_image(
                image_path=image_file,
                output_dir=str(image_output_dir),
                grid_size=grid_size,
                output_format=output_format,
                auto_correct=auto_correct
            )

            if result:
                processed_images += 1
                total_cells += result['total_cells']
                successful_slices += result['successful_slices']
                failed_slices += result['failed_slices']
                logger.info(f"✓ {image_stem} 完成: {result['successful_slices']}/81 成功")
            else:
                failed_images.append(Path(image_file).name)
                logger.error(f"✗ {image_stem} 处理失败")

        # 计算总体统计
        overall_success_rate = successful_slices / total_cells if total_cells > 0 else 0.0

        # 准备批量处理结果
        batch_result = {
            'total_images': total_images,
            'processed_images': processed_images,
            'failed_images': failed_images,
            'total_cells': total_cells,
            'successful_slices': successful_slices,
            'failed_slices': failed_slices,
            'overall_success_rate': overall_success_rate,
            'output_dir': str(output_path),
            'auto_correct': auto_correct,
            'file_pattern': file_pattern
        }

        logger.info(f"批量处理完成: {processed_images}/{total_images} 图像成功处理")
        logger.info(f"总体切分统计: {successful_slices}/{total_cells} 切片成功 ({overall_success_rate:.2%})")

        if failed_images:
            logger.warning(f"处理失败的图像: {', '.join(failed_images)}")

        return batch_result

    except Exception as e:
        logger.error(f"批量处理过程中出错: {str(e)}")
        return {'error': str(e)}


if __name__ == "__main__":
    # 测试代码
    import sys
    from pathlib import Path

    # 设置日志
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "./slices"
        prefix = sys.argv[3] if len(sys.argv) > 3 else "test"

        # 读取扶正后的图像
        image = imread_unicode(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            sys.exit(1)

        # 执行切分
        result = slice_corrected_image(image, output_dir, prefix)

        if result and result.success:
            print("网格切分成功完成！")
            print(f"成功率: {result.get_success_rate():.2%}")
            print(f"统计信息: {result.statistics}")
        else:
            print("网格切分失败！")
            if result:
                print(f"错误信息: {result.error_message}")
    else:
        print("用法: python grid_slicer.py <corrected_image_path> [output_dir] [prefix]")