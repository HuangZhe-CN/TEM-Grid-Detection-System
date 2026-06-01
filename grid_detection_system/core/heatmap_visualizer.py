#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
热力图可视化模块

基于缺陷检测结果生成热力图，支持：
1. 基于缺陷分布位置、数量和面积的热力图
2. 多种热力图样式和颜色映射
3. 独立生成，不依赖原图
4. 统计信息可视化
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

from .slice_defect_detector import CombinedDetectionResult

logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimSun', 'Microsoft YaHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


@dataclass
class HeatmapConfig:
    """热力图配置"""
    # 热力图类型
    heatmap_type: str = "defect_count"  # "defect_count", "defect_area", "defect_density"

    # 颜色配置
    colormap: str = "hot"  # "hot", "cool", "viridis", "plasma", "magma"

    # 网格配置
    grid_size: int = 9
    show_grid_lines: bool = True
    show_cell_numbers: bool = True

    # 显示配置
    show_colorbar: bool = True
    show_statistics: bool = True
    dpi: int = 300

    # 数据处理
    normalize: bool = True
    smooth: bool = True
    smooth_sigma: float = 1.0


class HeatmapVisualizer:
    """热力图可视化器"""

    def __init__(self, config: Optional[HeatmapConfig] = None):
        """
        初始化热力图可视化器

        Args:
            config: 热力图配置
        """
        self.config = config or HeatmapConfig()
        logger.info("热力图可视化器初始化完成")

    def extract_defect_data(self, detection_result: CombinedDetectionResult) -> np.ndarray:
        """
        从检测结果中提取缺陷数据

        Args:
            detection_result: 缺陷检测结果

        Returns:
            9×9的缺陷数据矩阵
        """
        if not detection_result.success:
            logger.error("检测结果无效")
            return np.zeros((9, 9))

        # 初始化数据矩阵
        data_matrix = np.zeros((9, 9), dtype=float)

        # 填充数据
        for row_idx, row_results in enumerate(detection_result.slice_results):
            for col_idx, slice_result in enumerate(row_results):
                if slice_result is not None:
                    if self.config.heatmap_type == "defect_count":
                        # 缺陷数量
                        data_matrix[row_idx, col_idx] = slice_result.defect_count
                    elif self.config.heatmap_type == "defect_area":
                        # 缺陷总面积
                        total_area = 0
                        for detection in slice_result.detections:
                            x1, y1, x2, y2 = detection.bbox
                            area = (x2 - x1) * (y2 - y1)
                            total_area += area
                        data_matrix[row_idx, col_idx] = total_area
                    elif self.config.heatmap_type == "defect_density":
                        # 缺陷密度（缺陷面积/网格面积）
                        if slice_result.slice_obj.area > 0:
                            total_defect_area = 0
                            for detection in slice_result.detections:
                                x1, y1, x2, y2 = detection.bbox
                                area = (x2 - x1) * (y2 - y1)
                                total_defect_area += area
                            density = total_defect_area / slice_result.slice_obj.area
                            data_matrix[row_idx, col_idx] = density
                        else:
                            data_matrix[row_idx, col_idx] = 0

        logger.info(f"提取{self.config.heatmap_type}数据完成")
        return data_matrix

    def normalize_data(self, data: np.ndarray) -> np.ndarray:
        """
        归一化数据

        Args:
            data: 原始数据矩阵

        Returns:
            归一化后的数据矩阵
        """
        if not self.config.normalize:
            return data

        # 避免除零
        data_min = np.min(data)
        data_max = np.max(data)

        if data_max > data_min:
            normalized_data = (data - data_min) / (data_max - data_min)
        else:
            normalized_data = np.zeros_like(data)

        logger.debug(f"数据归一化: [{data_min:.3f}, {data_max:.3f}] -> [0, 1]")
        return normalized_data

    def smooth_data(self, data: np.ndarray) -> np.ndarray:
        """
        平滑数据

        Args:
            data: 原始数据矩阵

        Returns:
            平滑后的数据矩阵
        """
        if not self.config.smooth:
            return data

        # 使用高斯滤波平滑数据
        smoothed_data = cv2.GaussianBlur(
            data.astype(np.float32),
            (5, 5),
            self.config.smooth_sigma
        )

        logger.debug(f"数据平滑完成，sigma={self.config.smooth_sigma}")
        return smoothed_data

    def create_heatmap(self, data: np.ndarray, title: str = "",
                      output_path: Optional[Path] = None) -> np.ndarray:
        """
        创建热力图

        Args:
            data: 数据矩阵
            title: 图表标题
            output_path: 输出路径（可选）

        Returns:
            热力图图像数组
        """
        logger.info("开始生成热力图...")

        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 10))

        # 数据处理
        processed_data = self.normalize_data(data)
        if self.config.smooth:
            processed_data = self.smooth_data(processed_data)

        # 生成热力图
        heatmap = sns.heatmap(
            processed_data,
            annot=True,
            fmt=".3f",
            cmap=self.config.colormap,
            square=True,
            cbar=self.config.show_colorbar,
            ax=ax,
            linewidths=0.5 if self.config.show_grid_lines else 0,
            annot_kws={'size': 8, 'weight': 'bold'}
        )

        # 设置标题
        if title:
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        else:
            heatmap_type_names = {
                "defect_count": "缺陷数量分布",
                "defect_area": "缺陷面积分布",
                "defect_density": "缺陷密度分布"
            }
            type_name = heatmap_type_names.get(self.config.heatmap_type, "缺陷分布")
            ax.set_title(f"9×9网格{type_name}热力图", fontsize=16, fontweight='bold', pad=20)

        # 设置坐标轴标签
        ax.set_xlabel("列号", fontsize=12, fontweight='bold')
        ax.set_ylabel("行号", fontsize=12, fontweight='bold')

        # 设置坐标轴刻度
        ax.set_xticks(np.arange(9) + 0.5)
        ax.set_yticks(np.arange(9) + 0.5)
        ax.set_xticklabels(range(1, 10), fontsize=10)
        ax.set_yticklabels(range(1, 10), fontsize=10)

        # 添加网格编号
        if self.config.show_cell_numbers:
            for i in range(9):
                for j in range(9):
                    # 在每个单元格左上角添加网格编号
                    cell_text = f"({i+1},{j+1})"
                    ax.text(j + 0.1, i + 0.9, cell_text,
                           ha='left', va='top', fontsize=6,
                           bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

        # 添加统计信息
        if self.config.show_statistics:
            stats_text = self._generate_statistics_text(data)
            ax.text(0.02, 0.98, stats_text,
                   transform=ax.transAxes, fontsize=10,
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # 调整布局
        plt.tight_layout()

        # 保存或返回图像
        if output_path:
            plt.savefig(output_path, dpi=self.config.dpi, bbox_inches='tight')
            logger.info(f"热力图保存成功: {output_path}")

        # 转换为numpy数组
        fig.canvas.draw()

        # 使用兼容的方法获取图像数据
        try:
            # 尝试使用新的方法
            if hasattr(fig.canvas, 'buffer_rgba'):
                # 新版本的matplotlib
                buf = fig.canvas.buffer_rgba()
                image_array = np.asarray(buf)
                image_array = image_array[:, :, :3]  # 移除alpha通道
            else:
                # 旧版本的matplotlib，使用tostring_argb
                buf = fig.canvas.tostring_argb()
                image_array = np.frombuffer(buf, dtype=np.uint8)
                image_array = image_array.reshape(fig.canvas.get_width_height()[::-1] + (4,))
                image_array = image_array[:, :, 1:4]  # ARGB转RGB
        except (AttributeError, Exception):
            # 最后的备选方案
            try:
                import io
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=self.config.dpi, bbox_inches='tight')
                buf.seek(0)
                from PIL import Image
                image_array = np.array(Image.open(buf))
                if image_array.shape[2] == 4:  # 如果有alpha通道
                    image_array = image_array[:, :, :3]
            except Exception:
                # 如果所有方法都失败，返回空白图像
                image_array = np.zeros((480, 640, 3), dtype=np.uint8)

        plt.close(fig)

        return image_array

    def _generate_statistics_text(self, data: np.ndarray) -> str:
        """生成统计信息文本"""
        total_cells = 9 * 9
        non_zero_cells = np.count_nonzero(data)
        total_value = np.sum(data)
        max_value = np.max(data)
        min_value = np.min(data)
        mean_value = np.mean(data)
        std_value = np.std(data)

        heatmap_type_names = {
            "defect_count": "缺陷数",
            "defect_area": "缺陷面积",
            "defect_density": "缺陷密度"
        }
        unit = heatmap_type_names.get(self.config.heatmap_type, "数值")

        stats_text = f"""统计信息:
• 总{unit}: {total_value:.2f}
• 平均值: {mean_value:.3f}
• 最大值: {max_value:.3f}
• 最小值: {min_value:.3f}
• 标准差: {std_value:.3f}
• 有缺陷网格: {non_zero_cells}/{total_cells}"""

        return stats_text

    def create_multi_heatmap(self, detection_result: CombinedDetectionResult,
                           output_dir: Path, prefix: str = "heatmap") -> Dict[str, np.ndarray]:
        """
        创建多种类型的热力图

        Args:
            detection_result: 缺陷检测结果
            output_dir: 输出目录
            prefix: 文件名前缀

        Returns:
            各类型热力图的字典
        """
        if not detection_result.success:
            logger.error("检测结果无效，无法生成热力图")
            return {}

        output_dir.mkdir(parents=True, exist_ok=True)
        heatmaps = {}

        # 生成不同类型的热力图
        heatmap_types = ["defect_count", "defect_area", "defect_density"]
        type_names = {
            "defect_count": "缺陷数量",
            "defect_area": "缺陷面积",
            "defect_density": "缺陷密度"
        }

        for heatmap_type in heatmap_types:
            # 临时配置
            original_type = self.config.heatmap_type
            self.config.heatmap_type = heatmap_type

            try:
                # 提取数据
                data = self.extract_defect_data(detection_result)

                # 创建热力图
                title = f"9×9网格{type_names[heatmap_type]}分布热力图"
                filename = f"{prefix}_{heatmap_type}.png"
                output_path = output_dir / filename

                heatmap_img = self.create_heatmap(data, title, output_path)
                heatmaps[heatmap_type] = heatmap_img

                logger.info(f"{type_names[heatmap_type]}热力图生成完成")

            except Exception as e:
                logger.error(f"生成{type_names[heatmap_type]}热力图失败: {str(e)}")
            finally:
                # 恢复原始配置
                self.config.heatmap_type = original_type

        # 生成组合热力图
        try:
            combined_heatmap = self.create_combined_heatmap(detection_result, output_dir, prefix)
            heatmaps["combined"] = combined_heatmap
        except Exception as e:
            logger.error(f"生成组合热力图失败: {str(e)}")

        logger.info(f"所有热力图生成完成，输出目录: {output_dir}")
        return heatmaps

    def create_combined_heatmap(self, detection_result: CombinedDetectionResult,
                              output_dir: Path, prefix: str = "heatmap") -> np.ndarray:
        """
        创建组合热力图（包含多种指标）

        Args:
            detection_result: 缺陷检测结果
            output_dir: 输出目录
            prefix: 文件名前缀

        Returns:
            组合热力图图像
        """
        logger.info("生成组合热力图...")

        # 创建子图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("9×9网格缺陷综合分析热力图", fontsize=18, fontweight='bold')

        # 生成三种基础热力图
        heatmap_types = ["defect_count", "defect_area", "defect_density"]
        type_names = {
            "defect_count": "缺陷数量",
            "defect_area": "缺陷面积",
            "defect_density": "缺陷密度"
        }

        for idx, (heatmap_type, ax) in enumerate(zip(heatmap_types, axes.flat[:3])):
            # 临时配置
            original_type = self.config.heatmap_type
            self.config.heatmap_type = heatmap_type

            try:
                # 提取数据
                data = self.extract_defect_data(detection_result)
                processed_data = self.normalize_data(data)
                if self.config.smooth:
                    processed_data = self.smooth_data(processed_data)

                # 创建热力图
                sns.heatmap(
                    processed_data,
                    annot=True,
                    fmt=".2f",
                    cmap=self.config.colormap,
                    square=True,
                    cbar=True,
                    ax=ax,
                    linewidths=0.5,
                    annot_kws={'size': 8}
                )

                ax.set_title(f"{type_names[heatmap_type]}分布", fontsize=14, fontweight='bold')
                ax.set_xlabel("列号", fontsize=10)
                ax.set_ylabel("行号", fontsize=10)
                ax.set_xticklabels(range(1, 10), fontsize=8)
                ax.set_yticklabels(range(1, 10), fontsize=8)

            except Exception as e:
                logger.error(f"生成{type_names[heatmap_type]}子图失败: {str(e)}")
            finally:
                # 恢复原始配置
                self.config.heatmap_type = original_type

        # 第四个子图：统计信息
        stats_ax = axes.flat[3]
        stats_ax.axis('off')

        # 生成统计信息
        all_results = detection_result.get_all_slice_results()
        total_defects = detection_result.get_total_defects()
        defect_classes = detection_result.get_defect_statistics()

        stats_text = f"""综合统计信息

总缺陷数: {total_defects}

缺陷类别分布:
"""
        for class_name, count in defect_classes.items():
            stats_text += f"• {class_name}: {count}个\n"

        stats_text += f"""
检测成功率: {detection_result.statistics['detection_success_rate']:.2%}
平均处理时间: {detection_result.statistics['average_processing_time']:.3f}秒
模型置信度: {detection_result.statistics['model_info']['confidence']}
"""

        stats_ax.text(0.1, 0.9, stats_text,
                     transform=stats_ax.transAxes, fontsize=12,
                     verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

        stats_ax.set_title("检测统计信息", fontsize=14, fontweight='bold')

        # 调整布局
        plt.tight_layout()

        # 保存图像
        filename = f"{prefix}_combined.png"
        output_path = output_dir / filename
        plt.savefig(output_path, dpi=self.config.dpi, bbox_inches='tight')
        logger.info(f"组合热力图保存成功: {output_path}")

        # 转换为numpy数组
        fig.canvas.draw()

        # 使用兼容的方法获取图像数据
        try:
            # 尝试使用新的方法
            if hasattr(fig.canvas, 'buffer_rgba'):
                # 新版本的matplotlib
                buf = fig.canvas.buffer_rgba()
                image_array = np.asarray(buf)
                image_array = image_array[:, :, :3]  # 移除alpha通道
            else:
                # 旧版本的matplotlib，使用tostring_argb
                buf = fig.canvas.tostring_argb()
                image_array = np.frombuffer(buf, dtype=np.uint8)
                image_array = image_array.reshape(fig.canvas.get_width_height()[::-1] + (4,))
                image_array = image_array[:, :, 1:4]  # ARGB转RGB
        except (AttributeError, Exception):
            # 最后的备选方案
            try:
                import io
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=self.config.dpi, bbox_inches='tight')
                buf.seek(0)
                from PIL import Image
                image_array = np.array(Image.open(buf))
                if image_array.shape[2] == 4:  # 如果有alpha通道
                    image_array = image_array[:, :, :3]
            except Exception:
                # 如果所有方法都失败，返回空白图像
                image_array = np.zeros((480, 640, 3), dtype=np.uint8)

        plt.close(fig)

        return image_array


# 便捷函数
def generate_heatmaps_from_csv(csv_path: str, output_dir: str = "./heatmaps",
                             prefix: str = "heatmap") -> Dict[str, np.ndarray]:
    """
    从CSV文件生成热力图

    Args:
        csv_path: CSV文件路径
        output_dir: 输出目录
        prefix: 文件名前缀

    Returns:
        生成的热力图字典
    """
    try:
        import pandas as pd

        # 读取CSV文件
        df = pd.read_csv(csv_path, encoding='utf-8-sig')

        # 创建可视化器
        visualizer = HeatmapVisualizer()

        # 这里需要根据CSV格式解析数据并构建检测结果的简化版本
        # 由于CSV格式可能不同，这里提供一个基础框架
        logger.warning("从CSV生成热力图需要根据具体CSV格式实现数据解析")

        return {}

    except Exception as e:
        logger.error(f"从CSV生成热力图失败: {str(e)}")
        return {}


def generate_heatmaps(detection_result: CombinedDetectionResult,
                      output_dir: str = "./heatmaps",
                      prefix: str = "heatmap") -> Dict[str, np.ndarray]:
    """
    便捷函数：生成热力图

    Args:
        detection_result: 缺陷检测结果
        output_dir: 输出目录
        prefix: 文件名前缀

    Returns:
        生成的热力图字典
    """
    visualizer = HeatmapVisualizer()
    return visualizer.create_multi_heatmap(detection_result, Path(output_dir), prefix)


if __name__ == "__main__":
    # 测试代码
    import sys
    from pathlib import Path

    # 设置日志
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "./heatmaps"

        print("从CSV生成热力图功能需要根据具体CSV格式实现")
        print("建议使用完整的检测流程生成热力图")
    else:
        print("用法: python heatmap_visualizer.py <csv_path> [output_dir]")