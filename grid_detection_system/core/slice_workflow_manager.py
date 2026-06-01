#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
切片工作流管理器

统一管理切图-缺陷识别-拼图的完整工作流程：
1. 扶正后图像的网格切分
2. 批量缺陷检测
3. 图像拼接
4. CSV导出
5. 热力图生成
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import numpy as np

from .grid_slicer import GridSlicer, SlicingResult
from .slice_defect_detector import SliceDefectDetector, CombinedDetectionResult
from .mapping_visualizer import MappingVisualizer, MappingConfig

logger = logging.getLogger(__name__)


@dataclass
class WorkflowConfig:
    """工作流配置"""
    # 切图配置
    slicing_padding: int = 1
    slicing_output_format: str = "png"

    # 检测配置
    model_path: Optional[Path] = None
    detection_confidence: float = 0.25
    detection_iou: float = 0.45
    show_labels: bool = True

    # 映射图配置
    mapping_metric: str = "count"  # "count", "area", "density"
    mapping_threshold: float = 5.0  # 合格阈值

    # 输出配置
    output_dir: str = "./slice_workflow_output"
    prefix: str = "workflow"




@dataclass
class WorkflowResult:
    """工作流执行结果"""
    success: bool
    config: WorkflowConfig
    slicing_result: Optional[SlicingResult]
    detection_result: Optional[CombinedDetectionResult]
    mapping_results: Dict[str, bool]
    statistics: Dict[str, Any]
    total_time: float
    error_message: str = ""

    # 输出文件路径
    output_files: Dict[str, Path] = None

    def __post_init__(self):
        if self.output_files is None:
            self.output_files = {}

    def get_total_defects(self) -> int:
        """获取总缺陷数量"""
        if self.detection_result and self.detection_result.success:
            return self.detection_result.get_total_defects()
        return 0

    def get_defect_statistics(self) -> Dict[str, int]:
        """获取缺陷统计信息"""
        if self.detection_result and self.detection_result.success:
            return self.detection_result.get_defect_statistics()
        return {}


class SliceWorkflowManager:
    """切片工作流管理器"""

    def __init__(self, config: Optional[WorkflowConfig] = None):
        """
        初始化工作流管理器

        Args:
            config: 工作流配置
        """
        self.config = config or WorkflowConfig()
        self.slicer = None
        self.detector = None
        self.visualizer = None

        logger.info("切片工作流管理器初始化完成")

    def _initialize_components(self):
        """初始化各个组件"""
        # 初始化切分器
        self.slicer = GridSlicer(
            padding=self.config.slicing_padding,
            output_format=self.config.slicing_output_format
        )

        # 初始化检测器
        self.detector = SliceDefectDetector(
            model_path=self.config.model_path,
            confidence=self.config.detection_confidence,
            iou=self.config.detection_iou,
            show_labels=self.config.show_labels
        )

        # 初始化可视化器
        mapping_config = MappingConfig(
            metric=self.config.mapping_metric,
            threshold=self.config.mapping_threshold
        )
        self.visualizer = MappingVisualizer(mapping_config)

        logger.info("工作流组件初始化完成")

    def execute_complete_workflow(self, corrected_image: np.ndarray,
                                 image_name: str = "image") -> WorkflowResult:
        """
        执行完整的工作流程

        Args:
            corrected_image: 扶正后的图像数组
            image_name: 图像名称（用于文件命名）

        Returns:
            工作流执行结果
        """
        start_time = time.perf_counter()
        logger.info(f"开始执行完整工作流程: {image_name}")

        try:
            # 初始化组件
            self._initialize_components()

            # 创建输出目录
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # 1. 网格切分
            logger.info("步骤 1/5: 执行网格切分...")
            slicing_result = self.slicer.slice_grid_image(corrected_image)

            if not slicing_result.success:
                error_msg = f"网格切分失败: {slicing_result.error_message}"
                logger.error(error_msg)
                return WorkflowResult(
                    success=False,
                    config=self.config,
                    slicing_result=None,
                    detection_result=None,
                    mapping_results={},
                    statistics={"error": error_msg},
                    total_time=0.0,
                    error_message=error_msg
                )

            # 保存切分结果
            slice_files = self.slicer.save_slices(
                slicing_result,
                output_dir / "slices",
                f"{self.config.prefix}_slice"
            )
            overview_path = output_dir / f"{self.config.prefix}_grid_overview.png"
            self.slicer.create_grid_overview(slicing_result, overview_path)

            logger.info(f"网格切分完成: {slicing_result.get_success_rate():.2%}")

            # 2. 缺陷检测
            logger.info("步骤 2/5: 执行缺陷检测...")
            detection_result = self.detector.detect_all_slices(slicing_result)

            if not detection_result.success:
                error_msg = f"缺陷检测失败: {detection_result.error_message}"
                logger.error(error_msg)
                return WorkflowResult(
                    success=False,
                    config=self.config,
                    slicing_result=slicing_result,
                    detection_result=None,
                    mapping_results={},
                    statistics={"error": error_msg},
                    total_time=0.0,
                    error_message=error_msg
                )

            # 保存检测结果
            detection_dir = output_dir / "detection"
            self.detector.save_results(detection_result, detection_dir, self.config.prefix)

            logger.info(f"缺陷检测完成: 检测到 {detection_result.get_total_defects()} 个缺陷")

            # 3. 图像拼接（已在检测器中完成）
            logger.info("步骤 3/5: 图像拼接已完成")

            # 4. CSV导出（已在检测器中完成）
            logger.info("步骤 4/5: CSV导出已完成")

            # 5. 映射图生成
            logger.info("步骤 5/5: 生成映射图...")
            mapping_dir = output_dir / "mappings"
            csv_path = detection_dir / f"{self.config.prefix}_results.csv"
            mapping_results = self.visualizer.create_all_mappings(
                csv_path,
                mapping_dir,
                self.config.prefix
            )

            logger.info(f"映射图生成完成: {sum(mapping_results.values())}/{len(mapping_results)} 个成功")

            # 计算总执行时间
            total_time = time.perf_counter() - start_time

            # 生成综合统计信息
            statistics = self._generate_comprehensive_statistics(
                slicing_result, detection_result, total_time
            )

            # 收集输出文件路径
            output_files = {
                "slices_dir": output_dir / "slices",
                "grid_overview": overview_path,
                "detection_dir": detection_dir,
                "combined_original": detection_dir / f"{self.config.prefix}_combined_original.png",
                "combined_overlay": detection_dir / f"{self.config.prefix}_combined_overlay.png",
                "csv_results": detection_dir / f"{self.config.prefix}_results.csv",
                "statistics": detection_dir / f"{self.config.prefix}_statistics.json",
                "mappings_dir": mapping_dir,
                "defect_scatter": mapping_dir / f"{self.config.prefix}_defect_scatter.png",
                "passfail_grid": mapping_dir / f"{self.config.prefix}_passfail_grid.png"
            }

            result = WorkflowResult(
                success=True,
                config=self.config,
                slicing_result=slicing_result,
                detection_result=detection_result,
                mapping_results=mapping_results,
                statistics=statistics,
                total_time=total_time,
                output_files=output_files
            )

            logger.info(f"完整工作流程执行成功，总耗时: {total_time:.2f}秒")
            return result

        except Exception as e:
            error_msg = f"工作流程执行失败: {str(e)}"
            logger.error(error_msg)
            total_time = time.perf_counter() - start_time

            return WorkflowResult(
                success=False,
                config=self.config,
                slicing_result=None,
                detection_result=None,
                mapping_results={},
                statistics={"error": error_msg},
                total_time=total_time,
                error_message=error_msg
            )

    def _generate_comprehensive_statistics(self, slicing_result: SlicingResult,
                                         detection_result: CombinedDetectionResult,
                                         total_time: float) -> Dict[str, Any]:
        """生成综合统计信息"""
        statistics = {
            "workflow_info": {
                "total_time": total_time,
                "image_name": self.config.prefix,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "slicing_statistics": slicing_result.statistics if slicing_result else {},
            "detection_statistics": detection_result.statistics if detection_result else {},
            "performance_metrics": {
                "slicing_success_rate": slicing_result.get_success_rate() if slicing_result else 0.0,
                "detection_success_rate": detection_result.statistics.get("detection_success_rate", 0.0) if detection_result else 0.0,
                "total_defects": detection_result.get_total_defects() if detection_result else 0,
                "defect_classes": detection_result.get_defect_statistics() if detection_result else {}
            },
            "configuration": {
                "slicing_padding": self.config.slicing_padding,
                "detection_confidence": self.config.detection_confidence,
                "detection_iou": self.config.detection_iou,
                "model_path": str(self.config.model_path) if self.config.model_path else "default",
                "mapping_metric": self.config.mapping_metric,
                "mapping_threshold": self.config.mapping_threshold
            }
        }

        return statistics

    def save_workflow_report(self, result: WorkflowResult) -> Optional[Path]:
        """
        保存工作流报告

        Args:
            result: 工作流结果

        Returns:
            报告文件路径，失败时返回None
        """
        if not result.success:
            logger.error("工作流结果无效，无法保存报告")
            return None

        try:
            import json

            output_dir = Path(self.config.output_dir)
            report_path = output_dir / f"{self.config.prefix}_workflow_report.json"

            # 准备报告数据 - 处理 JSON 序列化问题
            def convert_numpy_types(obj):
                """递归转换 numpy 类型为 Python 原生类型"""
                if isinstance(obj, dict):
                    return {key: convert_numpy_types(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy_types(item) for item in obj]
                elif isinstance(obj, tuple):
                    return tuple(convert_numpy_types(item) for item in obj)
                elif hasattr(obj, 'dtype'):  # numpy 类型
                    if obj.dtype.kind in ('i', 'u'):  # 整数类型
                        return int(obj)
                    elif obj.dtype.kind == 'f':  # 浮点类型
                        return float(obj)
                    elif obj.dtype.kind == 'b':  # 布尔类型
                        return bool(obj)
                    else:
                        return str(obj)
                elif isinstance(obj, (int, float, str, bool, type(None))):
                    return obj
                else:
                    return str(obj)

            report_data = {
                "success": result.success,
                "configuration": convert_numpy_types(result.config.__dict__),
                "statistics": convert_numpy_types(result.statistics),
                "total_time": float(result.total_time),
                "output_files": {key: str(path) for key, path in result.output_files.items()},
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")
            }

            # 保存报告
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, ensure_ascii=False, indent=2)

            logger.info(f"工作流报告保存成功: {report_path}")
            return report_path

        except Exception as e:
            logger.error(f"保存工作流报告失败: {str(e)}")
            return None


# 便捷函数
def execute_slice_workflow(corrected_image: np.ndarray,
                          output_dir: str = "./slice_workflow_output",
                          model_path: Optional[str] = None,
                          confidence: float = 0.25,
                          iou: float = 0.45,
                          show_labels: bool = True,
                          mapping_metric: str = "count",
                          mapping_threshold: float = 5.0,
                          prefix: str = "workflow") -> Optional[WorkflowResult]:
    """
    便捷函数：执行完整的切片工作流

    Args:
        corrected_image: 扶正后的图像数组
        output_dir: 输出目录
        model_path: YOLO模型路径
        confidence: 置信度阈值
        iou: IoU阈值
        show_labels: 是否显示标签文字
        mapping_metric: 映射图判定指标 ("count", "area", "density")
        mapping_threshold: 合格阈值
        prefix: 文件名前缀

    Returns:
        工作流结果，失败时返回None
    """
    try:
        # 创建配置
        config = WorkflowConfig(
            model_path=Path(model_path) if model_path else None,
            detection_confidence=confidence,
            detection_iou=iou,
            show_labels=show_labels,
            mapping_metric=mapping_metric,
            mapping_threshold=mapping_threshold,
            output_dir=output_dir,
            prefix=prefix
        )

        # 执行工作流
        manager = SliceWorkflowManager(config)
        result = manager.execute_complete_workflow(corrected_image, prefix)

        if result.success:
            # 保存报告
            manager.save_workflow_report(result)

        return result

    except Exception as e:
        logger.error(f"执行切片工作流失败: {str(e)}")
        return None


if __name__ == "__main__":
    # 测试代码
    import sys
    from pathlib import Path
    from grid_detection_system.utils.cv_unicode_io import imread_unicode

    # 设置日志
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "./slice_workflow_output"
        prefix = sys.argv[3] if len(sys.argv) > 3 else "test"

        # 读取扶正后的图像
        image = imread_unicode(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            sys.exit(1)

        # 执行工作流
        result = execute_slice_workflow(image, output_dir, prefix=prefix)

        if result and result.success:
            print("切片工作流执行成功！")
            print(f"总耗时: {result.total_time:.2f}秒")
            print(f"检测结果: {result.statistics.get('performance_metrics', {}).get('total_defects', 0)}个缺陷")
            print(f"输出目录: {output_dir}")
        else:
            print("切片工作流执行失败！")
            if result:
                print(f"错误信息: {result.error_message}")
    else:
        print("用法: python slice_workflow_manager.py <corrected_image_path> [output_dir] [prefix]")