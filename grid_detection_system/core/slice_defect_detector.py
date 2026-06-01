#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
切片缺陷检测与图像拼接模块

对9×9网格切片进行缺陷识别，并拼接成完整的缺陷检测结果图像
支持：
1. 批量处理切片图像的缺陷检测
2. 智能图像拼接，保留检测框和标注
3. 详细的缺陷统计和CSV导出
4. 热力图生成
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np

from .defect_detector import GridDefectDetector, DetectionItem, DetectionReport
from .grid_slicer import SlicingResult, GridSlice

logger = logging.getLogger(__name__)


@dataclass
class SliceDetectionResult:
    """单个切片的检测结果"""
    slice_obj: GridSlice
    detections: List[DetectionItem]
    overlay_image: np.ndarray
    processing_time: float
    defect_count: int
    defect_classes: Dict[str, int]


@dataclass
class CombinedDetectionResult:
    """拼接后的完整检测结果"""
    success: bool
    original_slices: SlicingResult
    slice_results: List[List[Optional[SliceDetectionResult]]]  # 9×9的检测结果数组
    combined_image: np.ndarray  # 拼接后的完整图像
    combined_overlay: np.ndarray  # 带检测框的完整图像
    statistics: Dict[str, Any]  # 统计信息
    processing_time: float
    error_message: str = ""

    def get_all_slice_results(self) -> List[SliceDetectionResult]:
        """获取所有有效的切片结果"""
        all_results = []
        for row in self.slice_results:
            for result in row:
                if result is not None:
                    all_results.append(result)
        return all_results

    def get_total_defects(self) -> int:
        """获取总缺陷数量"""
        return sum(result.defect_count for result in self.get_all_slice_results())

    def get_defect_statistics(self) -> Dict[str, int]:
        """获取按类别统计的缺陷数量"""
        class_counts = {}
        for result in self.get_all_slice_results():
            for class_name, count in result.defect_classes.items():
                class_counts[class_name] = class_counts.get(class_name, 0) + count
        return class_counts


class SliceDefectDetector:
    """切片缺陷检测器"""

    def __init__(self, model_path: Optional[Path] = None, confidence: float = 0.25,
                 iou: float = 0.45, show_labels: bool = True):
        """
        初始化切片缺陷检测器

        Args:
            model_path: YOLO模型路径
            confidence: 置信度阈值
            iou: IoU阈值
            show_labels: 是否显示标签
        """
        self.detector = GridDefectDetector(
            model_path=model_path,
            confidence=confidence,
            iou=iou,
            show_labels=show_labels
        )
        logger.info(f"切片缺陷检测器初始化完成，模型: {self.detector.model_path}")

    def detect_single_slice(self, slice_obj: GridSlice) -> Optional[SliceDetectionResult]:
        """
        检测单个切片的缺陷

        Args:
            slice_obj: 网格切片对象

        Returns:
            切片检测结果，失败时返回None
        """
        if not slice_obj.is_valid or slice_obj.cell_image.size == 0:
            logger.warning(f"跳过无效切片: ({slice_obj.row},{slice_obj.col})")
            return None

        try:
            logger.debug(f"检测切片 ({slice_obj.row},{slice_obj.col})")

            start_time = time.perf_counter()

            # 使用专门的切片检测方法，避免不必要的网格线检测
            detection_report = self._detect_slice_without_grid_lines(slice_obj.cell_image, slice_obj.row, slice_obj.col)

            elapsed_time = time.perf_counter() - start_time

            # 统计缺陷信息
            defect_count = len(detection_report.detections)
            defect_classes = {}
            for detection in detection_report.detections:
                class_name = detection.class_name
                defect_classes[class_name] = defect_classes.get(class_name, 0) + 1

            # 创建切片检测结果
            slice_result = SliceDetectionResult(
                slice_obj=slice_obj,
                detections=detection_report.detections,
                overlay_image=detection_report.overlay_image,
                processing_time=elapsed_time,
                defect_count=defect_count,
                defect_classes=defect_classes
            )

            logger.debug(f"切片 ({slice_obj.row},{slice_obj.col}) 检测完成: {defect_count}个缺陷")
            return slice_result

        except Exception as e:
            logger.error(f"检测切片 ({slice_obj.row},{slice_obj.col}) 时出错: {str(e)}")
            return None

    def _detect_slice_without_grid_lines(self, slice_image: np.ndarray, row: int, col: int) -> DetectionReport:
        """
        对切片图像进行缺陷检测，跳过网格线检测步骤

        Args:
            slice_image: 切片图像
            row: 网格行号
            col: 网格列号

        Returns:
            检测报告
        """
        if slice_image is None or slice_image.size == 0:
            raise ValueError("切片图像为空，无法执行缺陷检测。")

        # 直接使用缺陷检测器的基础检测功能，但跳过网格线检测
        from .defect_detector import _load_model
        model = _load_model(self.detector.model_path)

        h, w = slice_image.shape[:2]

        # 计算合适的检测分辨率
        max_dim = max(h, w)
        imgsz = max(640, int(np.ceil(max_dim / 32) * 32))
        imgsz = min(imgsz, 1600)

        start = time.perf_counter()
        results = model.predict(
            slice_image,
            imgsz=imgsz,
            conf=self.detector.confidence,
            iou=self.detector.iou,
            verbose=False,
        )
        elapsed = time.perf_counter() - start

        if not results:
            raise RuntimeError("模型推理未返回结果。")

        result = results[0]
        class_names = result.names if hasattr(result, "names") else model.names
        if isinstance(class_names, dict):
            class_names = {int(k): v for k, v in class_names.items()}
        elif isinstance(class_names, list):
            class_names = {idx: name for idx, name in enumerate(class_names)}
        else:
            class_names = {}

        overlay = slice_image.copy()
        detections: List[DetectionItem] = []
        per_class: Dict[str, int] = {}

        if result.boxes is None or result.boxes.xyxy is None:
            return DetectionReport(
                overlay_image=overlay,
                detections=detections,
                per_class_counts={},
                per_cell_counts={},
                grid_boundaries={"horizontal": [0, h], "vertical": [0, w]},  # 简单边界
                inference_time=elapsed,
                model_path=self.detector.model_path,
            )

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        # 对于切片，所有缺陷都属于当前网格单元
        per_cell = {(row, col): {}}
        thickness = max(2, int(round(max(h, w) / 200)))  # 适配切片尺寸的线条粗细

        for bbox_array, conf, class_id in zip(boxes_xyxy, confidences, class_ids):
            x1, y1, x2, y2 = bbox_array.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            class_name = class_names.get(class_id, f"cls_{class_id}")
            per_class[class_name] = per_class.get(class_name, 0) + 1

            # 所有缺陷都属于当前网格单元
            cell_counts = per_cell[(row, col)]
            cell_counts[class_name] = cell_counts.get(class_name, 0) + 1

            color = self.detector._get_color(class_id)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)

            if self.detector.show_labels:
                label = f"{class_name} {conf:.2f}"
                self.detector._draw_label(overlay, label, (x1, y1 - 12), color, thickness)

            detections.append(
                DetectionItem(
                    bbox=(x1, y1, x2, y2),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(conf),
                    cell=(row, col),
                )
            )

        return DetectionReport(
            overlay_image=overlay,
            detections=detections,
            per_class_counts=per_class,
            per_cell_counts=per_cell,
            grid_boundaries={"horizontal": [0, h], "vertical": [0, w]},
            inference_time=elapsed,
            model_path=self.detector.model_path,
        )

    def detect_all_slices(self, slicing_result: SlicingResult) -> CombinedDetectionResult:
        """
        检测所有切片的缺陷

        Args:
            slicing_result: 网格切分结果

        Returns:
            完整的检测结果
        """
        if not slicing_result.success:
            return CombinedDetectionResult(
                success=False,
                original_slices=slicing_result,
                slice_results=[],
                combined_image=np.array([]),
                combined_overlay=np.array([]),
                statistics={"error": "切分结果无效"},
                processing_time=0.0,
                error_message="切分结果无效"
            )

        logger.info("开始批量检测所有切片...")

        start_time = time.perf_counter()

        # 存储检测结果
        slice_results = []
        successful_detections = 0
        failed_detections = 0
        total_defects = 0
        processing_times = []

        # 逐个检测切片
        for row_idx, row_slices in enumerate(slicing_result.grid_slices):
            row_results = []
            for col_idx, slice_obj in enumerate(row_slices):
                if slice_obj and slice_obj.is_valid:
                    result = self.detect_single_slice(slice_obj)
                    if result is not None:
                        row_results.append(result)
                        successful_detections += 1
                        total_defects += result.defect_count
                        processing_times.append(result.processing_time)
                    else:
                        row_results.append(None)
                        failed_detections += 1
                else:
                    row_results.append(None)
                    failed_detections += 1

            slice_results.append(row_results)

        processing_time = time.perf_counter() - start_time

        # 拼接图像
        combined_image, combined_overlay = self._combine_slice_images(slice_results, slicing_result)

        # 计算统计信息
        all_results = self._get_valid_results(slice_results)
        defect_classes = {}
        for result in all_results:
            for class_name, count in result.defect_classes.items():
                defect_classes[class_name] = defect_classes.get(class_name, 0) + count

        statistics = {
            "total_slices": 81,
            "successful_detections": successful_detections,
            "failed_detections": failed_detections,
            "detection_success_rate": successful_detections / 81,
            "total_defects": total_defects,
            "defect_classes": defect_classes,
            "average_processing_time": np.mean(processing_times) if processing_times else 0.0,
            "total_processing_time": processing_time,
            "model_info": {
                "model_path": str(self.detector.model_path),
                "confidence": self.detector.confidence,
                "iou": self.detector.iou
            }
        }

        result = CombinedDetectionResult(
            success=True,
            original_slices=slicing_result,
            slice_results=slice_results,
            combined_image=combined_image,
            combined_overlay=combined_overlay,
            statistics=statistics,
            processing_time=processing_time
        )

        logger.info(f"切片检测完成: {successful_detections}/81 成功, 总缺陷数: {total_defects}")
        return result

    def _get_valid_results(self, slice_results: List[List[Optional[SliceDetectionResult]]]) -> List[SliceDetectionResult]:
        """获取有效的检测结果"""
        valid_results = []
        for row in slice_results:
            for result in row:
                if result is not None:
                    valid_results.append(result)
        return valid_results

    def _combine_slice_images(self, slice_results: List[List[Optional[SliceDetectionResult]]],
                             slicing_result: SlicingResult) -> Tuple[np.ndarray, np.ndarray]:
        """
        拼接切片图像

        Args:
            slice_results: 切片检测结果
            slicing_result: 原始切分结果

        Returns:
            (拼接的原图, 拼接的检测结果图)
        """
        logger.info("开始拼接图像...")

        # 获取图像尺寸信息
        if not slicing_result.success:
            return np.array([]), np.array([])

        original_image = slicing_result.original_image
        h, w = original_image.shape[:2]

        # 创建空白画布
        combined_original = np.zeros_like(original_image)
        combined_overlay = np.zeros_like(original_image)

        # 拼接每个切片
        for row_idx, row_results in enumerate(slice_results):
            for col_idx, result in enumerate(row_results):
                if result is not None:
                    slice_obj = result.slice_obj
                    x1, y1, x2, y2 = slice_obj.bbox

                    # 确保边界在图像范围内
                    y1 = max(0, min(y1, h))
                    y2 = max(0, min(y2, h))
                    x1 = max(0, min(x1, w))
                    x2 = max(0, min(x2, w))

                    if y2 > y1 and x2 > x1:
                        # 计算目标区域尺寸
                        target_h = y2 - y1
                        target_w = x2 - x1

                        # 调整切片图像尺寸以匹配目标区域
                        slice_image = result.slice_obj.cell_image
                        overlay_image = result.overlay_image

                        if slice_image.size > 0:
                            # 调整原图切片
                            resized_slice = cv2.resize(slice_image, (target_w, target_h))
                            combined_original[y1:y2, x1:x2] = resized_slice

                        if overlay_image.size > 0:
                            # 调整检测结果图
                            resized_overlay = cv2.resize(overlay_image, (target_w, target_h))
                            combined_overlay[y1:y2, x1:x2] = resized_overlay

        logger.info("图像拼接完成")
        return combined_original, combined_overlay

    def export_detection_results_to_csv(self, result: CombinedDetectionResult,
                                       output_path: Path) -> bool:
        """
        导出检测结果到CSV

        Args:
            result: 完整检测结果
            output_path: 输出CSV路径

        Returns:
            是否导出成功
        """
        if not result.success:
            logger.error("检测结果无效，无法导出CSV")
            return False

        try:
            import csv

            output_path.parent.mkdir(parents=True, exist_ok=True)

            # 准备CSV数据
            csv_rows = []
            all_results = self._get_valid_results(result.slice_results)

            # 表头
            headers = [
                "网格名", "行号", "列号", "缺陷数量", "处理时间(秒)",
                "缺陷类别", "缺陷位置X1", "缺陷位置Y1", "缺陷位置X2", "缺陷位置Y2",
                "置信度", "缺陷面积", "网格面积", "缺陷密度"
            ]

            # 数据行
            for slice_result in all_results:
                slice_obj = slice_result.slice_obj

                if slice_result.detections:
                    # 有缺陷的情况 - 每个缺陷一行
                    for detection in slice_result.detections:
                        # 计算缺陷面积
                        x1, y1, x2, y2 = detection.bbox
                        defect_area = (x2 - x1) * (y2 - y1)

                        # 计算缺陷密度（缺陷面积/网格面积）
                        defect_density = defect_area / slice_obj.area if slice_obj.area > 0 else 0

                        # 调整缺陷坐标到原图坐标系
                        orig_x1 = x1 + slice_obj.bbox[0]
                        orig_y1 = y1 + slice_obj.bbox[1]
                        orig_x2 = x2 + slice_obj.bbox[0]
                        orig_y2 = y2 + slice_obj.bbox[1]

                        row_data = [
                            f"({slice_obj.row},{slice_obj.col})",
                            slice_obj.row,
                            slice_obj.col,
                            slice_result.defect_count,
                            f"{slice_result.processing_time:.3f}",
                            detection.class_name,
                            orig_x1, orig_y1, orig_x2, orig_y2,
                            f"{detection.confidence:.3f}",
                            defect_area,
                            slice_obj.area,
                            f"{defect_density:.6f}"
                        ]
                        csv_rows.append(row_data)
                else:
                    # 无缺陷的情况 - 一行汇总
                    row_data = [
                        f"({slice_obj.row},{slice_obj.col})",
                        slice_obj.row,
                        slice_obj.col,
                        0,
                        f"{slice_result.processing_time:.3f}",
                        "无缺陷",
                        "", "", "", "",
                        "",
                        0,
                        slice_obj.area,
                        0
                    ]
                    csv_rows.append(row_data)

            # 写入CSV
            with open(output_path, 'w', newline='', encoding='utf-8-sig') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(headers)
                writer.writerows(csv_rows)

            logger.info(f"检测结果CSV导出成功: {output_path}")
            return True

        except Exception as e:
            logger.error(f"CSV导出失败: {str(e)}")
            return False

    def save_results(self, result: CombinedDetectionResult, output_dir: Path,
                    prefix: str = "detection") -> bool:
        """
        保存所有结果

        Args:
            result: 完整检测结果
            output_dir: 输出目录
            prefix: 文件名前缀

        Returns:
            是否保存成功
        """
        if not result.success:
            logger.error("检测结果无效，无法保存")
            return False

        try:
            output_dir.mkdir(parents=True, exist_ok=True)

            # 保存拼接图像
            from grid_detection_system.utils.cv_unicode_io import imwrite_unicode

            # 保存原图拼接
            original_path = output_dir / f"{prefix}_combined_original.png"
            imwrite_unicode(original_path, result.combined_image)

            # 保存检测结果拼接
            overlay_path = output_dir / f"{prefix}_combined_overlay.png"
            imwrite_unicode(overlay_path, result.combined_overlay)

            # 导出CSV
            csv_path = output_dir / f"{prefix}_results.csv"
            self.export_detection_results_to_csv(result, csv_path)

            # 保存统计信息
            import json
            stats_path = output_dir / f"{prefix}_statistics.json"
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(result.statistics, f, ensure_ascii=False, indent=2)

            logger.info(f"所有结果保存完成，输出目录: {output_dir}")
            return True

        except Exception as e:
            logger.error(f"保存结果时出错: {str(e)}")
            return False


# 便捷函数
def detect_grid_slices(slicing_result: SlicingResult, model_path: Optional[Path] = None,
                      confidence: float = 0.25, iou: float = 0.45,
                      output_dir: str = "./detection_results",
                      prefix: str = "detection") -> Optional[CombinedDetectionResult]:
    """
    便捷函数：检测网格切片缺陷

    Args:
        slicing_result: 网格切分结果
        model_path: YOLO模型路径
        confidence: 置信度阈值
        iou: IoU阈值
        output_dir: 输出目录
        prefix: 文件名前缀

    Returns:
        完整检测结果，失败时返回None
    """
    try:
        # 创建检测器
        detector = SliceDefectDetector(
            model_path=model_path,
            confidence=confidence,
            iou=iou
        )

        # 执行检测
        result = detector.detect_all_slices(slicing_result)

        if result.success:
            # 保存结果
            detector.save_results(result, Path(output_dir), prefix)

        return result

    except Exception as e:
        logger.error(f"检测网格切片失败: {str(e)}")
        return None


if __name__ == "__main__":
    # 测试代码
    import sys
    from pathlib import Path

    # 设置日志
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        # 这里需要先进行网格切分，然后进行缺陷检测
        print("请先运行grid_slicer.py进行网格切分")
        print("用法示例:")
        print("1. python grid_slicer.py corrected_image.png slices_output")
        print("2. python slice_defect_detector.py slices_output")
    else:
        print("用法: python slice_defect_detector.py <slices_output_dir>")