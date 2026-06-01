#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""缺陷检测模块

基于 ultralytics YOLO 的缺陷检测组件，复用 MOS2 v2.0 的架构思想，
提供模型加载、推理、结果汇总与报表生成等功能。
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import colorsys
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

try:
    from .grid_filter import detect_grid_lines
    from .model_manager import model_manager
except ImportError:  # pragma: no cover - fallback for direct script execution
    package_root = Path(__file__).resolve().parent.parent
    project_root = package_root.parent
    for path in (package_root, project_root):
        str_path = str(path)
        if str_path not in sys.path:
            sys.path.append(str_path)
    from grid_detection_system.core.grid_filter import detect_grid_lines
    from grid_detection_system.core.model_manager import model_manager

BBox = Tuple[int, int, int, int]
CellIndex = Tuple[int, int]

# 预定义的缺陷类型 - 确保CSV导出的一致性
# 索引0为background，1-9为实际缺陷类型（对应模型输出0-8）
PREDEFINED_DEFECT_TYPES = [
    "background", "裂纹", "褶皱", "折叠", "颗粒污染", "有机残留",
    "多层区域", "枝晶", "基底", "空洞"
]


@dataclass
class DetectionItem:
    """单个缺陷检测结果"""

    bbox: BBox
    class_id: int
    class_name: str
    confidence: float
    cell: Optional[CellIndex] = None


@dataclass
class DetectionReport:
    """缺陷检测结果汇总"""

    overlay_image: np.ndarray
    detections: List[DetectionItem]
    per_class_counts: Dict[str, int]
    per_cell_counts: Dict[CellIndex, Dict[str, int]]
    grid_boundaries: Dict[str, List[int]]
    inference_time: float
    model_path: Path
    # 添加扶正前的坐标信息
    original_grid_boundaries: Optional[Dict[str, List[int]]] = None
    rotation_matrix: Optional[List[List[float]]] = None  # 旋转矩阵

    def iter_cell_rows(self) -> Iterable[Tuple[int, int, Dict[str, int]]]:
        for (row, col), counts in sorted(self.per_cell_counts.items()):
            yield row, col, counts

    def get_grid_center_position(self, row: int, col: int) -> Tuple[int, int]:
        """获取指定网格的中心位置坐标（扶正后）

        Args:
            row: 网格行号 (1-9)
            col: 网格列号 (1-9)

        Returns:
            (center_x, center_y): 网格中心坐标
        """
        h_boundaries = self.grid_boundaries.get("horizontal", [])
        v_boundaries = self.grid_boundaries.get("vertical", [])

        if len(h_boundaries) < row + 1 or len(v_boundaries) < col + 1:
            return (0, 0)

        # 计算网格边界
        y1 = h_boundaries[row - 1] if row > 0 else 0
        y2 = h_boundaries[row] if row < len(h_boundaries) else h_boundaries[-1]
        x1 = v_boundaries[col - 1] if col > 0 else 0
        x2 = v_boundaries[col] if col < len(v_boundaries) else v_boundaries[-1]

        # 计算中心点
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        return (center_x, center_y)

    def get_original_grid_center_position(self, row: int, col: int) -> Tuple[int, int]:
        """获取指定网格在扶正前的中心位置坐标

        Args:
            row: 网格行号 (1-9)
            col: 网格列号 (1-9)

        Returns:
            (center_x, center_y): 扶正前网格中心坐标
        """
        if self.original_grid_boundaries is None:
            return (0, 0)

        h_boundaries = self.original_grid_boundaries.get("horizontal", [])
        v_boundaries = self.original_grid_boundaries.get("vertical", [])

        if len(h_boundaries) < row + 1 or len(v_boundaries) < col + 1:
            return (0, 0)

        # 计算网格边界 - 使用正确的索引
        y1 = h_boundaries[row - 1] if row > 1 else 0
        y2 = h_boundaries[row] if row <= len(h_boundaries) - 1 else h_boundaries[-1]
        x1 = v_boundaries[col - 1] if col > 1 else 0
        x2 = v_boundaries[col] if col <= len(v_boundaries) - 1 else v_boundaries[-1]

        # 计算中心点
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        return (center_x, center_y)

    def get_corrected_grid_center_position(self, row: int, col: int) -> Tuple[int, int]:
        """获取指定网格扶正后的中心位置坐标（直接使用扶正后的网格边界计算）

        Args:
            row: 网格行号 (1-9)
            col: 网格列号 (1-9)

        Returns:
            (center_x, center_y): 扶正后网格中心坐标
        """
        # 直接使用扶正后的网格边界计算，避免旋转变换的累积误差
        return self.get_grid_center_position(row, col)

    def get_complete_grid_statistics(self) -> Dict[CellIndex, Dict[str, int]]:
        """获取完整的9x9网格缺陷统计，包含缺陷为零的网格
        
        Returns:
            完整的网格统计字典，缺陷为零的网格也会包含在内
        """
        complete_stats = {}
        
        # 收集所有出现过的缺陷类型
        detected_defect_types = set()
        for counts in self.per_cell_counts.values():
            detected_defect_types.update(counts.keys())
        
        # 合并预定义类型和检测到的类型，确保覆盖所有可能的缺陷
        all_defect_types = set(PREDEFINED_DEFECT_TYPES)
        all_defect_types.update(detected_defect_types)
        
        # 为9x9的每个网格创建统计
        for row in range(1, 10):
            for col in range(1, 10):
                cell_index = (row, col)
                if cell_index in self.per_cell_counts:
                    # 有检测到缺陷的网格
                    complete_stats[cell_index] = self.per_cell_counts[cell_index].copy()
                else:
                    # 没有检测到缺陷的网格，初始化为空字典
                    complete_stats[cell_index] = {}
                
                # 确保所有缺陷类型都有记录，未检测到的设为0
                for defect_type in all_defect_types:
                    if defect_type not in complete_stats[cell_index]:
                        complete_stats[cell_index][defect_type] = 0
        
        return complete_stats

    def generate_grid_defect_log(self) -> str:
        """生成按网格输出的缺陷统计日志
        
        Returns:
            格式化的日志字符串
        """
        log_lines = []
        log_lines.append("=" * 60)
        log_lines.append("9×9网格缺陷统计详情")
        log_lines.append("=" * 60)
        
        complete_stats = self.get_complete_grid_statistics()
        
        for row in range(1, 10):
            for col in range(1, 10):
                cell_index = (row, col)
                counts = complete_stats.get(cell_index, {})
                
                if not counts:
                    # 如果没有任何缺陷类型记录，显示缺陷为零
                    log_lines.append(f"({row},{col}) 缺陷为零")
                else:
                    # 计算总缺陷数
                    total_defects = sum(counts.values())
                    
                    if total_defects == 0:
                        log_lines.append(f"({row},{col}) 缺陷为零")
                    else:
                        # 构建缺陷描述
                        defect_parts = []
                        for defect_type, count in sorted(counts.items()):
                            if count > 0:
                                defect_parts.append(f"{defect_type}{count}")
                        
                        if defect_parts:
                            defect_desc = " ".join(defect_parts)
                            log_lines.append(f"({row},{col}) {defect_desc}")
                        else:
                            log_lines.append(f"({row},{col}) 缺陷为零")
        
        log_lines.append("=" * 60)
        return "\n".join(log_lines)

    def to_csv_rows(self) -> List[Dict[str, str]]:
        """转换为CSV行数据，包含网格名、扶正前后中心位置和各缺陷类型统计"""
        rows: List[Dict[str, str]] = []
        complete_stats = self.get_complete_grid_statistics()

        # 使用预定义的缺陷类型顺序，确保CSV列的一致性
        # 同时包含任何额外检测到的缺陷类型
        detected_defect_types = set()
        for counts in complete_stats.values():
            detected_defect_types.update(counts.keys())

        # 确保预定义类型在前，其他类型在后
        all_defect_types = PREDEFINED_DEFECT_TYPES.copy()
        for defect_type in sorted(detected_defect_types):
            if defect_type not in all_defect_types:
                all_defect_types.append(defect_type)

        for row in range(1, 10):
            for col in range(1, 10):
                cell_index = (row, col)
                counts = complete_stats.get(cell_index, {})
                original_center_x, original_center_y = self.get_original_grid_center_position(row, col)
                corrected_center_x, corrected_center_y = self.get_corrected_grid_center_position(row, col)

                # 基础信息
                csv_row = {
                    "网格名": f"({row},{col})",
                    "扶正前中心X坐标": str(original_center_x),
                    "扶正前中心Y坐标": str(original_center_y),
                    "扶正后中心X坐标": str(corrected_center_x),
                    "扶正后中心Y坐标": str(corrected_center_y),
                }

                # 添加各缺陷类型统计，按预定义顺序
                for defect_type in all_defect_types:
                    count = counts.get(defect_type, 0)
                    csv_row[defect_type] = str(count)

                rows.append(csv_row)

        return rows

    def export_to_csv(self, output_path: Path) -> bool:
        """导出网格缺陷统计到CSV文件，支持备用位置

        Args:
            output_path: 输出CSV文件路径

        Returns:
            是否导出成功
        """
        # 定义备用导出位置列表
        fallback_paths = [
            output_path,  # 原始路径
            Path.cwd() / output_path.name,  # 当前工作目录
            Path(__file__).parent.parent.parent / "exports" / output_path.name,  # 项目根目录的exports文件夹
            Path.home() / "Documents" / output_path.name,  # 用户文档文件夹
            Path(tempfile.gettempdir()) / output_path.name,  # 临时目录
        ]

        for attempt, path in enumerate(fallback_paths):
            try:
                # 确保父目录存在
                path.parent.mkdir(parents=True, exist_ok=True)

                csv_rows = self.to_csv_rows()
                if not csv_rows:
                    print("CSV数据为空，无法导出")
                    return False

                # 获取表头
                fieldnames = list(csv_rows[0].keys())

                # 尝试写入文件
                with open(path, 'w', newline='', encoding='utf-8-sig') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(csv_rows)

                # 如果使用了备用位置，提示用户
                if attempt > 0:
                    print(f"已成功导出到备用位置: {path}")
                else:
                    print(f"CSV导出成功: {path}")

                return True

            except PermissionError as e:
                if attempt < len(fallback_paths) - 1:
                    print(f"权限错误，尝试下一个位置: {path}")
                    continue
                else:
                    print(f"所有导出位置都无权限访问: {e}")
                    return False
            except Exception as e:
                if attempt < len(fallback_paths) - 1:
                    print(f"导出失败，尝试下一个位置: {path} - {e}")
                    continue
                else:
                    print(f"CSV导出失败: {e}")
                    return False

        return False

    def build_text_report(self) -> str:
        lines = ["缺陷检测结果汇总", "=" * 32]
        lines.append(f"模型: {self.model_path.name}")
        lines.append(f"推理耗时: {self.inference_time:.2f}s")
        lines.append("")

        if not self.detections:
            lines.append("未检测到缺陷。")
            return "\n".join(lines)

        lines.append("按类别统计:")
        for defect_name, count in sorted(
            self.per_class_counts.items(), key=lambda item: item[0]
        ):
            lines.append(f"  - {defect_name}: {count} 个")

        lines.append("")
        lines.append("按网格单元统计 (行, 列):")
        for row, col, counts in self.iter_cell_rows():
            count_parts = ", ".join(
                f"{name}×{count}" for name, count in sorted(counts.items())
            )
            lines.append(f"  - ({row}, {col}): {count_parts}")

        lines.append("")
        lines.append("检测详情 (x1, y1, x2, y2, 类别, 置信度, 网格):")
        for item in self.detections:
            x1, y1, x2, y2 = item.bbox
            cell_repr = f"({item.cell[0]}, {item.cell[1]})" if item.cell else "-"
            lines.append(
                f"  - ({x1}, {y1}, {x2}, {y2}), {item.class_name}, "
                f"{item.confidence:.2f}, {cell_repr}"
            )

        return "\n".join(lines)


def _default_model_path() -> Path:
    """获取默认模型路径，若不存在则抛出异常。"""

    info = model_manager.get_default_model()
    if info is None:
        raise FileNotFoundError("未找到可用的缺陷检测模型，请确认 models 目录下存在模型文件。")
    return info.path


@lru_cache(maxsize=1)
def _load_model(model_path: Path) -> YOLO:
    """缓存加载 YOLO 模型"""

    if not model_manager.validate(model_path):
        raise FileNotFoundError(f"模型文件不可用: {model_path}")
    return YOLO(str(model_path))


class GridDefectDetector:
    """网格缺陷检测器"""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        confidence: float = 0.25,
        iou: float = 0.45,
        show_labels: bool = True,
    ) -> None:
        self.model_path = model_path or _default_model_path()
        self.confidence = confidence
        self.iou = iou
        self.show_labels = show_labels
        self._color_cache: Dict[int, Tuple[int, int, int]] = {}
        self._font_cache: Dict[int, Union[ImageFont.ImageFont, ImageFont.FreeTypeFont]] = {}
        self._font_path: Optional[Path] = None
        self._font_warning_emitted = False
        self._font_path = self._select_font_path()

    def set_thresholds(self, confidence: float, iou: float) -> None:
        self.confidence = confidence
        self.iou = iou

    def set_show_labels(self, value: bool) -> None:
        self.show_labels = value

    def detect_with_logging(self, image: np.ndarray, logger=None, detection_resolution=None, original_grid_boundaries=None) -> DetectionReport:
        """执行缺陷检测并输出网格统计日志

        Args:
            image: 输入图像
            logger: 日志器实例，如果为None则打印到控制台
            detection_resolution: 检测分辨率设置，None或"auto"表示自动，数字表示指定分辨率
            original_grid_boundaries: 扶正前的网格边界信息

        Returns:
            检测报告
        """
        report = self.detect(image, detection_resolution, original_grid_boundaries)

        # 生成网格缺陷统计日志
        grid_log = report.generate_grid_defect_log()

        if logger:
            logger.info("开始输出网格缺陷统计:")
            for line in grid_log.split('\n'):
                if line.strip():  # 跳过空行
                    logger.info(line)
        else:
            print(grid_log)

        return report

    def detect(self, image: np.ndarray, detection_resolution=None, original_grid_boundaries=None, rotation_matrix=None) -> DetectionReport:
        if image is None or image.size == 0:
            raise ValueError("输入图像为空，无法执行缺陷检测。")

        model = _load_model(self.model_path)

        h, w = image.shape[:2]

        # 根据传入的分辨率参数计算imgsz
        if detection_resolution == "original":
            # 原图分辨率：直接使用原图的最大尺寸，但确保32对齐
            max_dim = max(h, w)
            imgsz = int(np.ceil(max_dim / 32) * 32)
            # 不对原图分辨率进行上限限制，只进行32对齐
        elif detection_resolution is None or detection_resolution == "auto":
            # 自动模式：保持原有逻辑
            max_dim = max(h, w)
            imgsz = max(640, int(np.ceil(max_dim / 32) * 32))
            imgsz = min(imgsz, 1600)
        elif isinstance(detection_resolution, int):
            # 指定分辨率：使用用户指定的分辨率，但确保32对齐
            imgsz = int(np.ceil(detection_resolution / 32) * 32)
            imgsz = max(320, min(imgsz, 16384))  # 扩展支持超大分辨率，最高16384
        else:
            # 备用：使用默认逻辑
            max_dim = max(h, w)
            imgsz = max(640, int(np.ceil(max_dim / 32) * 32))
            imgsz = min(imgsz, 1600)

        start = time.perf_counter()
        results = model.predict(
            image,
            imgsz=imgsz,
            conf=self.confidence,
            iou=self.iou,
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

        # 修复类别映射错位问题：模型输出0-6，程序期望0-7（0为background，1为crack等）
        # 需要为模型输出添加偏移量，使模型0对应程序1（crack），模型1对应程序2，以此类推
        fixed_class_names = {}
        for model_id, name in class_names.items():
            # 模型类别映射到程序类别（+1偏移）
            program_id = model_id + 1
            fixed_class_names[program_id] = name
        class_names = fixed_class_names

        overlay = image.copy()
        detections: List[DetectionItem] = []
        per_class: Dict[str, int] = {}

        if result.boxes is None or result.boxes.xyxy is None:
            return DetectionReport(
                overlay_image=overlay,
                detections=detections,
                per_class_counts={},
                per_cell_counts={},
                grid_boundaries={"horizontal": [], "vertical": []},
                inference_time=elapsed,
                model_path=self.model_path,
                original_grid_boundaries=original_grid_boundaries,
                rotation_matrix=rotation_matrix,
            )

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        h_lines, v_lines = detect_grid_lines(image)
        h_boundaries = self._prepare_boundaries(h_lines, h)
        v_boundaries = self._prepare_boundaries(v_lines, w)

        per_cell: Dict[CellIndex, Dict[str, int]] = {}
        thickness = max(3, int(round(max(h, w) / 400)))

        for bbox_array, conf, class_id in zip(boxes_xyxy, confidences, class_ids):
            x1, y1, x2, y2 = bbox_array.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            # 应用类别映射：模型输出0-8 -> 程序类别1-9
            program_class_id = class_id + 1
            class_name = class_names.get(program_class_id, f"cls_{program_class_id}")
            per_class[class_name] = per_class.get(class_name, 0) + 1

            cell_index = self._locate_cell((x1, y1, x2, y2), h_boundaries, v_boundaries)

            if cell_index is not None:
                cell_counts = per_cell.setdefault(cell_index, {})
                cell_counts[class_name] = cell_counts.get(class_name, 0) + 1

            color = self._get_color(program_class_id)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)

            if self.show_labels:
                label = f"{class_name} {conf:.2f}"
                self._draw_label(overlay, label, (x1, y1 - 12), color, thickness)

            detections.append(
                DetectionItem(
                    bbox=(x1, y1, x2, y2),
                    class_id=program_class_id,
                    class_name=class_name,
                    confidence=float(conf),
                    cell=cell_index,
                )
            )

        return DetectionReport(
            overlay_image=overlay,
            detections=detections,
            per_class_counts=per_class,
            per_cell_counts=per_cell,
            grid_boundaries={"horizontal": h_boundaries, "vertical": v_boundaries},
            inference_time=elapsed,
            model_path=self.model_path,
            original_grid_boundaries=original_grid_boundaries,
            rotation_matrix=rotation_matrix,
        )

    @staticmethod
    def _prepare_boundaries(lines: List[int], max_size: int) -> List[int]:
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

    @staticmethod
    def _locate_cell(
        bbox: BBox,
        h_boundaries: List[int],
        v_boundaries: List[int],
    ) -> Optional[CellIndex]:
        if len(h_boundaries) < 2 or len(v_boundaries) < 2:
            return None

        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        row = GridDefectDetector._find_position(cy, h_boundaries)
        col = GridDefectDetector._find_position(cx, v_boundaries)

        if row is None or col is None:
            return None
        return row, col

    @staticmethod
    def _find_position(value: int, boundaries: List[int]) -> Optional[int]:
        for idx in range(len(boundaries) - 1):
            y1, y2 = boundaries[idx], boundaries[idx + 1]
            if y1 <= value < y2:
                return idx + 1  # 行列编号从1开始
        return None

    def _get_color(self, class_id: int) -> Tuple[int, int, int]:
        if class_id not in self._color_cache:
            golden_ratio = 0.61803398875
            hue = (class_id * golden_ratio) % 1.0
            saturation = 0.9
            value = 1.0
            r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
            self._color_cache[class_id] = (
                int(b * 255),
                int(g * 255),
                int(r * 255),
            )
        return self._color_cache[class_id]

    def _get_font(self, font_size: int) -> Union[ImageFont.ImageFont, ImageFont.FreeTypeFont]:
        font_size = max(10, int(font_size))
        cached = self._font_cache.get(font_size)
        if cached is not None:
            return cached

        for font_path in self._iter_font_paths():
            try:
                font = ImageFont.truetype(str(font_path), font_size)
                self._font_cache[font_size] = font
                self._font_path = font_path
                return font
            except (OSError, ValueError):
                continue

        if not self._font_warning_emitted:
            print(
                "警告: 未找到可用的中文字体，标签可能无法正确显示。"
                "可设置环境变量 GRID_DETECTION_FONT 指向支持中文的字体文件。",
                file=sys.stderr,
            )
            self._font_warning_emitted = True

        fallback_font = ImageFont.load_default()
        self._font_cache[font_size] = fallback_font
        return fallback_font

    def _iter_font_paths(self) -> Iterable[Path]:
        seen: set[str] = set()

        env_font = os.getenv("GRID_DETECTION_FONT")
        if env_font:
            env_path = Path(env_font).expanduser()
            if env_path.exists():
                resolved = str(env_path.resolve())
                if resolved not in seen:
                    seen.add(resolved)
                    yield env_path

        if self._font_path and self._font_path.exists():
            resolved = str(self._font_path.resolve())
            if resolved not in seen:
                seen.add(resolved)
                yield self._font_path

        for candidate in self._candidate_font_paths():
            try:
                resolved = str(candidate.resolve())
            except FileNotFoundError:
                resolved = str(candidate)
            if resolved in seen:
                continue
            if candidate.exists():
                seen.add(resolved)
                yield candidate

    @staticmethod
    def _candidate_font_paths() -> List[Path]:
        font_candidates = [
            Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc",
            Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "msyhbd.ttc",
            Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "simhei.ttf",
            Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts" / "simsun.ttc",
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/STHeiti Light.ttc"),
            Path("/System/Library/Fonts/STHeiti Medium.ttc"),
            Path("/Library/Fonts/Songti.ttc"),
            Path("/Library/Fonts/Hei.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            Path("/usr/share/fonts/truetype/droid/DroidSansFallback.ttf"),
            Path("/usr/share/fonts/truetype/arphic/ukai.ttc"),
        ]

        return list(dict.fromkeys(font_candidates))

    def _select_font_path(self) -> Optional[Path]:
        env_font = os.getenv("GRID_DETECTION_FONT")
        if env_font:
            env_path = Path(env_font).expanduser()
            if env_path.exists():
                return env_path

        for candidate in self._candidate_font_paths():
            if candidate.exists():
                return candidate
        return None

    def _draw_label(
        self,
        image: np.ndarray,
        text: str,
        origin: Tuple[int, int],
        color: Tuple[int, int, int],
        stroke_thickness: int,
    ) -> None:
        if not text:
            return

        x, y = origin
        padding = max(4, 4 + stroke_thickness // 2)
        font_size = max(14, int(round(18 + (stroke_thickness - 3) * 2)))
        font = self._get_font(font_size)

        try:
            bbox = font.getbbox(text)
        except AttributeError:
            temp_img = Image.new("RGB", (1, 1))
            temp_draw = ImageDraw.Draw(temp_img)
            bbox = temp_draw.textbbox((0, 0), text, font=font)

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        box_width = text_width + padding * 2
        box_height = text_height + padding * 2

        y = max(y, box_height + 1)
        box_x1 = int(x)
        box_y1 = int(y - box_height)
        box_x2 = box_x1 + int(box_width)
        box_y2 = box_y1 + int(box_height)

        img_h, img_w = image.shape[:2]
        region_x1 = max(0, min(box_x1, img_w))
        region_y1 = max(0, min(box_y1, img_h))
        region_x2 = max(0, min(box_x2, img_w))
        region_y2 = max(0, min(box_y2, img_h))

        if region_x1 >= region_x2 or region_y1 >= region_y2:
            return

        bg_color = tuple(int(min(255, c * 0.35 + 165)) for c in color)
        r_bg, g_bg, b_bg = bg_color[2], bg_color[1], bg_color[0]
        luminance = 0.2126 * r_bg + 0.7152 * g_bg + 0.0722 * b_bg
        text_color_bgr = (0, 0, 0) if luminance > 170 else (255, 255, 255)
        text_color_rgb = text_color_bgr[::-1]

        region = image[region_y1:region_y2, region_x1:region_x2]
        if region.size == 0:
            return

        region[:] = bg_color

        shift_x = box_x1 - region_x1
        shift_y = box_y1 - region_y1
        text_draw_x = padding - bbox[0] + shift_x
        text_draw_y = padding - bbox[1] + shift_y
        text_draw_x = max(0, text_draw_x)
        text_draw_y = max(0, text_draw_y)

        region_rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
        pil_region = Image.fromarray(region_rgb)
        draw = ImageDraw.Draw(pil_region)
        draw.text((text_draw_x, text_draw_y), text, font=font, fill=text_color_rgb)

        updated_region = cv2.cvtColor(np.array(pil_region), cv2.COLOR_RGB2BGR)
        np.copyto(region, updated_region)

__all__ = ["DetectionItem", "DetectionReport", "GridDefectDetector"]
