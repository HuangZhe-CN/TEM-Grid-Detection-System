#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核心算法模块
包含网格处理的核心算法实现
"""

from .grid_corrector import GridCrossCorrector
from .grid_analyzer import analyze_grid_line_width
from .grid_filter import (
    list_membrane_images,
    detect_grid_lines,
    analyze_membrane_content,
    filter_grid_by_membrane_content,
    process_image,
    process_single_image
)
from .offset_tuner import analyze_precise_grid_boundaries
from .membrane_extractor import extract_membrane_with_marks, compute_mark_mask
from .defect_detector import GridDefectDetector, DetectionItem, DetectionReport
from .model_manager import model_manager, ModelManager, ModelInfo

__all__ = [
    'GridCrossCorrector',
    'analyze_grid_line_width',
    'list_membrane_images',
    'detect_grid_lines',
    'analyze_membrane_content',
    'filter_grid_by_membrane_content',
    'process_image',
    'process_single_image',
    'analyze_precise_grid_boundaries',
    'extract_membrane_with_marks',
    'compute_mark_mask',
    'GridDefectDetector',
    'DetectionItem',
    'DetectionReport',
    'model_manager',
    'ModelManager',
    'ModelInfo'
]

# 模块版本
__version__ = "1.0.0"