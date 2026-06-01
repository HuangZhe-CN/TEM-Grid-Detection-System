#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
网格识别检测系统 - Grid Detection System
专门用于处理网格图像的识别、扶正、分析和过滤的完整系统
"""

__version__ = "1.0.0"
__author__ = "Grid Detection Team"
__description__ = "专业的网格图像处理和分析系统"

# 导入核心组件
try:
    from .core.grid_corrector import GridCrossCorrector
    from .core.grid_analyzer import analyze_grid_line_width
    from .core.grid_filter import list_membrane_images, detect_grid_lines, analyze_membrane_content
    from .core.offset_tuner import analyze_precise_grid_boundaries
    from .core.membrane_extractor import extract_membrane_with_marks
    from .utils.cv_unicode_io import imread_unicode, imwrite_unicode

    # GUI组件（可选导入）
    try:
        from .gui.main_window import GridDetectionMainWindow
        GUI_AVAILABLE = True
    except ImportError:
        GUI_AVAILABLE = False

    __all__ = [
        'GridCrossCorrector',
        'analyze_grid_line_width',
        'list_membrane_images',
        'detect_grid_lines',
        'analyze_membrane_content',
        'analyze_precise_grid_boundaries',
        'extract_membrane_with_marks',
        'imread_unicode',
        'imwrite_unicode'
    ]

    if GUI_AVAILABLE:
        __all__.append('GridDetectionMainWindow')

except ImportError as e:
    print(f"Warning: Some components could not be imported: {e}")
    __all__ = []
    GUI_AVAILABLE = False

def get_version():
    """获取版本信息"""
    return __version__

def get_info():
    """获取系统信息"""
    return {
        'name': 'Grid Detection System',
        'version': __version__,
        'description': __description__,
        'author': __author__
    }