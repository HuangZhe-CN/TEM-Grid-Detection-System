#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GUI模块
包含图形用户界面组件
"""

from .main_window import GridDetectionMainWindow
from .style_manager import GridStyleManager
from .image_viewer import ImageViewer, ImageComparisonViewer
from .control_panels import (
    FileControlPanel,
    GridCorrectionPanel,
    GridFilterPanel,
    ProgressPanel,
    ResultsPanel
)

__all__ = [
    'GridDetectionMainWindow',
    'GridStyleManager',
    'ImageViewer',
    'ImageComparisonViewer',
    'FileControlPanel',
    'GridCorrectionPanel',
    'GridFilterPanel',
    'ProgressPanel',
    'ResultsPanel'
]

# 模块版本
__version__ = "1.0.0"