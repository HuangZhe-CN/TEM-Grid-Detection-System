#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置模块
包含系统配置和参数设置
"""

from .settings import GridDetectionConfig, get_default_config, load_config, save_config

__all__ = [
    'GridDetectionConfig',
    'get_default_config',
    'load_config',
    'save_config'
]

# 模块版本
__version__ = "1.0.0"