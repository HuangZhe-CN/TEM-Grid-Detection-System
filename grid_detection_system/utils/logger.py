#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
日志工具
"""

import logging
import sys
from pathlib import Path
from typing import Optional


class GridDetectionLogger:
    """网格检测系统日志管理器"""

    def __init__(self, name: str = "GridDetection"):
        self.name = name
        self._logger: Optional[logging.Logger] = None

    def setup(self, level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
        """设置日志配置"""
        self._logger = logging.getLogger(self.name)
        self._logger.setLevel(getattr(logging, level.upper(), logging.INFO))

        # 清除现有的处理器
        self._logger.handlers.clear()

        # 创建格式化器
        formatter = logging.Formatter(
            '[%(asctime)s] [%(levelname)s] %(name)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 控制台处理器
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        self._logger.addHandler(console_handler)

        # 文件处理器（如果指定了日志文件）
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding='utf-8')
            file_handler.setFormatter(formatter)
            self._logger.addHandler(file_handler)

        return self._logger

    def get_logger(self) -> logging.Logger:
        """获取日志器实例"""
        if self._logger is None:
            return self.setup()
        return self._logger


# 全局日志器实例
_global_logger: Optional[GridDetectionLogger] = None


def get_logger(name: str = "GridDetection") -> logging.Logger:
    """获取全局日志器"""
    global _global_logger
    if _global_logger is None:
        _global_logger = GridDetectionLogger(name)
    return _global_logger.get_logger()


def setup_logging(level: str = "INFO", log_file: Optional[str] = None, name: str = "GridDetection") -> logging.Logger:
    """设置全局日志配置"""
    global _global_logger
    _global_logger = GridDetectionLogger(name)
    return _global_logger.setup(level, log_file)