#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
应用配置管理
提供系统配置的加载、保存和管理功能
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

class AppConfig:
    """应用配置管理器"""

    def __init__(self, config_path: Optional[str] = None):
        """初始化配置管理器

        Args:
            config_path: 配置文件路径，如果为None则使用默认路径
        """
        if config_path is None:
            # 使用默认配置文件路径
            self.config_path = Path.home() / '.grid_detection_system' / 'config.json'
        else:
            self.config_path = Path(config_path)

        self._config = self._load_default_config()
        self.load()

    def _load_default_config(self) -> Dict[str, Any]:
        """加载默认配置"""
        return {
            'grid': {
                'size': 9,
                'white_threshold': 250,
                'membrane_threshold': 0.75
            },
            'ui': {
                'theme': 'light',
                'window_size': [1200, 800],
                'remember_window_state': True
            },
            'processing': {
                'max_workers': 4,
                'output_format': 'png',
                'quality': 95
            },
            'paths': {
                'default_input_dir': '',
                'default_output_dir': '',
                'recent_files': []
            }
        }

    def load(self) -> bool:
        """从文件加载配置

        Returns:
            bool: 加载成功返回True，否则返回False
        """
        if not self.config_path.exists():
            return False

        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                loaded_config = json.load(f)
                self._config.update(loaded_config)
            return True
        except (json.JSONDecodeError, IOError) as e:
            print(f"配置文件加载失败: {e}")
            return False

    def save(self) -> bool:
        """保存配置到文件

        Returns:
            bool: 保存成功返回True，否则返回False
        """
        try:
            # 确保配置目录存在
            self.config_path.parent.mkdir(parents=True, exist_ok=True)

            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self._config, f, indent=2, ensure_ascii=False)
            return True
        except IOError as e:
            print(f"配置文件保存失败: {e}")
            return False

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置项

        Args:
            key: 配置键，支持点分格式，如 'grid.size'
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split('.')
        value = self._config

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def set(self, key: str, value: Any) -> None:
        """设置配置项

        Args:
            key: 配置键，支持点分格式，如 'grid.size'
            value: 配置值
        """
        keys = key.split('.')
        config = self._config

        # 导航到最后一级的父级
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        # 设置最后一级的值
        config[keys[-1]] = value

    def get_grid_config(self) -> Dict[str, Any]:
        """获取网格相关配置"""
        return self.get('grid', {})

    def get_ui_config(self) -> Dict[str, Any]:
        """获取界面相关配置"""
        return self.get('ui', {})

    def get_processing_config(self) -> Dict[str, Any]:
        """获取处理相关配置"""
        return self.get('processing', {})

    def get_paths_config(self) -> Dict[str, Any]:
        """获取路径相关配置"""
        return self.get('paths', {})

    def add_recent_file(self, file_path: str) -> None:
        """添加最近文件"""
        recent_files = self.get('paths.recent_files', [])

        # 移除已存在的相同路径
        if file_path in recent_files:
            recent_files.remove(file_path)

        # 添加到开头
        recent_files.insert(0, file_path)

        # 限制最大数量
        max_recent = 10
        if len(recent_files) > max_recent:
            recent_files = recent_files[:max_recent]

        self.set('paths.recent_files', recent_files)

    def get_recent_files(self) -> list:
        """获取最近文件列表"""
        return self.get('paths.recent_files', [])

    def reset_to_defaults(self) -> None:
        """重置为默认配置"""
        self._config = self._load_default_config()

    def get_all_config(self) -> Dict[str, Any]:
        """获取所有配置"""
        return self._config.copy()

# 全局配置实例
_global_config = None

def get_app_config() -> AppConfig:
    """获取全局配置实例"""
    global _global_config
    if _global_config is None:
        _global_config = AppConfig()
    return _global_config