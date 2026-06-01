#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统配置管理
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class GridDetectionConfig:
    """网格检测系统配置"""

    # 网格扶正配置
    target_angle_deg: float = 45.0
    tolerance_deg: float = 0.5

    # 网格过滤配置
    membrane_threshold: float = 0.75
    grid_size: int = 9

    # 图像处理配置
    white_threshold: int = 250
    edge_strip_width: int = 80

    # 路径配置
    input_dir: str = "data/input"
    output_dir: str = "data/output"
    temp_dir: str = "data/temp"

    # 日志配置
    log_level: str = "INFO"
    log_file: Optional[str] = None

    # 处理选项
    debug_mode: bool = False
    save_intermediate: bool = False
    parallel_processing: bool = True


def get_default_config() -> GridDetectionConfig:
    """获取默认配置"""
    return GridDetectionConfig()


def load_config(config_path: Path) -> GridDetectionConfig:
    """从文件加载配置"""
    try:
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            return GridDetectionConfig(**config_dict)
        else:
            # 配置文件不存在，返回默认配置
            return get_default_config()
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        return get_default_config()


def save_config(config: GridDetectionConfig, config_path: Path) -> bool:
    """保存配置到文件"""
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(config), f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"保存配置文件失败: {e}")
        return False


def get_config_path() -> Path:
    """获取配置文件路径"""
    return Path(__file__).parent / "params.json"


# 全局配置实例
_global_config: Optional[GridDetectionConfig] = None


def get_global_config() -> GridDetectionConfig:
    """获取全局配置实例"""
    global _global_config
    if _global_config is None:
        config_path = get_config_path()
        _global_config = load_config(config_path)
    return _global_config


def update_global_config(config: GridDetectionConfig) -> bool:
    """更新全局配置"""
    global _global_config
    _global_config = config
    config_path = get_config_path()
    return save_config(config, config_path)