#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型管理器
简化版本，用于扫描和验证可用的缺陷检测模型。
参考 MOS2 v2.0 架构，提供统一的模型加载入口。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class ModelInfo:
    """模型元数据"""

    name: str
    path: Path
    size_bytes: int
    format: str

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)


class ModelManager:
    """模型管理器"""

    SUPPORTED_SUFFIXES = {".pt", ".onnx", ".engine"}

    def __init__(self, search_roots: Optional[List[Path]] = None) -> None:
        project_root = Path(__file__).resolve().parents[1]
        default_model_dir = project_root / "models"

        if search_roots is None:
            search_roots = [default_model_dir]

        self.search_roots: List[Path] = search_roots

    def discover_models(self) -> List[ModelInfo]:
        """扫描所有模型目录，返回模型信息列表。"""

        discovered: Dict[str, ModelInfo] = {}

        for root in self.search_roots:
            if not root.exists():
                continue

            for file_path in root.rglob("*"):
                if not file_path.is_file():
                    continue
                if file_path.suffix.lower() not in self.SUPPORTED_SUFFIXES:
                    continue

                info = ModelInfo(
                    name=file_path.name,
                    path=file_path,
                    size_bytes=file_path.stat().st_size,
                    format=file_path.suffix.lower(),
                )

                # 使用文件名作为键，保留体积更大的版本
                existing = discovered.get(info.name)
                if existing is None or info.size_bytes > existing.size_bytes:
                    discovered[info.name] = info

        return sorted(discovered.values(), key=lambda item: item.name)

    def get_available_models(self) -> List[dict]:
        """获取可用模型列表，返回字典格式以便GUI使用。"""

        models = self.discover_models()
        available_models = []

        for model_info in models:
            available_models.append({
                'name': model_info.name,
                'path': str(model_info.path),
                'size': f"{model_info.size_mb:.1f}MB",
                'format': model_info.format,
                'size_bytes': model_info.size_bytes
            })

        return available_models

    def get_default_model(self) -> Optional[ModelInfo]:
        """获取默认模型（优先选择 best.pt 或第一个可用模型）。"""

        models = self.discover_models()
        if not models:
            return None

        # 优先选择文件名中包含 "best" 的 pt 模型
        for candidate in models:
            if candidate.format == ".pt" and "best" in candidate.name.lower():
                return candidate

        # 退而求其次返回第一个模型
        return models[0]

    def validate(self, model_path: Path) -> bool:
        """验证模型文件是否可用。"""

        return (
            model_path.exists()
            and model_path.is_file()
            and model_path.suffix.lower() in self.SUPPORTED_SUFFIXES
            and model_path.stat().st_size > 0
        )


# 提供一个默认的模型管理器实例，保持与 MOS2 v2.0 类似的调用方式
model_manager = ModelManager()

__all__ = ["ModelInfo", "ModelManager", "model_manager"]
