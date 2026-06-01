#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
网格检测系统样式管理器
加载与 MOS₂ v2.0 一致的现代化主题
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image


class GridStyleManager:
    """提供与 MOS₂ v2.0 一致的主题加载与应用能力"""

    _cached_stylesheet: str | None = None

    @classmethod
    def get_main_stylesheet(cls) -> str:
        """获取主样式表，包含动态调色板替换"""
        if cls._cached_stylesheet:
            return cls._cached_stylesheet

        qss_path = Path(__file__).parent / "themes" / "light_blue.qss"
        if qss_path.exists():
            try:
                qss = qss_path.read_text(encoding="utf-8")
                qss = cls._replace_palette_placeholders(qss, qss_path)
                cls._cached_stylesheet = qss
                return qss
            except Exception:
                pass

        cls._cached_stylesheet = cls._fallback_stylesheet()
        return cls._cached_stylesheet

    @classmethod
    def apply_application_theme(cls, app) -> None:
        """将主题应用到 QApplication"""
        try:
            stylesheet = cls.get_main_stylesheet()
            if app:
                app.setStyle("Fusion")
                app.setStyleSheet(stylesheet)
        except Exception:
            # 主题应用失败时静默回退，避免影响主流程
            pass

    # ------------------------------------------------------------------
    # 调色板构建
    # ------------------------------------------------------------------
    @classmethod
    def _replace_palette_placeholders(cls, qss: str, qss_path: Path) -> str:
        palette = cls._build_palette()
        icons_dir = (qss_path.parent / "icons").as_posix()
        qss = qss.replace('url(icons/', f'url({icons_dir}/')
        for placeholder, value in palette.items():
            qss = qss.replace(placeholder, value)
        return qss

    @classmethod
    def _build_palette(cls) -> Dict[str, str]:
        base_rgb = cls._extract_brand_color()

        def _clamp(x: float) -> int:
            return max(0, min(255, int(round(x))))

        def _hex(rgb) -> str:
            return '#{:02X}{:02X}{:02X}'.format(*[int(v) for v in rgb])

        def _mix(rgb, ratio: float) -> tuple[int, int, int]:
            r, g, b = rgb
            white = 255
            return (
                _clamp(r * ratio + white * (1 - ratio)),
                _clamp(g * ratio + white * (1 - ratio)),
                _clamp(b * ratio + white * (1 - ratio)),
            )

        def _shift(rgb, dr: float, dg: float, db: float) -> tuple[int, int, int]:
            r, g, b = rgb
            return _clamp(r + dr), _clamp(g + dg), _clamp(b + db)

        palette = {
            "__PRIMARY__": _hex(base_rgb),
            "__HOVER__": _hex(_shift(base_rgb, -10, -20, -25)),
            "__ACCENT__": _hex(base_rgb),
            "__BORDER__": _hex(_mix(base_rgb, 0.10)),
            "__BG__": _hex(_mix(base_rgb, 0.03)),
            "__BG_ALT__": _hex(_mix(base_rgb, 0.06)),
            "__TINT__": _hex(_mix(base_rgb, 0.12)),
            "__TINT2__": _hex(_mix(base_rgb, 0.18)),
            "__TAB_TEXT__": _hex(_shift(base_rgb, -35, -55, -75)),
            "__SCROLL_HOVER__": _hex(_mix(base_rgb, 0.22)),
            "__IMAGE_BORDER__": _hex(_mix(base_rgb, 0.18)),
        }
        return palette

    @classmethod
    def _extract_brand_color(cls) -> tuple[int, int, int]:
        """从 logo 中提取基础主色，失败时使用默认科研蓝"""
        default_color = (90, 155, 234)
        logo_paths = [
            Path(__file__).resolve().parent.parent / "assets" / "logo.png",
            Path(__file__).resolve().parent.parent.parent / "assets" / "logo.png",
        ]

        for logo_path in logo_paths:
            if logo_path.exists():
                try:
                    img = Image.open(str(logo_path)).convert("RGB").resize((64, 64))
                    np_img = np.array(img)
                    avg = np.mean(np_img.reshape(-1, 3), axis=0)
                    r, g, b = [int(v) for v in avg]
                    if not (b >= r and b >= g):
                        b = max(b, int((r + g + b) / 3))
                    return (r, g, b)
                except Exception:
                    break
        return default_color

    @staticmethod
    def _fallback_stylesheet() -> str:
        """主题文件缺失时的兜底样式，确保界面仍可用"""
        return """
            QMainWindow { background: #F5F7FA; color: #1F2A37; }
            QPushButton { background: #5E81AC; color: #FFFFFF; border-radius: 6px; padding: 6px 14px; }
            QPushButton:hover { background: #81A1C1; }
            QGroupBox { border: 1px solid #D8DEE9; border-radius: 6px; margin-top: 16px; padding-top: 12px; }
            QLineEdit, QComboBox { border: 1px solid #D8DEE9; border-radius: 4px; padding: 4px 8px; }
        """