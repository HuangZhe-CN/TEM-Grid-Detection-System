"""大图像处理器 - 支持超大图像的智能处理和显示"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union
import numpy as np
from PIL import Image

from .cv_unicode_io import imread_unicode


class LargeImageHandler:
    """大图像处理器 - 为超大图像提供智能缩放和原始处理分离"""

    def __init__(self, max_display_size: Tuple[int, int] = (4096, 4096)):
        """
        初始化大图像处理器

        Args:
            max_display_size: 最大显示尺寸 (width, height)
        """
        self.max_display_size = max_display_size
        self.original_path: Optional[str] = None
        self.original_size: Optional[Tuple[int, int]] = None
        self.scale_factor: float = 1.0
        self.display_image: Optional[np.ndarray] = None

    def load_image(self, image_path: str) -> Tuple[bool, Optional[np.ndarray]]:
        """
        加载图像，自动处理超大图像

        Returns:
            Tuple[success, display_image]: (是否成功, 用于显示的缩放图像)
        """
        try:
            self.original_path = str(image_path)

            # 临时禁用PIL的像素限制
            original_max_pixels = Image.MAX_IMAGE_PIXELS
            Image.MAX_IMAGE_PIXELS = None

            # 导入所需的模块
            import cv2

            # 首先获取原始图像信息（不加载全部数据）
            with Image.open(image_path) as img:
                self.original_size = img.size
                width, height = img.size

                # 计算是否需要缩放
                max_w, max_h = self.max_display_size
                scale_w = max_w / width
                scale_h = max_h / height
                self.scale_factor = min(scale_w, scale_h, 1.0)  # 不放大，只缩小

                if self.scale_factor < 1.0:
                    warnings.warn(
                        f"图像尺寸 {width}x{height} 超过显示限制，"
                        f"缩放到 {int(width*self.scale_factor)}x{int(height*self.scale_factor)} "
                        f"用于显示（缩放比例: {self.scale_factor:.3f}）"
                    )

                    # 创建缩放版本用于显示
                    display_size = (int(width * self.scale_factor),
                                  int(height * self.scale_factor))
                    img.thumbnail(display_size, Image.Resampling.LANCZOS)

                    # 转换为numpy数组
                    display_img_array = np.array(img)
                    if len(display_img_array.shape) == 3 and display_img_array.shape[2] == 3:
                        # RGB转BGR (OpenCV格式)
                        display_img_array = cv2.cvtColor(display_img_array, cv2.COLOR_RGB2BGR)

                    self.display_image = display_img_array

                    # 恢复PIL限制
                    Image.MAX_IMAGE_PIXELS = original_max_pixels
                    return True, display_img_array
                else:
                    # 图像尺寸合适，正常加载
                    image = imread_unicode(image_path)
                    if image is not None:
                        self.display_image = image
                        # 恢复PIL限制
                        Image.MAX_IMAGE_PIXELS = original_max_pixels
                        return True, image
                    else:
                        # 恢复PIL限制
                        Image.MAX_IMAGE_PIXELS = original_max_pixels
                        return False, None

        except Exception as e:
            # 确保恢复PIL限制
            try:
                Image.MAX_IMAGE_PIXELS = original_max_pixels
            except:
                pass
            warnings.warn(f"加载图像失败: {e}")
            return False, None

    def get_original_image_path(self) -> Optional[str]:
        """获取原始图像路径，用于算法处理"""
        return self.original_path

    def get_scale_info(self) -> Dict[str, Any]:
        """获取缩放信息"""
        return {
            'original_size': self.original_size,
            'scale_factor': self.scale_factor,
            'display_size': tuple(int(s * self.scale_factor) for s in self.original_size) if self.original_size else None,
            'is_scaled': self.scale_factor < 1.0
        }

    def process_with_original_algorithm(self, algorithm_func, *args, **kwargs) -> Any:
        """
        使用原始图像进行算法处理

        Args:
            algorithm_func: 算法函数，接受图像路径或图像数组作为第一个参数
            *args, **kwargs: 传递给算法函数的其他参数

        Returns:
            算法处理结果
        """
        if not self.original_path:
            raise ValueError("未加载原始图像")

        # 根据算法函数的参数类型决定传递方式
        import inspect

        sig = inspect.signature(algorithm_func)
        first_param_name = list(sig.parameters.keys())[0] if sig.parameters else None

        if first_param_name and ('path' in first_param_name.lower() or 'file' in first_param_name.lower()):
            # 算法期望文件路径
            return algorithm_func(self.original_path, *args, **kwargs)
        else:
            # 算法期望图像数组，需要完整加载原始图像
            try:
                # 临时禁用PIL的像素限制以加载原始图像
                original_max_pixels = Image.MAX_IMAGE_PIXELS
                Image.MAX_IMAGE_PIXELS = None

                original_image = imread_unicode(self.original_path)
                if original_image is None:
                    raise ValueError("无法加载原始图像进行算法处理")

                result = algorithm_func(original_image, *args, **kwargs)

                # 恢复PIL限制
                Image.MAX_IMAGE_PIXELS = original_max_pixels

                return result

            except Exception as e:
                # 确保恢复PIL限制
                Image.MAX_IMAGE_PIXELS = original_max_pixels
                raise e

    def convert_coordinates_display_to_original(self, display_coords: Tuple[int, int]) -> Tuple[int, int]:
        """
        将显示图像坐标转换为原始图像坐标

        Args:
            display_coords: 显示图像中的坐标 (x, y)

        Returns:
            原始图像中的坐标 (x, y)
        """
        if self.scale_factor >= 1.0:
            return display_coords

        x, y = display_coords
        original_x = int(x / self.scale_factor)
        original_y = int(y / self.scale_factor)

        return original_x, original_y

    def convert_coordinates_original_to_display(self, original_coords: Tuple[int, int]) -> Tuple[int, int]:
        """
        将原始图像坐标转换为显示图像坐标

        Args:
            original_coords: 原始图像中的坐标 (x, y)

        Returns:
            显示图像中的坐标 (x, y)
        """
        if self.scale_factor >= 1.0:
            return original_coords

        x, y = original_coords
        display_x = int(x * self.scale_factor)
        display_y = int(y * self.scale_factor)

        return display_x, display_y

    def get_processing_info(self) -> str:
        """获取处理信息文本"""
        if not self.original_size:
            return "未加载图像"

        info = []
        w, h = self.original_size
        info.append(f"原始尺寸: {w} × {h} ({w*h:,} 像素)")

        if self.scale_factor < 1.0:
            dw, dh = int(w * self.scale_factor), int(h * self.scale_factor)
            info.append(f"显示尺寸: {dw} × {dh} ({dw*dh:,} 像素)")
            info.append(f"缩放比例: {self.scale_factor:.3f}")
            info.append("✅ 处理使用原始图像，保证精度")
        else:
            info.append("无需缩放，直接处理原图")

        return "\n".join(info)


def create_large_image_handler(image_path: str, max_display_size: Tuple[int, int] = (4096, 4096)) -> Tuple[bool, Optional[LargeImageHandler]]:
    """
    便捷函数：创建大图像处理器并加载图像

    Returns:
        Tuple[success, handler]: (是否成功, 处理器实例)
    """
    handler = LargeImageHandler(max_display_size)
    success, display_image = handler.load_image(image_path)

    if success:
        return True, handler
    else:
        return False, None


# 添加缺失的cv2导入
import cv2