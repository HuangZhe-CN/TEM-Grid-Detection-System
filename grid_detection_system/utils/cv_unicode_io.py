"""OpenCV 图像读写工具，兼容包含非 ASCII 字符的路径。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import cv2
import numpy as np

PathLike = Union[str, Path]


def imread_unicode(path: PathLike, flags: int = cv2.IMREAD_COLOR, max_size: Optional[tuple] = None) -> Optional[np.ndarray]:
    """可靠读取包含非 ASCII 路径的图像文件。

    当 `cv2.imread` 因 Windows 下的路径编码问题返回 ``None`` 时，
    利用 ``numpy.fromfile`` 先读取字节，再交给 ``cv2.imdecode`` 解析。

    Args:
        path: 图像文件路径
        flags: OpenCV读取标志
        max_size: 最大尺寸 (width, height)，如果图像超过此尺寸将自动缩放

    Returns:
        图像数组，如果读取失败返回None
    """
    import warnings
    from PIL import Image

    # 设置PIL的安全限制，允许读取更大的图像
    Image.MAX_IMAGE_PIXELS = None  # 禁用PIL的像素数限制检查

    file_path = str(path)

    # 首先尝试直接读取
    try:
        buffer = np.fromfile(file_path, dtype=np.uint8)
    except FileNotFoundError:
        return None
    except OSError:
        # 其他 I/O 异常同样视为失败
        return None

    if buffer.size == 0:
        return None

    # 尝试使用PIL先读取图像信息来检查尺寸
    try:
        with Image.open(file_path) as img:
            width, height = img.size
            total_pixels = width * height

            # OpenCV最大像素数限制
            OPENCV_MAX_PIXELS = 2**30 - 1  # 1,073,741,823

            if total_pixels > OPENCV_MAX_PIXELS:
                warnings.warn(f"图像尺寸 {width}x{height} ({total_pixels:,} 像素) 超过OpenCV限制，将进行缩放")

                # 计算缩放比例
                if max_size:
                    target_width, target_height = max_size
                else:
                    # 更保守的缩放策略：确保不超过OpenCV限制
                    # 使用更小的缩放因子以避免边界问题
                    scale_factor = 0.5  # 降低到50%以留出更多余量
                    target_pixels = int(OPENCV_MAX_PIXELS * scale_factor)
                    aspect_ratio = width / height
                    target_height = int((target_pixels / aspect_ratio) ** 0.5)
                    target_width = int(target_height * aspect_ratio)

                    # 使用更大的尺寸以获得更清晰的图像
                    # 确保不超过OpenCV限制，但尽可能保持高分辨率
                    max_safe_pixels = int(OPENCV_MAX_PIXELS * 0.8)  # 使用OpenCV限制的80%

                    # 如果计算的尺寸仍然太大，重新计算
                    if target_width * target_height > max_safe_pixels:
                        scale = (max_safe_pixels / (target_width * target_height)) ** 0.5
                        target_width = int(target_width * scale)
                        target_height = int(target_height * scale)

                    # 设置合理的最大尺寸，但不要太小
                    max_dimension = 30000  # 最大30K像素，可以保留更多细节
                    if target_width > max_dimension:
                        target_width = max_dimension
                        target_height = int(target_width / aspect_ratio)
                    if target_height > max_dimension:
                        target_height = max_dimension
                        target_width = int(target_height * aspect_ratio)

                # 使用PIL进行缩放
                img_copy = img.copy()
                img_copy.thumbnail((target_width, target_height), Image.Resampling.LANCZOS)

                # 转换为numpy数组再转为OpenCV格式
                img_array = np.array(img_copy)
                if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                    # RGB转BGR (OpenCV格式)
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                elif len(img_array.shape) == 2:
                    # 灰度图转BGR
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)

                # 验证图像数据
                if img_array.size == 0 or np.max(img_array) == 0:
                    warnings.warn(f"缩放后图像异常，尝试使用OpenCV重试")
                    # 使用OpenCV重试
                    try:
                        # 读取原图
                        img_cv = cv2.imdecode(buffer, flags)
                        if img_cv is not None:
                            # 计算缩放比例
                            scale = min(target_width / width, target_height / height)
                            new_width = int(width * scale)
                            new_height = int(height * scale)
                            img_array = cv2.resize(img_cv, (new_width, new_height), interpolation=cv2.INTER_AREA)
                    except Exception as e:
                        warnings.warn(f"OpenCV重试也失败: {e}")
                        return None

                return img_array
    except Exception as e:
        warnings.warn(f"无法使用PIL预检查图像: {e}")

    # 尝试使用OpenCV直接解码
    try:
        image = cv2.imdecode(buffer, flags)
        return image
    except cv2.error as e:
        if "pixels <= CV_IO_MAX_IMAGE_PIXELS" in str(e):
            warnings.warn(f"图像尺寸过大，OpenCV无法处理: {e}")
            return None
        else:
            raise


def imwrite_unicode(
    path: PathLike,
    image: np.ndarray,
    params: Optional[Sequence[int]] = None,
) -> bool:
    """将图像写入可能包含非 ASCII 字符的路径。

    先使用 ``cv2.imencode`` 转为内存缓冲，再通过 ``tofile`` 写盘。
    """

    file_path = str(path)
    ext = Path(file_path).suffix or ".png"
    encode_params: Iterable[int] = params if params is not None else []

    success, buffer = cv2.imencode(ext, image, encode_params)
    if not success:
        return False

    try:
        buffer.tofile(file_path)
    except OSError:
        return False

    return True
