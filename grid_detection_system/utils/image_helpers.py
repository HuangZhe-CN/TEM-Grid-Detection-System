#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像处理辅助函数
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def ensure_color_image(image: np.ndarray) -> np.ndarray:
    """确保图像是彩色的(3通道)"""
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif len(image.shape) == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def ensure_gray_image(image: np.ndarray) -> np.ndarray:
    """确保图像是灰度的(单通道)"""
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def get_image_center(image: np.ndarray) -> Tuple[int, int]:
    """获取图像中心点坐标"""
    h, w = image.shape[:2]
    return w // 2, h // 2


def crop_image_center(image: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """从图像中心裁剪指定尺寸"""
    h, w = image.shape[:2]
    crop_w, crop_h = size

    start_x = max(0, (w - crop_w) // 2)
    start_y = max(0, (h - crop_h) // 2)
    end_x = min(w, start_x + crop_w)
    end_y = min(h, start_y + crop_h)

    return image[start_y:end_y, start_x:end_x]


def resize_keep_aspect(image: np.ndarray, max_size: Tuple[int, int]) -> np.ndarray:
    """按比例缩放图像，保持宽高比"""
    h, w = image.shape[:2]
    max_w, max_h = max_size

    scale = min(max_w / w, max_h / h)
    if scale >= 1:
        return image

    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """归一化图像到0-1范围"""
    return image.astype(np.float32) / 255.0


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """反归一化图像到0-255范围"""
    return (image * 255).astype(np.uint8)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """应用CLAHE对比度限制自适应直方图均衡化"""
    if len(image.shape) == 3:
        # 对彩色图像，在LAB空间的L通道应用CLAHE
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    else:
        # 对灰度图像直接应用CLAHE
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        return clahe.apply(image)


def calculate_image_stats(image: np.ndarray) -> dict:
    """计算图像统计信息"""
    if len(image.shape) == 3:
        image = ensure_gray_image(image)

    return {
        'mean': float(np.mean(image)),
        'std': float(np.std(image)),
        'min': int(np.min(image)),
        'max': int(np.max(image)),
        'median': float(np.median(image))
    }