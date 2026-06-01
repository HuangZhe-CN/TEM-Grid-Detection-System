import sys
import logging
import importlib
import types
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from grid_detection_system.utils.cv_unicode_io import imread_unicode, imwrite_unicode

# Ensure mos2 v2.0 package is importable
CURRENT_DIR = Path(__file__).resolve().parent
MOS2_ROOT = CURRENT_DIR / "mos2 v2.0"
if MOS2_ROOT.exists():
    sys.path.append(str(MOS2_ROOT))

core_dir = MOS2_ROOT / "core"
if str(core_dir) not in sys.path:
    sys.path.append(str(core_dir))

if "core" not in sys.modules:
    core_stub = types.ModuleType("core")
    core_stub.__path__ = [str(core_dir)]  # type: ignore[attr-defined]
    sys.modules["core"] = core_stub

if "core.sam_integrator" not in sys.modules:
    sam_stub = types.ModuleType("core.sam_integrator")

    class _StubSAMModel:
        """Fallback SAM模型，占位避免强依赖"""

        def is_available(self) -> bool:
            return False

    class SAMModelManager:  # type: ignore
        def __init__(self):
            self._current_model = _StubSAMModel()

        def get_available_models(self):
            return []

        def load_model(self, *_args, **_kwargs):
            return False

        def get_current_model(self):
            return self._current_model

    sam_stub.SAMModelManager = SAMModelManager  # type: ignore[attr-defined]
    sys.modules["core.sam_integrator"] = sam_stub

# 创建存根类用于在没有mos2 v2.0时的兼容性
class _StubMembraneDetector:
    def __init__(self, *args, **kwargs):
        pass

    def is_available(self) -> bool:
        return False

    def detect(self, *args, **kwargs):
        return None

class _StubMarkDetector:
    def __init__(self, *args, **kwargs):
        pass

    def is_available(self) -> bool:
        return False

    def detect(self, *args, **kwargs):
        return None

try:
    membrane_module = importlib.import_module("core.membrane_detector")
    MembraneDetector = getattr(membrane_module, "MembraneDetector")
    MarkDetector = getattr(membrane_module, "MarkDetector")
except ImportError:  # pragma: no cover - import guard
    # 如果无法导入mos2 v2.0，使用存根类
    MembraneDetector = _StubMembraneDetector
    MarkDetector = _StubMarkDetector

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("membrane_mark_extractor")

TARGET_MAX_DIM = 1200


def _ensure_odd(value: int) -> int:
    return value + 1 if value % 2 == 0 else value


def _resize_with_scale(image: np.ndarray, scale: float) -> np.ndarray:
    if abs(scale - 1.0) < 1e-6:
        return image
    new_w = max(1, int(round(image.shape[1] * scale)))
    new_h = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _processing_scale(height: int, width: int) -> float:
    max_dim = max(height, width)
    if max_dim <= TARGET_MAX_DIM:
        return 1.0
    return TARGET_MAX_DIM / max_dim


def _filter_components(
    mask: np.ndarray,
    min_area: float,
    max_area: float,
    min_length: Optional[float] = None,
    max_thickness: Optional[float] = None,
    center_window: Optional[Tuple[int, int, int, int]] = None,
) -> np.ndarray:
    if mask is None or mask.size == 0:
        return mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    filtered = np.zeros_like(mask)
    img_h, img_w = mask.shape

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue

        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]
        longest = max(width, height)
        shortest = min(width, height)

        if min_length is not None and longest < min_length:
            continue

        if max_thickness is not None and shortest > max_thickness:
            continue

        if center_window is not None:
            x_min, y_min, x_max, y_max = center_window
            cx = stats[i, cv2.CC_STAT_LEFT] + width / 2.0
            cy = stats[i, cv2.CC_STAT_TOP] + height / 2.0
            if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
                continue

        filtered[labels == i] = 255

    return filtered


def list_corrected_images(search_dir: Path) -> List[Path]:
    """Return sorted list of *_corrected.png images under the given directory."""
    if not search_dir.exists():
        return []
    return sorted(search_dir.glob("*_corrected.png"))


def build_grid_mask(gray: np.ndarray) -> np.ndarray:
    """Detect grid-like thin strokes across the sheet."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    base = max(h, w)
    vertical_kernel_height = _ensure_odd(max(9, base // 120))
    horizontal_kernel_width = _ensure_odd(max(9, base // 120))

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_kernel_height))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_kernel_width, 1))

    vertical = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, vertical_kernel)
    horizontal = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, horizontal_kernel)

    _, v_bin = cv2.threshold(vertical, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, h_bin = cv2.threshold(horizontal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    grid_mask = cv2.bitwise_or(v_bin, h_bin)

    # Bridge small gaps in incomplete grid lines
    bridge_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, _ensure_odd(max(5, base // 260))))
    bridge_horz = cv2.getStructuringElement(cv2.MORPH_RECT, (_ensure_odd(max(5, base // 260)), 1))
    grid_mask = cv2.morphologyEx(grid_mask, cv2.MORPH_CLOSE, bridge_vert, iterations=1)
    grid_mask = cv2.morphologyEx(grid_mask, cv2.MORPH_CLOSE, bridge_horz, iterations=1)
    grid_mask = cv2.morphologyEx(
        grid_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    img_area = float(h * w)
    filtered = _filter_components(
        grid_mask,
        min_area=img_area * 0.00005,
        max_area=img_area * 0.18,
        min_length=max(h, w) * 0.08,
    )
    return filtered


def build_cross_mask(gray: np.ndarray) -> np.ndarray:
    """Detect central cross marks used for alignment."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    kernel_base = _ensure_odd(max(13, min(h, w) // 60))
    cross_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_base, kernel_base))

    cross_top = cv2.morphologyEx(blur, cv2.MORPH_TOPHAT, cross_kernel)
    _, cross_bin = cv2.threshold(cross_top, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cross_mask = cv2.morphologyEx(cross_bin, cv2.MORPH_CLOSE, cross_kernel, iterations=1)

    img_area = float(h * w)
    cx_min, cx_max = int(w * 0.25), int(w * 0.75)
    cy_min, cy_max = int(h * 0.25), int(h * 0.75)
    filtered = _filter_components(
        cross_mask,
        min_area=img_area * 0.0005,
        max_area=img_area * 0.08,
        min_length=max(h, w) * 0.12,
        max_thickness=max(h, w) * 0.12,
        center_window=(cx_min, cy_min, cx_max, cy_max),
    )
    return filtered


def build_digit_mask(gray: np.ndarray) -> np.ndarray:
    """Detect printed digits/labels around the border."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    adaptive = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        _ensure_odd(31),
        5,
    )

    opened = cv2.morphologyEx(
        adaptive,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    h, w = gray.shape
    img_area = float(h * w)
    filtered = _filter_components(
        opened,
        min_area=img_area * 0.00002,
        max_area=img_area * 0.004,
    )

    if np.count_nonzero(filtered) == 0:
        return filtered

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(filtered, connectivity=8)
    border_filtered = np.zeros_like(filtered)
    margin = max(5, int(max(h, w) * 0.06))

    for i in range(1, num_labels):
        left = stats[i, cv2.CC_STAT_LEFT]
        top = stats[i, cv2.CC_STAT_TOP]
        width = stats[i, cv2.CC_STAT_WIDTH]
        height = stats[i, cv2.CC_STAT_HEIGHT]
        right = left + width
        bottom = top + height

        touches_border = (
            left <= margin
            or top <= margin
            or right >= w - margin
            or bottom >= h - margin
        )
        if touches_border:
            border_filtered[labels == i] = 255

    border_filtered = cv2.dilate(
        border_filtered,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    return border_filtered


def build_corner_square_mask(image: np.ndarray) -> np.ndarray:
    """Detect bright corner squares by analysing each corner region individually."""
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    h, w = value.shape
    margin_x = max(40, int(w * 0.18))
    margin_y = max(40, int(h * 0.18))

    result = np.zeros((h, w), dtype=np.uint8)

    corner_slices = [
        (slice(0, margin_y), slice(0, margin_x)),  # top-left
        (slice(0, margin_y), slice(w - margin_x, w)),  # top-right
        (slice(h - margin_y, h), slice(0, margin_x)),  # bottom-left
        (slice(h - margin_y, h), slice(w - margin_x, w)),  # bottom-right
    ]

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    for y_slice, x_slice in corner_slices:
        y_start = 0 if y_slice.start is None else y_slice.start
        x_start = 0 if x_slice.start is None else x_slice.start
        sat_roi = saturation[y_slice, x_slice]
        val_roi = value[y_slice, x_slice]

        if sat_roi.size == 0 or val_roi.size == 0:
            continue

        bright = cv2.inRange(val_roi, 210, 255)  # type: ignore[arg-type]
        low_sat = cv2.inRange(sat_roi, 0, 70)  # type: ignore[arg-type]
        roi_mask = cv2.bitwise_and(bright, low_sat)

        if cv2.countNonZero(roi_mask) == 0:
            _, otsu = cv2.threshold(val_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            roi_mask = cv2.bitwise_and(otsu, cv2.inRange(sat_roi, 0, 90))  # type: ignore[arg-type]

        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        roi_area = float(roi_mask.shape[0] * roi_mask.shape[1])

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area <= 0 or area < roi_area * 0.01:
                continue

            rect = cv2.minAreaRect(cnt)
            (cx_local, cy_local), (width_rect, height_rect), _ = rect
            if width_rect <= 0 or height_rect <= 0:
                continue

            long_side = max(width_rect, height_rect)
            short_side = min(width_rect, height_rect)
            if short_side / long_side < 0.75:
                continue

            rect_area = width_rect * height_rect
            if rect_area <= 0 or area / rect_area < 0.7:
                continue

            cx_global = x_start + cx_local
            cy_global = y_start + cy_local
            near_corner = (
                (cx_global <= margin_x and cy_global <= margin_y)
                or (cx_global >= w - margin_x and cy_global <= margin_y)
                or (cx_global <= margin_x and cy_global >= h - margin_y)
                or (cx_global >= w - margin_x and cy_global >= h - margin_y)
            )
            if not near_corner:
                continue

            cnt_global = cnt.copy()
            cnt_global[:, 0, 0] += x_start
            cnt_global[:, 0, 1] += y_start
            cv2.drawContours(result, [cnt_global], -1, 255, thickness=-1)
            break

    if cv2.countNonZero(result) == 0:
        return result

    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel_open, iterations=1)
    return result


def compute_mark_mask(image: np.ndarray, mark_detector: Optional[Any] = None) -> Tuple[np.ndarray, dict]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    h, w = gray.shape
    scale = _processing_scale(h, w)
    work_gray = _resize_with_scale(gray, scale)

    grid_mask_small = build_grid_mask(work_gray)
    cross_mask_small = build_cross_mask(work_gray)
    digit_mask_small = build_digit_mask(work_gray)
    if image.ndim == 3:
        work_color = _resize_with_scale(image, scale)
    else:
        work_color = cv2.cvtColor(work_gray, cv2.COLOR_GRAY2BGR)
    corner_mask_small = build_corner_square_mask(work_color)

    combined_mask_small = cv2.bitwise_or(grid_mask_small, cross_mask_small)
    combined_mask_small = cv2.bitwise_or(combined_mask_small, digit_mask_small)
    combined_mask_small = cv2.bitwise_or(combined_mask_small, corner_mask_small)

    combined_mask = combined_mask_small
    if abs(scale - 1.0) > 1e-6:
        combined_mask = cv2.resize(combined_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

    def _resize_mask(mask: np.ndarray) -> np.ndarray:
        if abs(scale - 1.0) < 1e-6:
            return mask.copy()
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    combined_mask = cv2.morphologyEx(
        combined_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    marks_meta: dict = {
        "scale": scale,
        "ratios": {
            "grid": float(cv2.countNonZero(grid_mask_small)) / max(1, grid_mask_small.size),
            "cross": float(cv2.countNonZero(cross_mask_small)) / max(1, cross_mask_small.size),
            "digit": float(cv2.countNonZero(digit_mask_small)) / max(1, digit_mask_small.size),
            "corner": float(cv2.countNonZero(corner_mask_small)) / max(1, corner_mask_small.size),
        },
        "layers": {
            "grid": _resize_mask(grid_mask_small),
            "cross": _resize_mask(cross_mask_small),
            "digit": _resize_mask(digit_mask_small),
            "corner": _resize_mask(corner_mask_small),
        },
    }

    if mark_detector is not None:
        corner_result = mark_detector.detect_corner_marks(image)
        marks_meta["corner_marks"] = corner_result
        if corner_result.get("success"):
            combined_mask = cv2.bitwise_or(combined_mask, corner_result["marks_mask"])

    combined_mask = cv2.morphologyEx(
        combined_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )

    return combined_mask, marks_meta


def remove_marks(image: np.ndarray, mark_mask: np.ndarray) -> np.ndarray:
    cleaned = image.copy()
    if cleaned.ndim == 2:
        cleaned[mark_mask > 0] = 0
    else:
        cleaned[mark_mask > 0] = (0, 0, 0)
    return cleaned


def detect_grid_boundary(grid_mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """检测9×9网格的外边界，返回(x_min, y_min, x_max, y_max)"""
    if grid_mask is None or cv2.countNonZero(grid_mask) == 0:
        return None

    # 找到所有网格线的轮廓
    contours, _ = cv2.findContours(grid_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 找到包含所有网格线的边界框
    all_points = np.vstack([cnt.reshape(-1, 2) for cnt in contours])
    x_min, y_min = np.min(all_points, axis=0)
    x_max, y_max = np.max(all_points, axis=0)

    # 确保边界在图像范围内
    h, w = grid_mask.shape
    x_min = max(0, x_min)
    y_min = max(0, y_min)
    x_max = min(w, x_max)
    y_max = min(h, y_max)

    return (x_min, y_min, x_max, y_max)


def extract_membrane_with_marks(image_path: Path, output_dir: Path, detector: Any) -> Optional[Path]:
    image = imread_unicode(image_path)
    if image is None:
        logger.error("无法读取图像: %s", image_path)
        return None

    mark_mask, mark_info = compute_mark_mask(image, detector.mark_detector if hasattr(detector, 'mark_detector') else None)

    cleaned_image = remove_marks(image, mark_mask)

    detection_result = detector.detect_membrane(cleaned_image, preserve_marks=False)
    if not detection_result.get('success'):
        logger.error("膜检测失败: %s", detection_result.get('error', '未知错误'))
        return None

    membrane_mask = detection_result['membrane_mask']

    layers = mark_info.get("layers", {})
    retained_mask: Optional[np.ndarray]
    if layers:
        retained_mask = layers.get("grid")
        if retained_mask is None:
            retained_mask = mark_mask.copy()
        else:
            retained_mask = retained_mask.copy()
        cross_layer = layers.get("cross")
        if cross_layer is not None:
            retained_mask = cv2.bitwise_or(retained_mask, cross_layer)
        corner_layer = layers.get("corner")
        if corner_layer is not None:
            retained_mask = cv2.bitwise_or(retained_mask, corner_layer)
    else:
        retained_mask = mark_mask.copy() if mark_mask is not None else None

    final_composite = np.zeros_like(image)

    # 在保留的标记区域填充原始图像
    if retained_mask is not None:
        final_composite[retained_mask > 0] = image[retained_mask > 0]

    # 检测网格边界并在网格内保留原始图像
    grid_mask = layers.get("grid") if layers else None
    if grid_mask is not None:
        grid_boundary = detect_grid_boundary(grid_mask)
        if grid_boundary is not None:
            x_min, y_min, x_max, y_max = grid_boundary
            # 在网格区域内保留原始图像
            final_composite[y_min:y_max, x_min:x_max] = image[y_min:y_max, x_min:x_max]

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_membrane.png"

    success = imwrite_unicode(output_path, final_composite)
    if not success:
        logger.error("结果保存失败: %s", output_path)
        return None

    logger.info("处理完成: %s -> %s", image_path.name, output_path.name)
    return output_path


def prompt_and_process(images: List[Path], detector: Any, output_dir: Path) -> None:
    while True:
        print("\n可处理的图像：")
        for idx, path in enumerate(images, start=1):
            print(f"  {idx}. {path.name}")
        choice = input("输入要处理的编号（q退出）：").strip()
        if choice.lower() in {"q", "quit", "exit"}:
            break
        if not choice.isdigit():
            print("输入无效，请输入编号。")
            continue
        index = int(choice) - 1
        if not (0 <= index < len(images)):
            print("编号超出范围，请重新选择。")
            continue

        selected = images[index]
        result_path = extract_membrane_with_marks(selected, output_dir, detector)
        if result_path:
            print(f"输出文件：{result_path}")


def main() -> None:
    images_dir = CURRENT_DIR / "images"
    output_dir = CURRENT_DIR / "membrane_outputs"

    images = list_corrected_images(images_dir)
    if not images:
        fallback_dir = CURRENT_DIR / "corrected_images"
        images = list_corrected_images(fallback_dir)
        if images:
            print("在 images 目录未找到 *_corrected.png，改为使用 corrected_images 目录。")
            images_dir = fallback_dir
    if not images:
        print("未找到 *_corrected.png 文件，请确认已生成扶正图像。")
        return

    detector = MembraneDetector()
    prompt_and_process(images, detector, output_dir)


if __name__ == "__main__":
    main()
