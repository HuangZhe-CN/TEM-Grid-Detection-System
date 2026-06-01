#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图像查看器组件
支持缩放、拖拽等交互功能
"""

import cv2
import numpy as np
from typing import Optional
from PySide6.QtWidgets import (QWidget, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
                              QToolBar, QTabWidget, QVBoxLayout,
                              QSizePolicy, QStyle)
from PySide6.QtGui import QAction
from PySide6.QtCore import Signal, QPoint, QRectF, QTimer, Qt, QSize
from PySide6.QtGui import (QPixmap, QImage, QPainter, QColor, QFont, QPen)


class ImageViewer(QGraphicsView):
    """支持缩放、拖拽的图像查看器"""

    imageClicked = Signal(QPoint)  # 图像点击信号

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setObjectName("imageDisplayLabel")
        self.setMinimumSize(400, 300)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QColor(236, 239, 244))
        self.setAcceptDrops(True)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self._pixmap = QPixmap()
        self._scale = 1.0
        self._fit_scale = 1.0
        self._min_scale = 0.1
        self._max_scale = 8.0

        self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

        self.show_placeholder()

    def show_placeholder(self) -> None:
        """显示占位符图像"""
        placeholder = QPixmap(400, 300)
        placeholder.fill(QColor(236, 239, 244))

        painter = QPainter(placeholder)
        painter.setPen(QColor(79, 85, 97))
        painter.setFont(QFont("Segoe UI", 12))
        painter.drawText(
            placeholder.rect(),
            Qt.AlignmentFlag.AlignCenter,
            "拖拽图像到此处\n或点击选择文件",
        )
        painter.end()

        self._set_pixmap(placeholder)

    def get_original_image_path(self) -> Optional[str]:
        """获取原始图像路径，用于算法处理"""
        if hasattr(self, '_large_image_handler') and self._large_image_handler:
            return self._large_image_handler.get_original_image_path()
        return None

    def get_large_image_handler(self):
        """获取大图像处理器实例"""
        return getattr(self, '_large_image_handler', None)

    def set_image(self, image_path_or_array):
        """设置要显示的图像"""
        try:
            if isinstance(image_path_or_array, str):
                # 从文件路径加载，使用大图像处理器
                from grid_detection_system.utils.large_image_handler import create_large_image_handler

                success, handler = create_large_image_handler(image_path_or_array, max_display_size=(4096, 4096))
                if not success:
                    return False

                # 存储处理器，便于后续使用
                self._large_image_handler = handler
                image = handler.display_image
            elif isinstance(image_path_or_array, dict):
                # 处理dict格式的结果，提取图像数组
                if 'corrected_image' in image_path_or_array:
                    image = image_path_or_array['corrected_image']
                elif 'image' in image_path_or_array:
                    image = image_path_or_array['image']
                else:
                    # 如果dict中没有图像数据，显示占位符
                    self.show_placeholder()
                    return False
            else:
                # 直接使用numpy数组
                image = image_path_or_array

            if image is None:
                self.show_placeholder()
                return False

            # 检查是否为numpy数组
            import numpy as np
            if not isinstance(image, np.ndarray):
                print(f"无效的图像数据类型: {type(image)}")
                self.show_placeholder()
                return False

            # 转换为QPixmap
            if len(image.shape) == 3:
                # BGR to RGB
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w, ch = image_rgb.shape
                bytes_per_line = ch * w
                qt_image = QImage(image_rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            else:
                # 灰度图
                h, w = image.shape
                bytes_per_line = w
                qt_image = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_Grayscale8)

            self._set_pixmap(QPixmap.fromImage(qt_image))
            QTimer.singleShot(0, self.fit_to_window)
            return True

        except Exception as e:
            print(f"加载图像失败: {e}")
            import traceback
            traceback.print_exc()
            self.show_placeholder()
            return False

    def _set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.reset_view()

    def reset_view(self) -> None:
        if self._pixmap.isNull():
            return

        self._scale = 1.0
        self.resetTransform()
        self._update_fit_scale()
        self.centerOn(self._pixmap_item)
        self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

    def fit_to_window(self) -> None:
        if self._pixmap.isNull():
            return

        self._update_fit_scale()
        target_scale = min(self._fit_scale, self._max_scale)
        target_scale = max(target_scale, 1e-4)
        self.resetTransform()
        self._scale = target_scale
        if abs(target_scale - 1.0) > 1e-4:
            self.scale(target_scale, target_scale)
        self.centerOn(self._pixmap_item)

    def zoom_in(self) -> None:
        self._apply_scale_factor(1.25)

    def zoom_out(self) -> None:
        self._apply_scale_factor(0.8)

    def _apply_scale_factor(self, factor: float) -> None:
        if self._pixmap.isNull():
            return

        min_scale = min(self._min_scale, self._fit_scale if self._fit_scale > 0 else self._min_scale)
        min_scale = max(min_scale, 1e-4)
        new_scale = self._scale * factor
        new_scale = max(min_scale, min(self._max_scale, new_scale))
        factor_to_apply = new_scale / self._scale if self._scale != 0 else 1.0

        if abs(factor_to_apply - 1.0) < 1e-4:
            return

        self._scale = new_scale
        self.scale(factor_to_apply, factor_to_apply)

    def wheelEvent(self, event):
        """鼠标滚轮事件 - 缩放"""
        if self._pixmap.isNull():
            event.ignore()
            return

        angle = event.angleDelta().y()
        factor = 1.25 if angle > 0 else 0.8
        self._apply_scale_factor(factor)
        event.accept()

    def mousePressEvent(self, event):
        """鼠标按下事件"""
        if event.button() == Qt.MouseButton.LeftButton and not self._pixmap.isNull():
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.RightButton and not self._pixmap.isNull():
            scene_pos = self.mapToScene(event.pos())
            self.imageClicked.emit(scene_pos.toPoint())

        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        """鼠标释放事件"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

        super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event):
        """拖拽进入事件"""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        """拖拽放下事件"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                if file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    self.set_image(file_path)
                    event.acceptProposedAction()
                    return
        super().dropEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_fit_scale()

    def _update_fit_scale(self) -> None:
        if self._pixmap.isNull():
            self._fit_scale = 1.0
            return

        view_size = self.viewport().size()
        if view_size.width() <= 0 or view_size.height() <= 0:
            self._fit_scale = 1.0
            return

        pixmap_size = self._pixmap.size()
        if pixmap_size.width() == 0 or pixmap_size.height() == 0:
            self._fit_scale = 1.0
            return

        scale_x = view_size.width() / pixmap_size.width()
        scale_y = view_size.height() / pixmap_size.height()
        self._fit_scale = min(scale_x, scale_y, 1.0)


class ImageTabViewer(QWidget):
    """标签页式图像查看器 - 三个独立页面"""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # 创建标签页控件
        self.tab_widget = QTabWidget()
        self.tab_widget.setTabPosition(QTabWidget.TabPosition.North)
        self.tab_widget.setObjectName("imageTabWidget")

        # 原图标签页
        original_tab = QWidget()
        original_layout = QVBoxLayout(original_tab)
        original_layout.setContentsMargins(4, 4, 4, 4)
        self.original_viewer = ImageViewer()
        original_layout.addWidget(self.original_viewer)

        # 原图工具栏
        original_toolbar = self.create_toolbar(self.original_viewer)
        original_layout.insertWidget(0, original_toolbar)

        self.tab_widget.addTab(original_tab, "原图")

        # 扶正图像标签页
        corrected_tab = QWidget()
        corrected_layout = QVBoxLayout(corrected_tab)
        corrected_layout.setContentsMargins(4, 4, 4, 4)
        self.corrected_viewer = ImageViewer()
        corrected_layout.addWidget(self.corrected_viewer)

        # 扶正图像工具栏
        corrected_toolbar = self.create_toolbar(self.corrected_viewer)
        corrected_layout.insertWidget(0, corrected_toolbar)

        self.tab_widget.addTab(corrected_tab, "扶正图像")

        # 网格过滤标签页
        filtered_tab = QWidget()
        filtered_layout = QVBoxLayout(filtered_tab)
        filtered_layout.setContentsMargins(4, 4, 4, 4)
        self.filtered_viewer = ImageViewer()
        filtered_layout.addWidget(self.filtered_viewer)

        # 网格过滤工具栏
        filtered_toolbar = self.create_toolbar(self.filtered_viewer)
        filtered_layout.insertWidget(0, filtered_toolbar)

        self.tab_widget.addTab(filtered_tab, "网格过滤")

        layout.addWidget(self.tab_widget)

    def create_toolbar(self, viewer):
        """为每个查看器创建工具栏"""
        toolbar = QToolBar()
        toolbar.setObjectName("imageToolbar")
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setAllowedAreas(Qt.ToolBarArea.NoToolBarArea)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        def add_action(text, slot, icon_role=None):
            action = QAction(text, toolbar)
            if icon_role is not None:
                action.setIcon(self.style().standardIcon(icon_role))
            action.triggered.connect(slot)
            toolbar.addAction(action)
            return action

        add_action("适应窗口", viewer.fit_to_window, QStyle.StandardPixmap.SP_DesktopIcon)
        add_action("重置视图", viewer.reset_view, QStyle.StandardPixmap.SP_BrowserReload)
        toolbar.addSeparator()
        add_action("放大", viewer.zoom_in, QStyle.StandardPixmap.SP_ArrowUp)
        add_action("缩小", viewer.zoom_out, QStyle.StandardPixmap.SP_ArrowDown)

        return toolbar

    def set_original_image(self, image_path_or_array):
        """设置原图"""
        result = self.original_viewer.set_image(image_path_or_array)
        if result:
            # 自动切换到原图标签页
            self.tab_widget.setCurrentIndex(0)
        return result

    def set_corrected_image(self, image_path_or_array):
        """设置扶正图像"""
        result = self.corrected_viewer.set_image(image_path_or_array)
        if result:
            # 自动切换到扶正图像标签页
            self.tab_widget.setCurrentIndex(1)
        return result

    def set_filtered_image(self, image_path_or_array):
        """设置网格过滤图像"""
        result = self.filtered_viewer.set_image(image_path_or_array)
        if result:
            # 自动切换到网格过滤标签页
            self.tab_widget.setCurrentIndex(2)
        return result

    # 保持向后兼容性的方法
    def set_result_image(self, image_path_or_array):
        """设置结果图像 - 重定向到网格过滤"""
        return self.set_filtered_image(image_path_or_array)

    def reset_views(self):
        """重置所有视图"""
        self.original_viewer.reset_view()
        self.corrected_viewer.reset_view()
        self.filtered_viewer.reset_view()

    def fit_to_windows(self):
        """适应窗口"""
        # 只对当前活动标签页的查看器执行适应窗口
        current_index = self.tab_widget.currentIndex()
        if current_index == 0:
            self.original_viewer.fit_to_window()
        elif current_index == 1:
            self.corrected_viewer.fit_to_window()
        elif current_index == 2:
            self.filtered_viewer.fit_to_window()

    def get_current_tab_name(self):
        """获取当前标签页名称"""
        current_index = self.tab_widget.currentIndex()
        return self.tab_widget.tabText(current_index)


# 向后兼容性别名
ImageComparisonViewer = ImageTabViewer