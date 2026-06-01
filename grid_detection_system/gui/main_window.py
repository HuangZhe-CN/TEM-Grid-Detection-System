#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
网格检测系统主界面
与MOS2 v2.0设计风格一致的现代化GUI
"""

import sys
import os
import csv
from pathlib import Path
from typing import Optional, Dict, List

from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                              QSplitter, QScrollArea, QTabWidget, QFrame, QMenuBar,
                              QStatusBar, QToolBar, QPushButton, QLabel,
                              QFileDialog, QMessageBox, QSizePolicy, QApplication,
                              QStyle)
from PySide6.QtCore import (Signal, Slot, QObject, QThread, QTimer, Qt, QSize,
                           QRectF, QPoint, QSettings)
from PySide6.QtGui import (QIcon, QPixmap, QImage, QPainter, QColor, QFont,
                          QPen, QAction)
import numpy as np

# 添加项目路径
current_dir = Path(__file__).parent.parent
project_root = current_dir.parent  # 指向包含grid_detection_system的目录
sys.path.insert(0, str(project_root))

try:
    from .style_manager import GridStyleManager
    from .image_viewer import ImageTabViewer, ImageViewer
    from .control_panels import (
        FileControlPanel,
        UnifiedProcessingPanel,
        ProgressPanel,
        ResultsPanel
    )
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    from grid_detection_system.gui.style_manager import GridStyleManager
    from grid_detection_system.gui.image_viewer import ImageTabViewer, ImageViewer
    from grid_detection_system.gui.control_panels import (
        FileControlPanel,
        UnifiedProcessingPanel,
        ProgressPanel,
        ResultsPanel
    )
# 可视化模块已移除 - visualization_panel 和 nature_visualization_widget


class GridDetectionWorker(QObject):
    """工作线程"""

    progressUpdated = Signal(int, str, str)
    resultReady = Signal(object, str)
    errorOccurred = Signal(str)
    finished = Signal()

    def __init__(self):
        super().__init__()
        self.current_task = None
        self.current_params = {}  # Initialize as empty dict instead of None
        self.input_path = None

    def set_task(self, task_type, input_path, params):
        """设置任务"""
        self.current_task = task_type
        self.input_path = input_path or ""  # Ensure it's never None, use empty string as fallback
        self.current_params = params or {}  # Ensure it's never None

    @Slot()
    def run(self):
        """执行任务"""
        try:
            # 确保在工作线程中也有正确的Python路径
            import sys
            from pathlib import Path
            project_root = Path(__file__).parent.parent.parent
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))

            if self.current_task == "correction":
                self._run_correction()
            elif self.current_task == "filtering":
                self._run_filtering()
            elif self.current_task == "complete_workflow":
                self._run_complete_workflow()
            elif self.current_task == "analysis":
                self._run_analysis()
            elif self.current_task == "grid_slicing":
                self._run_grid_slicing()
            elif self.current_task == "slice_workflow":
                self._run_slice_workflow()
        except Exception as e:
            self.errorOccurred.emit(str(e))
        finally:
            self.finished.emit()

    def _run_correction(self):
        """执行网格扶正"""
        self.progressUpdated.emit(10, "网格扶正", "加载图像...")

        # 导入核心模块
        from grid_detection_system.core.grid_corrector import GridCrossCorrector

        # 验证输入路径
        if not self.input_path:
            self.errorOccurred.emit("无效的图像路径")
            return

        self.progressUpdated.emit(30, "网格扶正", "初始化算法...")

        # 创建扶正器
        corrector = GridCrossCorrector(
            target_angle_deg=self.current_params.get('target_angle_deg', 45.0),
            tolerance_deg=self.current_params.get('tolerance_deg', 0.5)
        )

        self.progressUpdated.emit(50, "网格扶正", "执行扶正算法...")

        # 执行扶正 - 使用原始图像路径，算法会处理超大图像
        result = corrector.process_single_image(self.input_path)

        self.progressUpdated.emit(90, "网格扶正", "处理完成")

        # 发送结果 - 确保扶正结果显示在扶正图像标签页
        if result and result.get('success') and 'corrected_image' in result:
            self.resultReady.emit({
                'step': 'correction',
                'image': result['corrected_image'],
                'result_info': result
            }, "网格扶正完成")
        else:
            self.resultReady.emit(result, "网格扶正完成")

        self.progressUpdated.emit(100, "网格扶正", "任务完成")

    def _run_filtering(self):
        """执行网格过滤"""
        self.progressUpdated.emit(10, "网格过滤", "准备处理...")

        corrected_image = self.current_params.get('corrected_image')
        grid_cells = self.current_params.get('grid_cells_to_filter', '')

        if corrected_image is not None:
            from grid_detection_system.core.grid_filter import process_corrected_image

            self.progressUpdated.emit(30, "网格过滤", "使用扶正图像执行过滤...")

            image_name = self.current_params.get('filename') or (
                Path(self.input_path).name if self.input_path else "corrected_image"
            )

            result = process_corrected_image(
                corrected_image,
                grid_cells_to_filter=grid_cells,
                image_name=image_name
            )
        else:
            from grid_detection_system.core.grid_filter import process_single_image

            self.progressUpdated.emit(30, "网格过滤", "分析原始图像网格...")

            # 执行过滤 - 兼容旧流程
            # 验证输入路径
            if not self.input_path:
                self.errorOccurred.emit("无效的图像路径")
                return

            result = process_single_image(
                self.input_path,
                membrane_threshold=self.current_params.get('membrane_threshold', 0.75),
                grid_size=self.current_params.get('grid_size', 9),
                white_threshold=self.current_params.get('white_threshold', 250),
                grid_cells_to_filter=grid_cells
            )

        self.progressUpdated.emit(90, "网格过滤", "处理完成")

        if result is not None:
            # 发送过滤结果到网格过滤标签页
            self.resultReady.emit({
                'step': 'filtering',
                'image': result
            }, "网格过滤完成")
        else:
            self.errorOccurred.emit("网格过滤失败")

        self.progressUpdated.emit(100, "网格过滤", "任务完成")

    def _run_complete_workflow(self):
        """执行完整工作流：扶正 -> 过滤"""
        try:
            # === 第一步：扶正 ===
            self.progressUpdated.emit(5, "完整工作流", "开始网格扶正...")

            from grid_detection_system.core.grid_corrector import GridCrossCorrector

            # 验证输入路径
            if not self.input_path:
                self.errorOccurred.emit("无效的图像路径")
                return

            self.progressUpdated.emit(15, "完整工作流", "初始化扶正算法...")

            # 创建扶正器
            corrector = GridCrossCorrector(
                target_angle_deg=self.current_params.get('target_angle_deg', 45.0),
                tolerance_deg=self.current_params.get('tolerance_deg', 0.5)
            )

            self.progressUpdated.emit(30, "完整工作流", "执行网格扶正...")

            # 执行扶正 - 使用原始图像路径，算法会处理超大图像
            correction_result = corrector.process_single_image(self.input_path)

            if not correction_result['success']:
                self.errorOccurred.emit("网格扶正失败")
                return

            corrected_image = correction_result['corrected_image']

            self.progressUpdated.emit(45, "完整工作流", "扶正完成，显示结果...")

            # 发送扶正结果到扶正预览窗口
            self.resultReady.emit({
                'step': 'correction',
                'image': corrected_image,
                'result_info': correction_result
            }, "网格扶正完成")

            # === 第二步：过滤 ===
            self.progressUpdated.emit(55, "完整工作流", "开始网格过滤...")

            from grid_detection_system.core.grid_filter import process_corrected_image

            self.progressUpdated.emit(70, "完整工作流", "分析网格并执行过滤...")

            # 执行过滤 - 使用扶正后的图像
            filtered_image = process_corrected_image(
                corrected_image,
                grid_cells_to_filter=self.current_params.get('grid_cells_to_filter', ''),
                image_name=f"corrected_{self.current_params.get('filename', 'image')}"
            )

            self.progressUpdated.emit(85, "完整工作流", "过滤完成，显示结果...")

            if filtered_image is not None:
                # 发送过滤结果到过滤预览窗口
                self.resultReady.emit({
                    'step': 'filtering',
                    'image': filtered_image
                }, "网格过滤完成")

                # 发送最终结果到最终结果预览窗口
                self.resultReady.emit({
                    'step': 'final',
                    'image': filtered_image,
                    'correction_result': correction_result
                }, "完整工作流完成")
            else:
                self.errorOccurred.emit("网格过滤失败")
                return

            self.progressUpdated.emit(100, "完整工作流", "所有步骤完成")

        except Exception as e:
            self.errorOccurred.emit(f"完整工作流执行失败: {e}")

    def _run_analysis(self):
        """执行网格分析"""
        self.progressUpdated.emit(10, "网格分析", "加载图像...")

        try:
            from grid_detection_system.utils.large_image_handler import LargeImageHandler
            import numpy as np
            import cv2

            # 验证输入路径
            if not self.input_path:
                self.errorOccurred.emit("无效的图像路径")
                return

            # 使用大图像处理器加载用于分析的图像
            handler = LargeImageHandler(max_display_size=(8192, 8192))  # 分析时允许更大的尺寸
            success, display_image = handler.load_image(self.input_path)
            if not success:
                self.errorOccurred.emit("无法读取图像文件")
                return

            # 获取原始图像信息进行分析
            original_size = handler.original_size
            w, h = original_size
            scale_factor = handler.scale_factor

            self.progressUpdated.emit(30, "网格分析", "分析图像特征...")

            # 转换为灰度图
            if len(display_image.shape) == 3:
                gray = cv2.cvtColor(display_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = display_image

            # 基于缩放因子估算原始图像的统计信息
            original_h = int(h / scale_factor) if scale_factor > 0 else h
            original_w = int(w / scale_factor) if scale_factor > 0 else w

            self.progressUpdated.emit(50, "网格分析", "分析网格线特征...")

            # 检测白色网格线
            white_mask = gray > 250

            # 分析水平和垂直投影
            horizontal_projection = np.sum(white_mask, axis=1)
            vertical_projection = np.sum(white_mask, axis=0)

            # 计算统计信息
            h_max_strength = np.max(horizontal_projection)
            v_max_strength = np.max(vertical_projection)
            h_mean_strength = np.mean(horizontal_projection)
            v_mean_strength = np.mean(vertical_projection)

            self.progressUpdated.emit(80, "网格分析", "生成分析报告...")

            # 创建分析报告
            report = [
                f"原始图像尺寸: {original_w}x{original_h} ({original_w*original_h:,} 像素)",
                f"显示图像尺寸: {w}x{h} (缩放比例: {scale_factor:.3f})",
                f"水平投影最大强度: {h_max_strength:.0f}",
                f"水平投影平均强度: {h_mean_strength:.1f}",
                f"垂直投影最大强度: {v_max_strength:.0f}",
                f"垂直投影平均强度: {v_mean_strength:.1f}",
                "",
                "网格线检测建议:",
                f"- 白色阈值: 250",
                f"- 最小线条强度: {max(h_max_strength * 0.3, v_max_strength * 0.3):.0f}",
                f"- 预计网格间距: {original_w//9:.0f}x{original_h//9:.0f} (基于9x9网格)",
                "",
                "✅ 处理将使用原始图像，保证检测精度"
            ]

            report_text = "\n".join(report)

            self.progressUpdated.emit(100, "网格分析", "分析完成")

            # 返回分析结果
            self.resultReady.emit({
                'analysis_report': report_text,
                'original_size': (original_w, original_h),
                'display_size': (w, h),
                'scale_factor': scale_factor,
                'projections': {
                    'horizontal': horizontal_projection,
                    'vertical': vertical_projection
                }
            }, "网格分析完成")

        except Exception as e:
            self.errorOccurred.emit(f"网格分析失败: {e}")

        self.progressUpdated.emit(100, "网格分析", "任务完成")

    def _run_grid_slicing(self):
        """执行网格切图"""
        try:
            from grid_detection_system.core.grid_slicer import batch_slice_grid_images
            from pathlib import Path

            input_dir = self.current_params.get('input_dir')
            output_dir = self.current_params.get('output_dir')
            grid_size = self.current_params.get('grid_size', 9)
            output_format = self.current_params.get('output_format', 'png')
            file_pattern = self.current_params.get('file_pattern', '*.png')
            batch_mode = self.current_params.get('batch_mode', True)
            auto_correct = self.current_params.get('auto_correct', True)

            if not input_dir or not output_dir:
                self.errorOccurred.emit("切图参数不完整：缺少输入或输出目录")
                return

            input_path = Path(input_dir)
            output_path = Path(output_dir)

            if not input_path.exists():
                self.errorOccurred.emit(f"输入目录不存在: {input_dir}")
                return

            self.progressUpdated.emit(10, "网格切图", "初始化切图器...")

            if auto_correct:
                self.progressUpdated.emit(15, "网格切图", "启用自动扶正模式")
            else:
                self.progressUpdated.emit(15, "网格切图", "跳过扶正，直接切图")

            if batch_mode:
                # 批量处理模式
                self.progressUpdated.emit(20, "网格切图", f"批量处理目录: {input_path.name}")

                # 执行批量切图
                result = batch_slice_grid_images(
                    input_dir=str(input_path),
                    output_dir=str(output_path),
                    grid_size=grid_size,
                    output_format=output_format,
                    file_pattern=file_pattern,
                    auto_correct=auto_correct
                )

                if result and 'error' not in result:
                    self.progressUpdated.emit(90, "网格切图", "生成处理报告...")

                    # 准备结果摘要
                    summary = {
                        'task_type': 'grid_slicing',
                        'result_type': 'batch_success',
                        'stats': result,
                        'output_dir': str(output_path)
                    }

                    self.progressUpdated.emit(100, "网格切图", "批量处理完成")
                    self.resultReady.emit(summary, f"批量切图完成: {result['processed_images']}/{result['total_images']} 张图像")
                else:
                    error_msg = result.get('error', '批量切图失败') if result else '批量切图失败'
                    self.errorOccurred.emit(error_msg)
                    return
            else:
                # 单文件模式（虽然GUI主要使用批量模式）
                self.errorOccurred.emit("GUI模式仅支持批量切图处理")
                return

        except Exception as e:
            self.errorOccurred.emit(f"网格切图失败: {e}")

    def _run_slice_workflow(self):
        """执行切片工作流"""
        try:
            from grid_detection_system.core.slice_workflow_manager import execute_slice_workflow
            from pathlib import Path

            # 检查是否有扶正后的图像
            corrected_image = self.current_params.get('corrected_image')
            if corrected_image is None and self.last_corrected_image is not None:
                corrected_image = self.last_corrected_image

            if corrected_image is None:
                self.errorOccurred.emit("切片工作流需要扶正后的图像，请先执行网格扶正")
                return

            # 获取工作流参数
            output_dir = self.current_params.get('output_dir')
            if not output_dir:
                self.errorOccurred.emit("请选择工作流输出目录")
                return

            model_path = self.current_params.get('model_path')
            confidence = self.current_params.get('detection_confidence', 0.25)
            iou = self.current_params.get('detection_iou', 0.45)
            show_labels = self.current_params.get('show_labels', True)
            mapping_metric = self.current_params.get('mapping_metric', 'count')
            mapping_threshold = self.current_params.get('mapping_threshold', 5.0)
            prefix = self.current_params.get('prefix', 'slice_workflow')

            self.progressUpdated.emit(10, "切片工作流", "初始化工作流管理器...")

            # 执行工作流
            result = execute_slice_workflow(
                corrected_image=corrected_image,
                output_dir=output_dir,
                model_path=str(model_path) if model_path else None,
                confidence=confidence,
                iou=iou,
                show_labels=show_labels,
                mapping_metric=mapping_metric,
                mapping_threshold=mapping_threshold,
                prefix=prefix
            )

            if result and result.success:
                self.progressUpdated.emit(90, "切片工作流", "工作流执行完成...")

                # 准备结果摘要
                summary = {
                    'task_type': 'slice_workflow',
                    'result_type': 'success',
                    'workflow_result': result,
                    'statistics': result.statistics,
                    'output_files': result.output_files,
                    'total_time': result.total_time
                }

                self.progressUpdated.emit(100, "切片工作流", "工作流完成")
                self.resultReady.emit(summary, f"切片工作流完成: 总缺陷数 {result.get_total_defects()}, 耗时 {result.total_time:.2f}秒")
            else:
                error_msg = result.error_message if result else "切片工作流执行失败"
                self.errorOccurred.emit(error_msg)

        except Exception as e:
            self.errorOccurred.emit(f"切片工作流执行失败: {e}")


class GridDetectionMainWindow(QMainWindow):
    """网格检测系统主窗口"""

    def __init__(self):
        super().__init__()

        # 工作线程
        self.worker = None
        self.worker_thread = None

        # 当前状态
        self.current_image_path = None
        self.current_result = None
        self.last_corrected_image = None
        self.last_correction_result = None  # 存储完整的扶正结果，包含扶正前坐标
        self.last_slice_workflow_result = None  # 存储切片工作流结果

        # 图像查看器组件
        self.original_viewer: Optional[ImageViewer] = None
        self.corrected_viewer: Optional[ImageViewer] = None
        self.filtered_viewer: Optional[ImageViewer] = None
        self.detection_viewer: Optional[ImageViewer] = None

        # 设置日志
        import logging
        self.logger = logging.getLogger("GridDetectionMainWindow")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        self.init_ui()
        self.setup_connections()
        self.apply_styles()

        # 自动加载可用模型
        self.load_available_models()

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle("网格检测系统 - Grid Detection System v1.0")

        # 16:9屏幕优化尺寸 - 调整为更合理的尺寸
        screen = QApplication.primaryScreen().geometry()
        width = min(1400, int(screen.width() * 0.8))
        height = min(787, int(width * 9 / 16))
        self.resize(width, height)
        self.setMinimumSize(1000, 600)  # 增加最小高度以确保内容完全显示

        # 设置窗口图标（如果存在）
        icon_path = current_dir / "gui" / "assets" / "logo.png"
        if icon_path.exists():
            window_icon = QIcon(str(icon_path))
            self.setWindowIcon(window_icon)
            
            # Windows特定：设置窗口图标到任务栏
            if sys.platform == "win32":
                # 尝试通过窗口属性设置任务栏图标
                try:
                    # 确保窗口图标在任务栏中显示
                    self.setProperty("windowIcon", window_icon)
                    # 设置窗口标志，确保图标显示
                    self.setWindowFlags(self.windowFlags())
                except Exception:
                    pass

        # 创建菜单栏
        self.create_menu_bar()

        # 创建状态栏
        self.create_status_bar()

        # 创建主布局 - 垂直布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # 主分割器 - 水平分割
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setHandleWidth(6)
        if hasattr(self.main_splitter, "setChildrenCollapsible"):
            self.main_splitter.setChildrenCollapsible(False)

        # 左侧控制面板 - 调整宽度比例
        control_panel = self.create_control_panel()
        self.left_scroll_area = QScrollArea()
        self.left_scroll_area.setWidget(control_panel)
        self.left_scroll_area.setWidgetResizable(True)
        self.left_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left_scroll_area.setMinimumWidth(320)
        self.left_scroll_area.setMaximumWidth(420)

        # 右侧显示区域
        display_panel = self.create_display_area()

        self.main_splitter.addWidget(self.left_scroll_area)
        self.main_splitter.addWidget(display_panel)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 3)
        left_initial = max(
            self.left_scroll_area.minimumWidth(),
            min(380, int(width * 0.3))
        )
        right_initial = max(width - left_initial, int(width * 0.7))
        self.main_splitter.setSizes([left_initial, right_initial])

        main_layout.addWidget(self.main_splitter)

        # 可视化模块已移除 - Nature 可视化停靠窗口已删除

        # 尝试恢复上次分割器状态
        try:
            settings = QSettings()
            state = settings.value('ui/main_splitter')
            if state:
                self.main_splitter.restoreState(state)
        except Exception:
            pass

    def create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件")

        open_action = QAction("打开图像", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        save_action = QAction("保存结果", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_result)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 工具菜单
        tools_menu = menubar.addMenu("工具")

        reset_action = QAction("重置界面", self)
        reset_action.triggered.connect(self.reset_interface)
        tools_menu.addAction(reset_action)
        
        # 可视化模块已移除 - Nature 可视化菜单项已删除

        # 帮助菜单
        help_menu = menubar.addMenu("帮助")

        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    # 可视化模块已移除 - create_nature_dock, toggle_nature_visualization, on_nature_chart_generated 方法已删除

    def create_status_bar(self):
        """创建状态栏"""
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("就绪")

    def create_control_panel(self):
        """创建左侧控制面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        self.file_panel = FileControlPanel()
        layout.addWidget(self.file_panel)

        self.processing_panel = UnifiedProcessingPanel()
        layout.addWidget(self.processing_panel)

        controls_separator = QFrame()
        controls_separator.setFrameShape(QFrame.Shape.HLine)
        controls_separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(controls_separator)

        self.progress_panel = ProgressPanel()
        self.progress_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.progress_panel)

        self.results_panel = ResultsPanel()
        self.results_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.results_panel.result_log.setMinimumHeight(180)
        layout.addWidget(self.results_panel)

        layout.addStretch()
        return panel

    def create_display_area(self):
        """创建右侧显示区域"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        self.main_tab_widget = QTabWidget()
        self.main_tab_widget.setDocumentMode(True)
        self.main_tab_widget.setTabsClosable(False)

        tab_bar = self.main_tab_widget.tabBar()
        if tab_bar is not None:
            tab_bar.setExpanding(True)

        def create_tab(title: str, viewer_attr: str) -> None:
            tab = QWidget()
            tab_layout = QVBoxLayout(tab)

            # 调整边距与间距，确保工具栏完整显示且与标签栏保持合理距离
            tab_layout.setContentsMargins(8, 10, 8, 8)
            tab_layout.setSpacing(4)

            viewer = ImageViewer()
            setattr(self, viewer_attr, viewer)

            toolbar = self.create_image_toolbar(viewer)
            tab_layout.addWidget(toolbar)

            tab_layout.addWidget(viewer, stretch=1)

            self.main_tab_widget.addTab(tab, title)

        create_tab("原图", "original_viewer")
        create_tab("扶正", "corrected_viewer")
        create_tab("过滤", "filtered_viewer")
        create_tab("切片缺陷检测结果", "detection_viewer")

        # 可视化模块已移除 - 可视化标签页已删除

        layout.addWidget(self.main_tab_widget, stretch=1)

        self.image_viewer = ImageTabViewer()
        if self.original_viewer:
            self.image_viewer.original_viewer = self.original_viewer
        if self.corrected_viewer:
            self.image_viewer.corrected_viewer = self.corrected_viewer
        if self.filtered_viewer:
            self.image_viewer.filtered_viewer = self.filtered_viewer
        if self.detection_viewer:
            setattr(self.image_viewer, "detection_viewer", self.detection_viewer)
        self.image_viewer.tab_widget = self.main_tab_widget

        return panel

    def create_image_toolbar(self, viewer):
        """为图像查看器创建工具栏"""
        toolbar = QToolBar()
        toolbar.setObjectName("imageToolbar")
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setIconSize(QSize(18, 18))
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setAllowedAreas(Qt.ToolBarArea.NoToolBarArea)
        toolbar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        def add_action(text: str, slot, icon_role=None):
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

    def create_action_bar(self):
        """创建图像操作条"""
        bar = QFrame()
        bar.setObjectName("actionBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.action_fit_btn = QPushButton("适应窗口")
        self.action_fit_btn.clicked.connect(self.fit_to_windows)
        layout.addWidget(self.action_fit_btn)

        self.action_reset_btn = QPushButton("重置视图")
        self.action_reset_btn.clicked.connect(self.reset_views)
        layout.addWidget(self.action_reset_btn)

        # 显示当前标签页信息
        self.current_tab_label = QLabel("当前页面: 原图")
        self.current_tab_label.setObjectName("subtitleLabel")
        layout.addWidget(self.current_tab_label)

        layout.addStretch()

        self.action_analyze_btn = QPushButton("分析网格")
        self.action_analyze_btn.setObjectName('primaryButton')
        self.action_analyze_btn.setEnabled(False)
        self.action_analyze_btn.clicked.connect(self.analyze_grid)
        layout.addWidget(self.action_analyze_btn)

        return bar

    def on_tab_changed(self, index):
        """标签页切换事件"""
        # 工具栏已移除，此方法保留以防其他地方需要
        pass

    def fit_to_windows(self):
        """适应窗口"""
        current_index = self.main_tab_widget.currentIndex()
        if current_index == 0 and self.original_viewer:
            self.original_viewer.fit_to_window()
        elif current_index == 1 and self.corrected_viewer:
            self.corrected_viewer.fit_to_window()
        elif current_index == 2 and self.filtered_viewer:
            self.filtered_viewer.fit_to_window()

    def reset_views(self):
        """重置视图"""
        if self.original_viewer:
            self.original_viewer.reset_view()
        if self.corrected_viewer:
            self.corrected_viewer.reset_view()
        if self.filtered_viewer:
            self.filtered_viewer.reset_view()

    def setup_connections(self):
        """设置信号连接"""
        # 文件面板连接
        self.file_panel.fileSelected.connect(self.load_image)

        # 统一处理面板连接
        self.processing_panel.correctionRequested.connect(self.start_correction)
        self.processing_panel.filterRequested.connect(self.start_filtering)
        self.processing_panel.completeWorkflowRequested.connect(self.start_complete_workflow)
        self.processing_panel.gridSlicingRequested.connect(self.start_grid_slicing)
        self.processing_panel.sliceWorkflowRequested.connect(self.start_slice_workflow)

        # 可视化模块已移除 - visualization_panel 连接已删除

        # 标签页切换监听
        if hasattr(self, 'main_tab_widget'):
            self.main_tab_widget.currentChanged.connect(self.on_tab_changed)

    def apply_styles(self):
        """应用样式"""
        stylesheet = GridStyleManager.get_main_stylesheet()
        app = QApplication.instance()
        if app and isinstance(app, QApplication):
            if stylesheet and hasattr(app, 'styleSheet') and app.styleSheet() != stylesheet:
                app.setStyleSheet(stylesheet)
        elif stylesheet:
            self.setStyleSheet(stylesheet)

    def load_image(self, image_path):
        """加载图像"""
        if not os.path.exists(image_path):
            QMessageBox.warning(self, "警告", "图像文件不存在")
            return

        success = self.original_viewer and self.original_viewer.set_image(image_path)
        if success and self.original_viewer:
            self.current_image_path = image_path
            self.status_bar.showMessage(f"已加载: {Path(image_path).name}")
            self.results_panel.add_result(f"加载图像: {Path(image_path).name}")

            # 重置切片工作流状态
            self.last_slice_workflow_result = None
            if self.detection_viewer:
                self.detection_viewer.show_placeholder()

            # 自动切换到原图标签页
            if hasattr(self, 'main_tab_widget'):
                self.main_tab_widget.setCurrentIndex(0)

            # 启用功能面板
            self.processing_panel.set_enabled(True)
        else:
            QMessageBox.critical(self, "错误", "无法加载图像文件")

    def start_correction(self, params):
        """开始网格扶正"""
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先选择图像文件")
            return

        self.start_task("correction", params)

    def start_filtering(self, params):
        """开始网格过滤"""
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先选择图像文件")
            return

        if self.last_corrected_image is None:
            QMessageBox.information(
                self,
                "提示",
                "请先执行网格扶正或完整工作流以获得扶正后的图像，再进行单独过滤。"
            )
            return

        params = dict(params)
        params['corrected_image'] = self.last_corrected_image
        params['filename'] = Path(self.current_image_path).name
        self.start_task("filtering", params)

    def start_complete_workflow(self, params):
        """开始完整工作流"""
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先选择图像文件")
            return

        # 添加文件名信息到参数中
        import os
        params['filename'] = os.path.basename(self.current_image_path)
        self.start_task("complete_workflow", params)

    def analyze_grid(self):
        """分析网格"""
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先选择图像文件")
            return

        self.start_task("analysis", {})

    def start_grid_slicing(self, params):
        """开始网格切图"""
        # 切图不需要当前图像路径，直接使用目录参数
        self.start_task("grid_slicing", params)

    def start_slice_workflow(self, params):
        """开始切片工作流"""
        # 检查是否有扶正后的图像
        if self.last_corrected_image is None:
            QMessageBox.information(
                self,
                "提示",
                "请先执行网格扶正，再运行切片缺陷检测工作流。"
            )
            return

        # 添加扶正后的图像到参数中
        params = dict(params)
        params['corrected_image'] = self.last_corrected_image

        self.start_task("slice_workflow", params)

    def start_task(self, task_type, params):
        """启动任务"""
        # 安全检查线程状态
        try:
            if self.worker_thread and self.worker_thread.isRunning():
                QMessageBox.information(self, "提示", "有任务正在运行，请等待完成")
                return
        except RuntimeError:
            # 线程对象已被删除，重置引用
            self.worker_thread = None
            self.worker = None

        # 创建工作线程
        self.worker_thread = QThread()
        self.worker = GridDetectionWorker()
        self.worker.moveToThread(self.worker_thread)

        # 连接信号
        self.worker.progressUpdated.connect(self.progress_panel.update_progress)
        self.worker.resultReady.connect(self.handle_result)
        self.worker.errorOccurred.connect(self.handle_error)
        self.worker.finished.connect(self.task_finished)
        self.worker_thread.started.connect(self.worker.run)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)

        # 设置任务参数
        self.worker.set_task(task_type, self.current_image_path, params)

        # 禁用控件
        self.set_ui_enabled(False)

        # 启动线程
        self.worker_thread.start()

    def handle_result(self, result, message):
        """处理结果"""
        if result is not None:
            # 检查是否是完整工作流的分步结果
            if isinstance(result, dict) and 'step' in result:
                step = result['step']
                image = result.get('image')

                if step == 'correction':
                    # 扶正步骤完成，显示到扶正预览窗口
                    self.last_corrected_image = image
                    # 存储完整的扶正结果，包含扶正前坐标信息
                    if isinstance(result, dict) and 'result_info' in result:
                        self.last_correction_result = result['result_info']
                    if self.corrected_viewer:
                        self.corrected_viewer.set_image(image)
                    # 自动切换到扶正结果标签页
                    if hasattr(self, 'main_tab_widget'):
                        self.main_tab_widget.setCurrentIndex(1)

                    # 启用切片工作流按钮
                    self.processing_panel.set_corrected_image_ready(True)
                elif step == 'filtering':
                    self._on_filtered_image_ready(image)
                elif step == 'final':
                    self._on_filtered_image_ready(image)
            elif isinstance(result, dict) and 'analysis_report' in result:
                # 网格分析结果
                report = result['analysis_report']
                self.results_panel.add_result("=== 网格分析报告 ===")
                self.results_panel.add_result(report)
            elif isinstance(result, dict) and result.get('task_type') == 'grid_slicing':
                # 网格切图结果
                self._handle_slicing_result(result)
            elif isinstance(result, dict) and result.get('task_type') == 'slice_workflow':
                # 切片工作流结果
                self._handle_slice_workflow_result(result)
            else:
                self._on_filtered_image_ready(result)

        self.results_panel.add_result(message)
        self.status_bar.showMessage(message)

    def _on_filtered_image_ready(self, image) -> None:
        """在过滤结果就绪时更新显示与检测状态"""
        if image is None:
            self.processing_panel.set_detection_ready(False)
            self.processing_panel.set_detection_export_enabled(False)
            return

        self.current_result = image
        if self.filtered_viewer:
            self.filtered_viewer.set_image(image)

        if hasattr(self, 'main_tab_widget'):
            self.main_tab_widget.setCurrentIndex(2)

        # 新的过滤结果会使之前的切片工作流结果失效
        self.last_slice_workflow_result = None
        if self.detection_viewer:
            self.detection_viewer.show_placeholder()

    def _handle_slicing_result(self, result: dict) -> None:
        """处理网格切图结果"""
        if result.get('result_type') == 'batch_success':
            stats = result.get('stats', {})
            output_dir = result.get('output_dir', '')

            # 添加详细结果到日志
            self.results_panel.add_result("=== 网格切图结果 ===")
            self.results_panel.add_result(f"处理图像: {stats.get('processed_images', 0)}/{stats.get('total_images', 0)}")
            self.results_panel.add_result(f"总格子数: {stats.get('total_cells', 0)}")
            self.results_panel.add_result(f"成功切分: {stats.get('successful_slices', 0)}")
            self.results_panel.add_result(f"失败切分: {stats.get('failed_slices', 0)}")
            self.results_panel.add_result(f"成功率: {stats.get('overall_success_rate', 0):.2%}")
            self.results_panel.add_result(f"输出目录: {output_dir}")

            # 启用查看结果按钮
            self.processing_panel.set_slice_results_available(True)

            # 显示成功消息
            success_message = (
                f"网格切图完成！\n\n"
                f"处理图像: {stats.get('processed_images', 0)}/{stats.get('total_images', 0)}\n"
                f"成功切分: {stats.get('successful_slices', 0)} 个格子\n"
                f"输出目录: {output_dir}\n\n"
                f"点击\"查看切图结果\"按钮可打开输出目录。"
            )
            QMessageBox.information(self, "切图完成", success_message)
        else:
            # 切图失败
            error_msg = "网格切图失败"
            self.results_panel.add_result(f"错误: {error_msg}")
            self.processing_panel.set_slice_results_available(False)

    def _handle_slice_workflow_result(self, result: dict) -> None:
        """处理切片工作流结果"""
        if result.get('result_type') == 'success':
            workflow_result = result.get('workflow_result')
            statistics = result.get('statistics', {})
            output_files = result.get('output_files', {})
            total_time = result.get('total_time', 0)

            # 添加详细结果到日志
            self.results_panel.add_result("=== 切片缺陷检测工作流结果 ===")

            # 切分统计
            slicing_stats = statistics.get('slicing_statistics', {})
            self.results_panel.add_result(f"网格切分: 成功率 {slicing_stats.get('success_rate', 0):.2%}")

            # 检测统计
            detection_stats = statistics.get('detection_statistics', {})
            performance_stats = statistics.get('performance_metrics', {})
            self.results_panel.add_result(f"缺陷检测: 检测到 {performance_stats.get('total_defects', 0)} 个缺陷")
            self.results_panel.add_result(f"检测成功率: {detection_stats.get('detection_success_rate', 0):.2%}")

            # 缺陷类别
            defect_classes = performance_stats.get('defect_classes', {})
            if defect_classes:
                self.results_panel.add_result("缺陷类别分布:")
                for class_name, count in defect_classes.items():
                    self.results_panel.add_result(f"  - {class_name}: {count} 个")

            # 性能统计
            self.results_panel.add_result(f"总耗时: {total_time:.2f} 秒")
            self.results_panel.add_result(f"平均处理时间: {detection_stats.get('average_processing_time', 0):.3f} 秒/切片")

            # 输出文件信息
            self.results_panel.add_result("输出文件:")
            for file_type, file_path in output_files.items():
                if file_path and Path(file_path).exists():
                    self.results_panel.add_result(f"  - {file_type}: {Path(file_path).name}")

            # 启用查看结果按钮
            self.processing_panel.set_workflow_results_available(True)

            # 显示成功消息
            success_message = (
                f"切片缺陷检测工作流完成！\n\n"
                f"网格切分成功率: {slicing_stats.get('success_rate', 0):.2%}\n"
                f"检测到缺陷: {performance_stats.get('total_defects', 0)} 个\n"
                f"总耗时: {total_time:.2f} 秒\n"
                f"输出目录: {output_files.get('detection_dir', 'Unknown')}\n\n"
                f"点击\"查看工作流结果\"按钮可打开输出目录。\n"
                f"已生成CSV报告和热力图文件。"
            )
            QMessageBox.information(self, "工作流完成", success_message)

            # 显示拼接后的图像
            if (workflow_result and workflow_result.detection_result and
                workflow_result.detection_result.combined_overlay.size > 0):
                self.last_slice_workflow_result = workflow_result
                if self.detection_viewer:
                    self.detection_viewer.set_image(workflow_result.detection_result.combined_overlay)
                    # 切换到切片缺陷检测结果标签页
                    if hasattr(self, 'main_tab_widget'):
                        self.main_tab_widget.setCurrentIndex(3)
        else:
            # 工作流失败
            error_msg = "切片工作流失败"
            self.results_panel.add_result(f"错误: {error_msg}")
            self.processing_panel.set_workflow_results_available(False)

    
    def handle_error(self, error_message):
        """处理错误"""
        QMessageBox.critical(self, "错误", error_message)
        self.results_panel.add_result(f"错误: {error_message}")
        self.status_bar.showMessage("处理失败")

    def task_finished(self):
        """任务完成"""
        self.set_ui_enabled(True)
        if self.worker_thread:
            self.worker_thread.quit()
            self.worker_thread.wait()
            self.worker_thread = None
            self.worker = None

    def set_ui_enabled(self, enabled):
        """设置UI启用状态"""
        self.processing_panel.set_enabled(enabled)

    def open_image(self):
        """打开图像"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图像文件",
            "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.tiff);;所有文件 (*)"
        )

        if file_path:
            self.file_panel.file_path_edit.setText(file_path)
            self.load_image(file_path)

    def save_result(self):
        """保存结果"""
        if self.current_result is None:
            QMessageBox.information(self, "提示", "没有结果可保存")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存结果图像",
            "result.png",
            "PNG图像 (*.png);;JPEG图像 (*.jpg);;所有文件 (*)"
        )

        if file_path:
            try:
                from grid_detection_system.utils.cv_unicode_io import imwrite_unicode
                success = imwrite_unicode(file_path, self.current_result)
                if success:
                    QMessageBox.information(self, "成功", f"结果已保存到: {file_path}")
                    self.results_panel.add_result(f"保存结果: {Path(file_path).name}")
                else:
                    QMessageBox.critical(self, "错误", "保存失败")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {e}")

    def reset_interface(self):
        """重置界面"""
        # 重置所有图像查看器
        if self.original_viewer:
            self.original_viewer.show_placeholder()
        if self.corrected_viewer:
            self.corrected_viewer.show_placeholder()
        if self.filtered_viewer:
            self.filtered_viewer.show_placeholder()
        if self.detection_viewer:
            self.detection_viewer.show_placeholder()

        # 重置进度和结果
        self.progress_panel.reset_progress()
        self.results_panel.clear_results()

        # 重置状态
        self.current_image_path = None
        self.current_result = None
        self.last_corrected_image = None
        self.last_correction_result = None
        self.last_slice_workflow_result = None
        self.file_panel.file_path_edit.clear()

        # 重置标签页
        if hasattr(self, 'main_tab_widget'):
            self.main_tab_widget.setCurrentIndex(0)

        self.status_bar.showMessage("界面已重置")

    def show_about(self):
        """显示关于信息"""
        QMessageBox.about(
            self,
            "关于网格检测系统",
            """
<h3>网格检测系统 v1.0</h3>
<p>专业的网格图像处理和分析系统</p>
<p><b>功能特点:</b></p>
<ul>
<li>网格图像扶正</li>
<li>网格内容过滤</li>
<li>网格线分析</li>
</ul>
<p><b>技术架构:</b> 模块化设计，参考MOS2 v2.0架构</p>
<p>Copyright © 2024 Grid Detection Team</p>
            """
        )

    def load_available_models(self):
        """自动加载可用的检测模型"""
        try:
            from grid_detection_system.core.model_manager import model_manager

            # 获取可用模型列表
            available_models = model_manager.get_available_models()

            if available_models:
                self.logger.info(f"找到 {len(available_models)} 个可用模型")
                # 加载到控制面板
                self.processing_panel.load_available_models(available_models)
            else:
                self.logger.warning("未找到可用的检测模型")
                self.processing_panel.load_available_models([])

        except Exception as e:
            self.logger.error(f"加载模型列表失败: {e}")
            self.processing_panel.load_available_models([])

    # 可视化模块已移除 - start_visualization_generation 方法已删除

    def _save_ui_state(self):
        """保存界面状态（分割器等）"""
        try:
            settings = QSettings()
            if hasattr(self, 'main_splitter'):
                settings.setValue('ui/main_splitter', self.main_splitter.saveState())
        except Exception:
            pass

    def closeEvent(self, event):
        """关闭事件"""
        # 安全检查线程状态
        thread_running = False
        try:
            thread_running = self.worker_thread and self.worker_thread.isRunning()
        except RuntimeError:
            # 线程对象已被删除
            self.worker_thread = None
            self.worker = None
            thread_running = False

        if thread_running:
            reply = QMessageBox.question(
                self,
                "确认退出",
                "有任务正在运行，确定要退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.Yes:
                try:
                    if self.worker_thread:
                        self.worker_thread.terminate()
                        self.worker_thread.wait()
                except RuntimeError:
                    pass  # 线程已被删除
                self._save_ui_state()
                event.accept()
            else:
                event.ignore()
        else:
            self._save_ui_state()
            event.accept()