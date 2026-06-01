#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
控制面板组件
包含各种功能的控制界面
"""

from datetime import datetime

from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import (QIcon, QPixmap, QPainter, QColor, QFont, QPen)
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
                              QLabel, QDoubleSpinBox, QSpinBox, QCheckBox, QComboBox,
                              QPushButton, QGroupBox, QFrame, QProgressBar, QPlainTextEdit,
                              QLineEdit, QFileDialog, QMessageBox)


class UnifiedProcessingPanel(QWidget):
    """统一处理参数面板 - 合并扶正和过滤参数"""

    correctionRequested = Signal(dict)
    filterRequested = Signal(dict)
    completeWorkflowRequested = Signal(dict)
    gridSlicingRequested = Signal(dict)
    sliceWorkflowRequested = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._panel_enabled = True
        self._detection_ready = False
        self._corrected_image_ready = False
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)

        # 标题
        title_label = QLabel("处理参数")
        title_label.setObjectName("panelTitle")
        layout.addWidget(title_label)

        # 扶正参数组
        correction_group = QGroupBox("网格扶正参数")
        correction_layout = QFormLayout(correction_group)

        # 目标角度
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(0, 90)
        self.angle_spin.setValue(45.0)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setDecimals(1)
        correction_layout.addRow("目标角度:", self.angle_spin)

        # 容差
        self.tolerance_spin = QDoubleSpinBox()
        self.tolerance_spin.setRange(0.1, 5.0)
        self.tolerance_spin.setValue(0.5)
        self.tolerance_spin.setSuffix("°")
        self.tolerance_spin.setDecimals(1)
        correction_layout.addRow("角度容差:", self.tolerance_spin)

        layout.addWidget(correction_group)

        # 过滤参数组
        filter_group = QGroupBox("网格过滤参数")
        filter_layout = QFormLayout(filter_group)

        # 膜含量阈值
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.1, 1.0)
        self.threshold_spin.setValue(0.75)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        filter_layout.addRow("膜含量阈值:", self.threshold_spin)

        # 网格尺寸
        self.grid_size_spin = QSpinBox()
        self.grid_size_spin.setRange(3, 15)
        self.grid_size_spin.setValue(9)
        filter_layout.addRow("网格尺寸:", self.grid_size_spin)

        # 白色阈值
        self.white_threshold_spin = QSpinBox()
        self.white_threshold_spin.setRange(200, 255)
        self.white_threshold_spin.setValue(250)
        filter_layout.addRow("白色阈值:", self.white_threshold_spin)

        # 格子编号输入
        self.grid_cells_input = QLineEdit()
        self.grid_cells_input.setPlaceholderText("如: 11 14 29 (1,1) (1,4) (2,9)")
        filter_layout.addRow("筛掉格子编号:", self.grid_cells_input)

        layout.addWidget(filter_group)

        # 操作按钮组
        btn_group = QGroupBox("执行操作")
        btn_layout = QVBoxLayout(btn_group)
        btn_layout.setSpacing(8)

        # 主要操作按钮
        self.correct_btn = QPushButton("执行扶正")
        self.correct_btn.setObjectName('secondaryButton')
        self.correct_btn.clicked.connect(self.start_correction)
        btn_layout.addWidget(self.correct_btn)

        self.filter_btn = QPushButton("执行过滤")
        self.filter_btn.setObjectName('secondaryButton')
        self.filter_btn.clicked.connect(self.start_filter)
        btn_layout.addWidget(self.filter_btn)

        # 分隔线
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        btn_layout.addWidget(line)

        # 完整工作流按钮
        self.complete_workflow_btn = QPushButton("完整工作流 (推荐)")
        self.complete_workflow_btn.setObjectName('primaryButton')
        self.complete_workflow_btn.clicked.connect(self.start_complete_workflow)
        btn_layout.addWidget(self.complete_workflow_btn)

        layout.addWidget(btn_group)

        # 网格切图参数组
        slicing_group = QGroupBox("网格切图参数")
        slicing_layout = QVBoxLayout(slicing_group)

        # 切图路径选择
        slicing_path_layout = QVBoxLayout()

        # 输入目录选择
        input_dir_row = QHBoxLayout()
        self.slice_input_dir_edit = QLineEdit()
        self.slice_input_dir_edit.setPlaceholderText("选择原始图像目录（如：images）...")
        self.slice_input_dir_btn = QPushButton("选择目录")
        self.slice_input_dir_btn.clicked.connect(self.select_slice_input_dir)
        input_dir_row.addWidget(self.slice_input_dir_edit)
        input_dir_row.addWidget(self.slice_input_dir_btn)
        slicing_path_layout.addLayout(input_dir_row)

        # 输出目录选择
        output_dir_row = QHBoxLayout()
        self.slice_output_dir_edit = QLineEdit()
        self.slice_output_dir_edit.setPlaceholderText("选择切图输出目录...")
        self.slice_output_dir_edit.setReadOnly(True)
        self.slice_output_dir_btn = QPushButton("选择目录")
        self.slice_output_dir_btn.clicked.connect(self.select_slice_output_dir)
        output_dir_row.addWidget(self.slice_output_dir_edit)
        output_dir_row.addWidget(self.slice_output_dir_btn)
        slicing_path_layout.addLayout(output_dir_row)

        slicing_layout.addLayout(slicing_path_layout)

        # 切图参数设置
        slicing_form = QFormLayout()
        slicing_form.setContentsMargins(0, 0, 0, 0)

        # 网格尺寸
        self.slice_grid_size_spin = QSpinBox()
        self.slice_grid_size_spin.setRange(3, 15)
        self.slice_grid_size_spin.setValue(9)
        slicing_form.addRow("网格尺寸:", self.slice_grid_size_spin)

        # 输出格式
        self.slice_format_combo = QComboBox()
        self.slice_format_combo.addItems(["PNG", "JPG"])
        self.slice_format_combo.setCurrentIndex(0)
        slicing_form.addRow("输出格式:", self.slice_format_combo)

        # 文件模式
        self.slice_pattern_edit = QLineEdit()
        self.slice_pattern_edit.setText("*.png")
        self.slice_pattern_edit.setPlaceholderText("如: *.png, *_corrected.png")
        slicing_form.addRow("文件模式:", self.slice_pattern_edit)

        # 批量处理选项
        self.slice_batch_checkbox = QCheckBox("批量处理模式")
        self.slice_batch_checkbox.setChecked(True)
        slicing_form.addRow("", self.slice_batch_checkbox)

        # 自动扶正选项
        self.slice_auto_correct_checkbox = QCheckBox("自动扶正图像")
        self.slice_auto_correct_checkbox.setChecked(True)
        self.slice_auto_correct_checkbox.setToolTip("先自动扶正图像再进行切图；输出格式：图像名-(行,列).png")
        slicing_form.addRow("", self.slice_auto_correct_checkbox)

        slicing_layout.addLayout(slicing_form)

        # 切图操作按钮
        slicing_btn_layout = QHBoxLayout()
        slicing_btn_layout.setSpacing(6)

        self.slice_btn = QPushButton("执行网格切图")
        self.slice_btn.setObjectName('primaryButton')
        self.slice_btn.clicked.connect(self.start_grid_slicing)
        slicing_btn_layout.addWidget(self.slice_btn)

        # 查看结果按钮
        self.view_slice_results_btn = QPushButton("查看切图结果")
        self.view_slice_results_btn.setObjectName('secondaryButton')
        self.view_slice_results_btn.clicked.connect(self.view_slice_results)
        self.view_slice_results_btn.setEnabled(False)
        slicing_btn_layout.addWidget(self.view_slice_results_btn)

        slicing_layout.addLayout(slicing_btn_layout)

        layout.addWidget(slicing_group)

        # 切片缺陷检测工作流参数组
        slice_workflow_group = QGroupBox("切片缺陷检测工作流")
        slice_workflow_layout = QVBoxLayout(slice_workflow_group)
        slice_workflow_layout.setSpacing(8)

        # 工作流说明
        description_label = QLabel("完整的切图-缺陷识别-拼图工作流程：扶正后图像切分 → 缺陷检测 → 图像拼接 → CSV导出 → 映射图生成")
        description_label.setWordWrap(True)
        description_label.setStyleSheet("color: #666; font-size: 11px; margin: 5px;")
        slice_workflow_layout.addWidget(description_label)

        # 工作流参数表单
        workflow_form = QFormLayout()
        workflow_form.setContentsMargins(0, 0, 0, 0)

        # 输出目录选择
        output_dir_row = QHBoxLayout()
        self.workflow_output_dir_edit = QLineEdit()
        self.workflow_output_dir_edit.setPlaceholderText("选择工作流输出目录...")
        self.workflow_output_dir_edit.setReadOnly(True)
        self.workflow_output_dir_btn = QPushButton("选择目录")
        self.workflow_output_dir_btn.clicked.connect(self.select_workflow_output_dir)
        output_dir_row.addWidget(self.workflow_output_dir_edit)
        output_dir_row.addWidget(self.workflow_output_dir_btn)
        workflow_form.addRow("输出目录:", output_dir_row)

        # 切图参数
        self.slice_padding_spin = QSpinBox()
        self.slice_padding_spin.setRange(0, 10)
        self.slice_padding_spin.setValue(1)
        self.slice_padding_spin.setSuffix(" px")
        workflow_form.addRow("切图边距:", self.slice_padding_spin)

        # 切图输出格式
        self.slice_output_format_combo = QComboBox()
        self.slice_output_format_combo.addItems(["PNG", "JPG"])
        self.slice_output_format_combo.setCurrentIndex(0)
        workflow_form.addRow("切片格式:", self.slice_output_format_combo)

        # 检测参数（简化）
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.05, 0.99)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setDecimals(2)
        self.confidence_spin.setValue(0.25)
        workflow_form.addRow("置信度阈值:", self.confidence_spin)

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.05, 0.99)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setValue(0.45)
        workflow_form.addRow("IoU 阈值:", self.iou_spin)

        self.show_labels_checkbox = QCheckBox("显示标签文字")
        self.show_labels_checkbox.setChecked(True)
        workflow_form.addRow("描框文字:", self.show_labels_checkbox)

        # 检测模型选择
        self.workflow_model_combo = QComboBox()
        self.workflow_model_combo.addItem("默认模型", None)
        workflow_form.addRow("检测模型:", self.workflow_model_combo)

        # 合格率判定参数
        self.mapping_metric_combo = QComboBox()
        self.mapping_metric_combo.addItem("缺陷数量 (count)", "count")
        self.mapping_metric_combo.addItem("缺陷面积 (area)", "area")
        self.mapping_metric_combo.addItem("缺陷密度 (density)", "density")
        self.mapping_metric_combo.setCurrentIndex(0)
        workflow_form.addRow("判定指标:", self.mapping_metric_combo)

        # 合格阈值
        self.mapping_threshold_spin = QDoubleSpinBox()
        self.mapping_threshold_spin.setRange(0.0, 1000.0)
        self.mapping_threshold_spin.setSingleStep(0.5)
        self.mapping_threshold_spin.setDecimals(2)
        self.mapping_threshold_spin.setValue(5.0)
        workflow_form.addRow("合格阈值:", self.mapping_threshold_spin)

        slice_workflow_layout.addLayout(workflow_form)

        # 工作流操作按钮
        workflow_btn_layout = QHBoxLayout()
        workflow_btn_layout.setSpacing(6)

        self.workflow_execute_btn = QPushButton("执行切片工作流")
        self.workflow_execute_btn.setObjectName('primaryButton')
        self.workflow_execute_btn.clicked.connect(self.start_slice_workflow)
        self.workflow_execute_btn.setEnabled(False)  # 需要扶正后图像
        workflow_btn_layout.addWidget(self.workflow_execute_btn)

        # 查看结果按钮
        self.view_workflow_results_btn = QPushButton("查看工作流结果")
        self.view_workflow_results_btn.setObjectName('secondaryButton')
        self.view_workflow_results_btn.clicked.connect(self.view_workflow_results)
        self.view_workflow_results_btn.setEnabled(False)
        workflow_btn_layout.addWidget(self.view_workflow_results_btn)

        slice_workflow_layout.addLayout(workflow_btn_layout)

        layout.addWidget(slice_workflow_group)
        layout.addStretch()

    def start_correction(self):
        """开始扶正"""
        params = {
            'target_angle_deg': self.angle_spin.value(),
            'tolerance_deg': self.tolerance_spin.value()
        }
        self.correctionRequested.emit(params)

    def start_filter(self):
        """开始过滤"""
        params = {
            'membrane_threshold': self.threshold_spin.value(),
            'grid_size': self.grid_size_spin.value(),
            'white_threshold': self.white_threshold_spin.value(),
            'grid_cells_to_filter': self.grid_cells_input.text().strip()
        }
        self.filterRequested.emit(params)

    def start_complete_workflow(self):
        """开始完整工作流"""
        # 合并扶正和过滤参数
        params = {
            # 过滤参数
            'membrane_threshold': self.threshold_spin.value(),
            'grid_size': self.grid_size_spin.value(),
            'white_threshold': self.white_threshold_spin.value(),
            'grid_cells_to_filter': self.grid_cells_input.text().strip(),
            # 扶正参数
            'target_angle_deg': self.angle_spin.value(),
            'tolerance_deg': self.tolerance_spin.value()
        }
        self.completeWorkflowRequested.emit(params)

    def reset_parameters(self):
        """重置参数"""
        self.angle_spin.setValue(45.0)
        self.tolerance_spin.setValue(0.5)
        self.threshold_spin.setValue(0.75)
        self.grid_size_spin.setValue(9)
        self.white_threshold_spin.setValue(250)
        self.grid_cells_input.clear()
        self.confidence_spin.setValue(0.25)
        self.iou_spin.setValue(0.45)
        self.show_labels_checkbox.setChecked(True)

    def set_enabled(self, enabled):
        """设置面板启用状态"""
        self._panel_enabled = enabled
        self.correct_btn.setEnabled(enabled)
        self.filter_btn.setEnabled(enabled)
        self.complete_workflow_btn.setEnabled(enabled)

    def select_slice_input_dir(self):
        """选择切图输入目录"""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "选择原始图像目录"
        )

        if folder_path:
            self.slice_input_dir_edit.setText(folder_path)
            # 自动设置默认输出目录
            if not self.slice_output_dir_edit.text().strip():
                import os
                parent_dir = os.path.dirname(folder_path)
                default_output = os.path.join(parent_dir, "Slice_image_images")
                self.slice_output_dir_edit.setText(default_output)

    def select_slice_output_dir(self):
        """选择切图输出目录"""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "选择切图输出目录"
        )

        if folder_path:
            self.slice_output_dir_edit.setText(folder_path)

    def start_grid_slicing(self):
        """开始网格切图"""
        input_dir = self.slice_input_dir_edit.text().strip()
        output_dir = self.slice_output_dir_edit.text().strip()

        if not input_dir:
            QMessageBox.warning(self, "警告", "请选择输入目录")
            return

        if not output_dir:
            QMessageBox.warning(self, "警告", "请选择输出目录")
            return

        # 准备切图参数
        params = {
            'input_dir': input_dir,
            'output_dir': output_dir,
            'grid_size': self.slice_grid_size_spin.value(),
            'output_format': self.slice_format_combo.currentText().lower(),
            'file_pattern': self.slice_pattern_edit.text().strip() or "*.png",
            'batch_mode': self.slice_batch_checkbox.isChecked(),
            'auto_correct': self.slice_auto_correct_checkbox.isChecked()
        }

        # 发送切图请求信号
        self.gridSlicingRequested.emit(params)

    def view_slice_results(self):
        """查看切图结果"""
        output_dir = self.slice_output_dir_edit.text().strip()
        if output_dir:
            import os
            import subprocess
            import sys

            try:
                if sys.platform == "win32":
                    os.startfile(output_dir)
                elif sys.platform == "darwin":
                    subprocess.run(["open", output_dir])
                else:
                    subprocess.run(["xdg-open", output_dir])
            except Exception as e:
                QMessageBox.warning(self, "提示", f"无法打开目录: {e}")

    def set_slice_results_available(self, available: bool):
        """设置切图结果查看按钮状态"""
        self.view_slice_results_btn.setEnabled(available)

    def get_slicing_params(self) -> dict:
        """获取当前切图参数"""
        return {
            'input_dir': self.slice_input_dir_edit.text().strip(),
            'output_dir': self.slice_output_dir_edit.text().strip(),
            'grid_size': self.slice_grid_size_spin.value(),
            'output_format': self.slice_format_combo.currentText().lower(),
            'file_pattern': self.slice_pattern_edit.text().strip() or "*.png",
            'batch_mode': self.slice_batch_checkbox.isChecked()
        }

    def select_workflow_output_dir(self):
        """选择工作流输出目录"""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "选择切片工作流输出目录"
        )

        if folder_path:
            self.workflow_output_dir_edit.setText(folder_path)

    def start_slice_workflow(self):
        """开始切片工作流"""
        output_dir = self.workflow_output_dir_edit.text().strip()

        if not output_dir:
            QMessageBox.warning(self, "警告", "请选择工作流输出目录")
            return

        # 准备工作流参数
        params = {
            'output_dir': output_dir,
            'slicing_padding': self.slice_padding_spin.value(),
            'slicing_output_format': self.slice_output_format_combo.currentText().lower(),
            'model_path': self.workflow_model_combo.currentData(),
            'detection_confidence': self.confidence_spin.value(),
            'detection_iou': self.iou_spin.value(),
            'show_labels': self.show_labels_checkbox.isChecked(),
            'mapping_metric': self.mapping_metric_combo.currentData(),
            'mapping_threshold': self.mapping_threshold_spin.value(),
            'prefix': 'slice_workflow'
        }

        # 发送工作流请求信号
        self.sliceWorkflowRequested.emit(params)

    def view_workflow_results(self):
        """查看工作流结果"""
        output_dir = self.workflow_output_dir_edit.text().strip()
        if output_dir:
            import os
            import subprocess
            import sys

            try:
                if sys.platform == "win32":
                    os.startfile(output_dir)
                elif sys.platform == "darwin":
                    subprocess.run(["open", output_dir])
                else:
                    subprocess.run(["xdg-open", output_dir])
            except Exception as e:
                QMessageBox.warning(self, "提示", f"无法打开目录: {e}")

    def set_corrected_image_ready(self, ready: bool):
        """当扶正图像可用时启用切片工作流按钮"""
        self._corrected_image_ready = ready
        self.workflow_execute_btn.setEnabled(ready)

    def set_workflow_results_available(self, available: bool):
        """设置工作流结果查看按钮状态"""
        self.view_workflow_results_btn.setEnabled(available)

    def get_workflow_params(self) -> dict:
        """获取当前工作流参数"""
        return {
            'output_dir': self.workflow_output_dir_edit.text().strip(),
            'slicing_padding': self.slice_padding_spin.value(),
            'slicing_output_format': self.slice_output_format_combo.currentText().lower(),
            'model_path': self.workflow_model_combo.currentData(),
            'detection_confidence': self.confidence_spin.value(),
            'detection_iou': self.iou_spin.value(),
            'show_labels': self.show_labels_checkbox.isChecked(),
            'mapping_metric': self.mapping_metric_combo.currentData(),
            'mapping_threshold': self.mapping_threshold_spin.value(),
            'prefix': 'slice_workflow'
        }

    def load_available_models(self, model_list=None):
        """加载可用的检测模型"""
        import logging
        logger = logging.getLogger(__name__)

        self.workflow_model_combo.clear()
        self.workflow_model_combo.addItem("默认模型", None)

        try:
            from grid_detection_system.core.model_manager import model_manager

            # 自动获取模型列表
            if model_list is None:
                available_models = model_manager.get_available_models()
            else:
                available_models = model_list

            if available_models:
                for model_info in available_models:
                    # 确保模型信息包含必要字段
                    model_name = model_info.get('name', model_info.get('path', '').split('/')[-1].replace('.pt', '').replace('.onnx', ''))
                    model_size = model_info.get('size', 'Unknown')
                    model_path = model_info.get('path')

                    if model_path:  # 确保路径有效
                        display_name = f"{model_name} ({model_size})"
                        self.workflow_model_combo.addItem(display_name, model_path)
                        logger.info(f"加载模型: {display_name} -> {model_path}")
            else:
                logger.warning("未找到可用的检测模型")
                self.workflow_model_combo.addItem("未找到模型", None)

        except Exception as e:
            logger.error(f"加载模型列表失败: {e}")
            # 显示错误提示
            self.workflow_model_combo.addItem("模型加载失败", None)

        # 如果有多个模型，选择默认模型
        if self.workflow_model_combo.count() > 1:
            self.workflow_model_combo.setCurrentIndex(0)  # 选择"默认模型"
        elif self.workflow_model_combo.count() == 1:
            self.workflow_model_combo.setCurrentIndex(0)  # 唯一选项


class FileControlPanel(QWidget):
    """文件控制面板"""

    fileSelected = Signal(str)
    folderSelected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # 文件选择组
        file_group = QGroupBox("文件选择")
        file_layout = QVBoxLayout(file_group)

        # 单文件选择
        file_row = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("选择图像文件...")
        self.file_select_btn = QPushButton("选择文件")
        self.file_select_btn.clicked.connect(self.select_file)

        file_row.addWidget(self.file_path_edit)
        file_row.addWidget(self.file_select_btn)
        file_layout.addLayout(file_row)

        # 文件夹选择
        folder_row = QHBoxLayout()
        self.folder_path_edit = QLineEdit()
        self.folder_path_edit.setPlaceholderText("选择文件夹...")
        self.folder_select_btn = QPushButton("选择文件夹")
        self.folder_select_btn.clicked.connect(self.select_folder)

        folder_row.addWidget(self.folder_path_edit)
        folder_row.addWidget(self.folder_select_btn)
        file_layout.addLayout(folder_row)

        layout.addWidget(file_group)
        layout.addStretch()

    def select_file(self):
        """选择文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图像文件",
            "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.tiff);;所有文件 (*)"
        )

        if file_path:
            self.file_path_edit.setText(file_path)
            self.fileSelected.emit(file_path)

    def select_folder(self):
        """选择文件夹"""
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "选择文件夹"
        )

        if folder_path:
            self.folder_path_edit.setText(folder_path)
            self.folderSelected.emit(folder_path)

    def get_file_path(self):
        """获取文件路径"""
        return self.file_path_edit.text().strip()

    def get_folder_path(self):
        """获取文件夹路径"""
        return self.folder_path_edit.text().strip()


class GridCorrectionPanel(QWidget):
    """网格扶正控制面板"""

    correctionRequested = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)

        # 扶正参数组
        param_group = QGroupBox("扶正参数")
        param_layout = QFormLayout(param_group)

        # 目标角度
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(0, 90)
        self.angle_spin.setValue(45.0)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setDecimals(1)
        param_layout.addRow("目标角度:", self.angle_spin)

        # 容差
        self.tolerance_spin = QDoubleSpinBox()
        self.tolerance_spin.setRange(0.1, 5.0)
        self.tolerance_spin.setValue(0.5)
        self.tolerance_spin.setSuffix("°")
        self.tolerance_spin.setDecimals(1)
        param_layout.addRow("角度容差:", self.tolerance_spin)

        layout.addWidget(param_group)

        # 操作按钮组
        btn_group = QGroupBox("操作")
        btn_layout = QVBoxLayout(btn_group)

        self.correct_btn = QPushButton("开始扶正")
        self.correct_btn.setObjectName('primaryButton')
        self.correct_btn.clicked.connect(self.start_correction)

        self.reset_btn = QPushButton("重置参数")
        self.reset_btn.clicked.connect(self.reset_parameters)

        btn_layout.addWidget(self.correct_btn)
        btn_layout.addWidget(self.reset_btn)

        layout.addWidget(btn_group)
        layout.addStretch()

    def start_correction(self):
        """开始扶正"""
        params = {
            'target_angle_deg': self.angle_spin.value(),
            'tolerance_deg': self.tolerance_spin.value()
        }
        self.correctionRequested.emit(params)

    def reset_parameters(self):
        """重置参数"""
        self.angle_spin.setValue(45.0)
        self.tolerance_spin.setValue(0.5)

    def set_enabled(self, enabled):
        """设置面板启用状态"""
        self.correct_btn.setEnabled(enabled)


class GridFilterPanel(QWidget):
    """网格过滤控制面板"""

    filterRequested = Signal(dict)
    completeWorkflowRequested = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)

        # 过滤参数组
        param_group = QGroupBox("过滤参数")
        param_layout = QFormLayout(param_group)

        # 膜含量阈值
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.1, 1.0)
        self.threshold_spin.setValue(0.75)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setDecimals(2)
        param_layout.addRow("膜含量阈值:", self.threshold_spin)

        # 网格尺寸
        self.grid_size_spin = QSpinBox()
        self.grid_size_spin.setRange(3, 15)
        self.grid_size_spin.setValue(9)
        param_layout.addRow("网格尺寸:", self.grid_size_spin)

        # 白色阈值
        self.white_threshold_spin = QSpinBox()
        self.white_threshold_spin.setRange(200, 255)
        self.white_threshold_spin.setValue(250)
        param_layout.addRow("白色阈值:", self.white_threshold_spin)

        # 格子编号输入
        self.grid_cells_input = QLineEdit()
        self.grid_cells_input.setPlaceholderText("如: 11 14 29 (1,1) (1,4) (2,9)")
        param_layout.addRow("筛掉格子编号:", self.grid_cells_input)

        layout.addWidget(param_group)

        # 操作按钮组
        btn_group = QGroupBox("操作")
        btn_layout = QVBoxLayout(btn_group)

        self.complete_workflow_btn = QPushButton("完整工作流 (扶正+过滤)")
        self.complete_workflow_btn.setObjectName('primaryButton')
        self.complete_workflow_btn.clicked.connect(self.start_complete_workflow)

        self.filter_btn = QPushButton("单独过滤")
        self.filter_btn.clicked.connect(self.start_filter)

        self.reset_btn = QPushButton("重置参数")
        self.reset_btn.clicked.connect(self.reset_parameters)

        btn_layout.addWidget(self.complete_workflow_btn)
        btn_layout.addWidget(self.filter_btn)
        btn_layout.addWidget(self.reset_btn)

        layout.addWidget(btn_group)
        layout.addStretch()

    def start_filter(self):
        """开始过滤"""
        params = {
            'membrane_threshold': self.threshold_spin.value(),
            'grid_size': self.grid_size_spin.value(),
            'white_threshold': self.white_threshold_spin.value(),
            'grid_cells_to_filter': self.grid_cells_input.text().strip()
        }
        self.filterRequested.emit(params)

    def start_complete_workflow(self):
        """开始完整工作流"""
        # 合并扶正和过滤参数
        params = {
            # 过滤参数
            'membrane_threshold': self.threshold_spin.value(),
            'grid_size': self.grid_size_spin.value(),
            'white_threshold': self.white_threshold_spin.value(),
            'grid_cells_to_filter': self.grid_cells_input.text().strip(),
            # 扶正参数（使用默认值，可以后续从扶正面板获取）
            'target_angle_deg': 45.0,
            'tolerance_deg': 0.5
        }
        self.completeWorkflowRequested.emit(params)

    def reset_parameters(self):
        """重置参数"""
        self.threshold_spin.setValue(0.75)
        self.grid_size_spin.setValue(9)
        self.white_threshold_spin.setValue(250)
        self.grid_cells_input.clear()

    def set_enabled(self, enabled):
        """设置面板启用状态"""
        self.complete_workflow_btn.setEnabled(enabled)
        self.filter_btn.setEnabled(enabled)


class ProgressPanel(QWidget):
    """进度显示面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)

        # 进度组
        progress_group = QGroupBox("处理进度")
        progress_layout = QVBoxLayout(progress_group)

        # 当前任务标签
        self.task_label = QLabel("就绪")
        self.task_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        progress_layout.addWidget(self.task_label)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)

        # 状态标签
        self.status_label = QLabel("等待开始...")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        progress_layout.addWidget(self.status_label)

        layout.addWidget(progress_group)
        layout.addStretch()

    def update_progress(self, value, task="", status=""):
        """更新进度"""
        self.progress_bar.setValue(value)
        if task:
            self.task_label.setText(task)
        if status:
            self.status_label.setText(status)

    def reset_progress(self):
        """重置进度"""
        self.progress_bar.setValue(0)
        self.task_label.setText("就绪")
        self.status_label.setText("等待开始...")


class ResultsPanel(QWidget):
    """结果展示面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)

        # 结果组
        result_group = QGroupBox("处理结果")
        result_layout = QVBoxLayout(result_group)

        # 结果日志
        self.result_log = QPlainTextEdit()
        self.result_log.setReadOnly(True)
        self.result_log.setPlaceholderText("运行日志将在此显示...")
        result_layout.addWidget(self.result_log)

        # 操作按钮
        btn_layout = QHBoxLayout()

        self.save_btn = QPushButton("保存结果")
        self.save_btn.setObjectName('successButton')
        self.save_btn.clicked.connect(self.save_results)

        self.clear_btn = QPushButton("清除")
        self.clear_btn.clicked.connect(self.clear_results)

        btn_layout.addWidget(self.save_btn)
        btn_layout.addWidget(self.clear_btn)

        result_layout.addLayout(btn_layout)

        layout.addWidget(result_group)
        layout.addStretch()

    def add_result(self, result_text):
        """添加结果"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.result_log.appendPlainText(f"[{timestamp}] {result_text}")
        self.result_log.verticalScrollBar().setValue(self.result_log.verticalScrollBar().maximum())

    def save_results(self):
        """保存结果"""
        if not self.result_log.toPlainText().strip():
            QMessageBox.information(self, "提示", "没有结果可保存")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存结果",
            "grid_detection_results.txt",
            "文本文件 (*.txt);;所有文件 (*)"
        )

        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.result_log.toPlainText())
                QMessageBox.information(self, "成功", f"结果已保存到: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"保存失败: {e}")

    def clear_results(self):
        """清除结果"""
        self.result_log.clear()