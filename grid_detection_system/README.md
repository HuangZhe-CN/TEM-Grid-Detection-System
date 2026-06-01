# 网格识别与校正系统 (Grid Detection & Correction System)

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6-green.svg)](https://www.qt.io/qt-for-python)
[![OpenCV](https://img.shields.io/badge/CV-OpenCV-orange.svg)](https://opencv.org/)
[![YOLOv8](https://img.shields.io/badge/AI-YOLOv8-red.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status: Production Ready](https://img.shields.io/badge/status-production%20ready-brightgreen.svg)]()

## 🎯 项目概述

网格识别与校正系统是一个专业的电镜网格图像处理和缺陷检测系统，提供**网格扶正**、**网格过滤**和**智能缺陷检测**功能，配备现代化图形界面和完整的报告导出能力。

### 核心特性

- ✅ **精确网格扶正** - 自动检测网格角度并扶正到目标角度(默认45°)
- ✅ **智能网格过滤** - 去除白色网格线干扰，保留样品信息
- ✅ **YOLOv8缺陷检测** - 基于深度学习的多类别缺陷检测
- ✅ **现代化GUI** - PySide6界面，实时预览，图像缩放平移
- ✅ **完整工作流** - 一键完成扶正→过滤→检测全流程
- ✅ **报告导出** - CSV/TXT格式，网格级缺陷统计
- ✅ **双语言支持** - 完整的中英文界面切换
- ✅ **模块化设计** - 可扩展的组件架构

---

## 📁 项目结构

```
grid_detection_system/
├── 📂 core/                         # 核心算法模块
│   ├── grid_corrector.py           # 网格扶正算法
│   ├── grid_analyzer.py            # 网格线分析
│   ├── grid_filter.py              # 网格过滤
│   ├── offset_tuner.py             # 偏移微调
│   └── membrane_extractor.py       # 膜标记提取
├── 📂 gui/                          # GUI界面模块
│   ├── main_window.py              # 主窗口
│   ├── parameter_panel.py          # 参数面板
│   ├── image_viewer.py             # 图像查看器
│   └── result_panel.py             # 结果面板
├── 📂 utils/                        # 工具模块
│   ├── cv_unicode_io.py            # Unicode文件I/O工具
│   ├── image_helpers.py            # 图像处理辅助函数
│   └── logger.py                   # 日志工具
├── 📂 config/                       # 配置文件
│   ├── settings.py                 # 系统设置
│   └── params.json                 # 参数配置文件
├── 📂 data/                         # 数据目录
│   ├── input/                      # 输入图像
│   ├── output/                     # 输出结果
│   └── temp/                       # 临时文件
├── 📂 tests/                        # 测试模块
│   ├── test_grid_corrector.py
│   ├── test_grid_analyzer.py
│   └── test_grid_filter.py
├── 📄 main.py                       # 主程序入口
├── 📄 gui_app.py                    # GUI应用程序
├── 📄 cmd_interface.py              # 命令行接口
├── 📄 requirements.txt              # 依赖列表
├── 📄 run_gui.bat                   # Windows 启动脚本
├── 📄 run_gui.sh                    # Linux/Mac 启动脚本
└── 📄 README.md                     # 项目说明
```

---

## 🚀 快速开始

### 环境要求

- **Python**: 3.9 - 3.11 (推荐 3.10)
- **操作系统**: Windows 10/11, macOS 10.15+, Linux (Ubuntu 20.04+)
- **内存**: 最低 8GB RAM (推荐 16GB)
- **显卡**: 支持 CUDA 的 NVIDIA GPU (可选,用于加速检测)

### 安装步骤

#### 1. 克隆或下载项目

```bash
cd grid_detection_system
```

#### 2. 创建虚拟环境 (推荐)

```bash
# 创建虚拟环境
python -m venv venv_grid_detection

# 激活虚拟环境
# Windows:
venv_grid_detection\Scripts\activate
# Linux/Mac:
source venv_grid_detection/bin/activate
```

#### 3. 安装依赖

```bash
pip install -r requirements.txt
```

#### 4. 准备模型文件 (可选)

将 YOLOv8 缺陷检测模型文件放置在 `models/` 目录:

```
models/
└── best.pt          # YOLOv8 训练好的模型
```

> **注意**: 如果没有模型文件，缺陷检测功能将不可用，但其他功能正常工作。

---

## 🖥️ 启动系统

### GUI 模式 (推荐)

#### Windows

```bash
# 方式1: 双击运行
run_gui.bat

# 方式2: 命令行
python gui_app.py
```

#### Linux/Mac

```bash
# 方式1: 运行脚本
chmod +x run_gui.sh
./run_gui.sh

# 方式2: 命令行
python3 gui_app.py
```

**GUI功能特点:**

- 现代化界面设计，参考MOS2 v2.0风格
- 支持拖拽加载图像文件
- 实时参数调节和预览
- 图像对比显示（原图vs结果）
- 多线程处理，界面不卡顿
- 进度显示和结果记录
- 支持图像缩放、拖拽查看

### 命令行模式

```bash
# 查看帮助
python cmd_interface.py --help

# 网格扶正
python cmd_interface.py correct --input input.png --output corrected.png

# 网格过滤
python cmd_interface.py filter --input corrected.png --output filtered.png

# 完整工作流
python cmd_interface.py workflow --input input.png --output-dir ./results
```

### 主要功能

1. **图像加载**: 支持PNG, JPG, TIFF格式，拖拽加载
2. **参数调整**: 实时调整检测参数
3. **结果预览**: 即时显示处理结果，支持对比显示
4. **批量处理**: 支持多图像批量分析
5. **结果导出**: 保存图像和统计数据

### 界面说明

- **左侧面板**: 参数设置和控制
- **中央区域**: 图像显示和预览，支持缩放拖拽
- **右侧面板**: 结果统计和输出
- **底部状态栏**: 处理进度和系统信息

---

## 📚 主要功能

### 1. 网格扶正 (Grid Correction)

**功能**: 自动检测网格线角度偏差，精确扶正到目标角度

**特点**:
- 自动检测网格线角度
- 支持自定义目标角度 (默认 45°)
- 可调节角度容差 (默认 0.5°)
- 高质量图像旋转，保持边界完整

**使用示例**:

```python
from grid_detection_system.core.grid_corrector import GridCrossCorrector

corrector = GridCrossCorrector(target_angle_deg=45.0)
result = corrector.process_single_image("input.png")

if result['success']:
    corrected_image = result['corrected_image']
    angle = result['detected_angle']
    print(f"检测角度: {angle:.2f}°")
```

### 2. 网格过滤 (Grid Filtering)

**功能**: 智能识别并去除白色网格线，保留样品信息

**特点**:
- 检测白色网格线
- 移除网格线干扰
- 支持指定网格单元过滤
- 保留样品内容完整性

**使用示例**:

```python
from grid_detection_system.core.grid_filter import process_corrected_image

# 处理扶正后的图像
filtered = process_corrected_image(
    corrected_image,
    grid_cells_to_filter="A1,B2,C3",  # 可选
    image_name="sample.png"
)
```

### 3. 缺陷检测 (Defect Detection)

**功能**: 基于 YOLOv8 的智能缺陷检测，提供网格级统计

**特点**:
- 多类别缺陷识别
- 网格单元定位
- 可视化检测结果
- CSV/TXT 报告导出
- 可调节置信度和 IOU 阈值

**使用示例**:

```python
from grid_detection_system.core.defect_detector import GridDefectDetector

detector = GridDefectDetector(model_path="models/best.pt")
detector.set_thresholds(confidence=0.25, iou=0.45)

report = detector.detect(filtered_image)
print(f"检测到 {len(report.detections)} 个缺陷")
print(f"耗时: {report.inference_time:.2f}s")

# 导出报告
report.export_to_csv("defects.csv")
report.export_to_txt("report.txt")
```

### 4. 完整工作流

**功能**: 一键完成扶正→过滤→检测全流程

**操作步骤**:
1. 加载原始图像
2. 点击"完整工作流"按钮
3. 系统自动执行扶正和过滤
4. (可选) 运行缺陷检测
5. 导出结果和报告

---

## 📊 输出格式

### CSV 格式 (网格缺陷统计)

网格级缺陷统计，每行代表一个网格单元:

```csv
Grid,Center_X,Center_Y,hole,ice_contamination,thick_ice,total
A1,145,145,2,0,1,3
B2,435,145,0,1,0,1
C3,725,145,1,0,0,1
...
```

**字段说明**:
- `Grid`: 网格单元名称 (如: A1, B2)
- `Center_X`, `Center_Y`: 网格中心坐标
- 缺陷类别列: 各类缺陷的数量
- `total`: 该网格的总缺陷数

### TXT 格式 (详细报告)

包含检测摘要、类别统计和网格分布的完整报告:

```
================================================================================
网格缺陷检测报告
================================================================================
检测时间: 2025-10-01 14:30:00
推理耗时: 0.45 秒
图像尺寸: 2048 x 2048

--------------------------------------------------------------------------------
缺陷统计摘要
--------------------------------------------------------------------------------
检测到的缺陷总数: 15

各类别缺陷统计:
  - hole (孔洞): 8
  - ice_contamination (冰污染): 5
  - thick_ice (厚冰): 2

--------------------------------------------------------------------------------
网格缺陷分布
--------------------------------------------------------------------------------
Grid A1 (中心: 145, 145) - 3 个缺陷:
  - hole: 2
  - thick_ice: 1
...
```

---

## 📈 使用示例

### 1. 基础图像处理

```python
import cv2
from grid_detection_system.core import grid_filter, grid_corrector

# 加载图像
image = cv2.imread('sample.png', 0)

# 检测网格
grid_params = grid_filter.detect_grid(image)
print(f"检测到网格角度: {grid_params['angle']:.2f}°")

# 校正网格
corrected = grid_corrector.correct_grid(image, grid_params)

# 保存结果
cv2.imwrite('corrected.png', corrected)
```

### 2. 完整可视化工作流

```python
from grid_detection_system.visualization import VisualizationSystem

# 创建可视化系统
vis_system = VisualizationSystem(
    output_dir="output/figures",
    theme="nature",
    language="zh"
)

# 生成所有图表
results = vis_system.generate_all_figures(languages=["zh", "en"])

# 显示结果
for lang, filepaths in results.items():
    print(f"{lang.upper()} 图表已生成:")
    for filepath in filepaths:
        print(f"  - {filepath}")
```

---

## 🔧 技术栈

### 核心依赖

| 库名称 | 版本 | 用途 |
|--------|------|------|
| **PySide6** | ≥6.5.0 | Qt6 图形界面框架 |
| **OpenCV** | ≥4.8.0 | 图像处理 |
| **NumPy** | ≥1.24.0 | 数值计算 |
| **Ultralytics** | ≥8.0.0 | YOLOv8 缺陷检测 |
| **PyTorch** | ≥2.0.0 | 深度学习后端 |
| **Pillow** | ≥10.0.0 | 图像读写 |

### 可选依赖

| 库名称 | 用途 |
|--------|------|
| **Matplotlib** | 调试可视化 |
| **scikit-image** | 高级图像处理 |

---

## ⚙️ 配置说明

### 应用配置 (`config/app_config.py`)

```python
class AppConfig:
    APP_NAME = "Grid Detection System"
    VERSION = "1.0.0"

    # 默认参数
    DEFAULT_TARGET_ANGLE = 45.0
    DEFAULT_TOLERANCE = 0.5
    DEFAULT_GRID_SIZE = 9
    DEFAULT_WHITE_THRESHOLD = 250

    # 检测参数
    DEFAULT_CONFIDENCE = 0.25
    DEFAULT_IOU = 0.45
```

### 参数配置文件 (`config/params.json`)

```json
{
  "grid_correction": {
    "target_angle_deg": 45.0,
    "tolerance_deg": 0.5
  },
  "grid_filtering": {
    "grid_size": 9,
    "white_threshold": 250,
    "membrane_threshold": 0.75
  },
  "defect_detection": {
    "confidence": 0.25,
    "iou": 0.45,
    "show_labels": true
  }
}
```

---

## 🧪 测试与验证

### 1. 单元测试

```bash
# 运行所有测试
python -m pytest tests/

# 运行特定测试
python -m pytest tests/test_grid_corrector.py

# 运行可视化测试
python -m pytest tests/test_visualization.py

# 生成覆盖率报告
python -m pytest --cov=grid_detection_system tests/
```

### 2. 功能验证

```bash
# 验证GUI功能
python verify_gui.py

# 验证核心算法
python tests/test_core.py

# 验证可视化系统
python visualization_test.py
```

---

## 🔧 故障排除

### 常见问题

#### Q1: 安装依赖时出错

```bash
# 升级pip
python -m pip install --upgrade pip

# 使用国内源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple/
```

#### Q2: GUI界面无法启动

```bash
# 检查tkinter安装
python -c "import tkinter; print('tkinter可用')"

# 在某些Linux系统上需要安装
sudo apt-get install python3-tk
```

#### Q3: 中文显示乱码

```python
# 检查系统字体
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
```

#### Q4: 内存不足错误

**A**:
- 减小输入图像尺寸
- 关闭其他占用内存的程序
- 使用 CPU 模式 (不使用 CUDA)

#### Q5: 检测速度慢

**A**:
- 安装 CUDA 版本的 PyTorch (需要 NVIDIA GPU)
- 降低图像分辨率
- 提高置信度阈值减少检测数量

#### Q6: 如何自定义缺陷类别

**A**: 需要重新训练 YOLOv8 模型，包含新的缺陷类别。训练完成后替换 `models/best.pt`。

#### Q7: GUI 界面显示异常

**A**:
- 确保安装了 PySide6: `pip install PySide6`
- 检查系统 DPI 缩放设置
- 尝试运行: `python gui_app.py --no-scaling`

---

## 📖 API 文档

### GridCrossCorrector

**功能**: 网格扶正器

```python
class GridCrossCorrector:
    def __init__(self, target_angle_deg=45.0, tolerance_deg=0.5):
        """
        初始化网格扶正器

        Args:
            target_angle_deg: 目标角度 (默认: 45.0°)
            tolerance_deg: 角度容差 (默认: 0.5°)
        """

    def process_single_image(self, image_path: str) -> dict:
        """
        处理单张图像

        Args:
            image_path: 图像路径

        Returns:
            dict: {
                'success': bool,
                'corrected_image': np.ndarray,
                'detected_angle': float,
                'rotation_angle': float
            }
        """
```

### GridDefectDetector

**功能**: 缺陷检测器

```python
class GridDefectDetector:
    def __init__(self, model_path: str):
        """
        初始化缺陷检测器

        Args:
            model_path: YOLOv8 模型路径
        """

    def set_thresholds(self, confidence: float, iou: float):
        """设置检测阈值"""

    def detect(self, image: np.ndarray) -> DetectionReport:
        """
        执行缺陷检测

        Args:
            image: 输入图像

        Returns:
            DetectionReport: 检测报告对象
        """
```

### DetectionReport

**功能**: 检测报告

```python
class DetectionReport:
    detections: List[Detection]           # 所有检测结果
    per_class_counts: Dict[str, int]      # 类别统计
    grid_defect_map: Dict[str, List]      # 网格-缺陷映射
    overlay_image: np.ndarray             # 标注图像
    inference_time: float                 # 推理时间

    def export_to_csv(self, path: Path) -> bool:
        """导出CSV格式报告"""

    def export_to_txt(self, path: Path) -> bool:
        """导出TXT格式报告"""

    def generate_grid_defect_log(self) -> str:
        """生成网格缺陷日志"""
```

---

## 🤝 贡献指南

我们欢迎任何形式的贡献！

### 开发环境设置

```bash
# 克隆项目
git clone <repository-url>
cd grid_detection_system

# 安装开发依赖
pip install -r requirements-dev.txt

# 安装pre-commit hooks
pre-commit install
```

### 代码规范

- **编码**: UTF-8
- **命名**:
  - 类名: PascalCase (如: `GridDetector`)
  - 函数/变量: snake_case (如: `detect_grid`)
  - 常量: UPPER_CASE (如: `MAX_SIZE`)
- **文档**: 所有公共函数/类需要 docstring
- **类型提示**: 推荐使用 typing 模块

### 提交规范

```bash
# 功能: feat: 添加新功能
git commit -m "feat: 添加批量处理功能"

# 修复: fix: 修复bug
git commit -m "fix: 修复图像路径中文问题"

# 文档: docs: 更新文档
git commit -m "docs: 更新API文档"

# 优化: perf: 性能优化
git commit -m "perf: 优化检测速度"
```

---

## 📄 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。

Copyright © 2025 Grid Detection Team
All Rights Reserved

---

## 🙏 致谢

本项目参考了以下开源项目：

- **Ultralytics YOLOv8**: 目标检测框架
- **OpenCV**: 计算机视觉库
- **Qt/PySide6**: 跨平台 GUI 框架
- **MOS2 v2.0**: 界面设计风格参考

---

## 📞 联系方式

- **项目主页**: [GitHub Repository]
- **问题反馈**: [GitHub Issues]
- **技术支持**: [Email]

---

**最后更新**: 2025-10-12
**文档版本**: v1.0.0
**状态**: ✅ 生产就绪