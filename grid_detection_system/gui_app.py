#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
网格检测系统GUI启动入口
"""

import sys
import os
from pathlib import Path

# 添加项目路径到sys.path
current_dir = Path(__file__).parent
project_root = current_dir.parent  # 指向包含grid_detection_system的目录
sys.path.insert(0, str(project_root))

def check_dependencies():
    """检查GUI依赖"""
    missing_deps = []

    required_packages = [
        ('PySide6', 'Qt6界面框架'),
        ('cv2', 'OpenCV'),
        ('numpy', '数值计算'),
        ('matplotlib', '图像显示')
    ]

    print("正在检查依赖...")
    for package, desc in required_packages:
        try:
            __import__(package)
            print(f"[OK] {package} - {desc}")
        except ImportError:
            missing_deps.append(package)
            print(f"[MISSING] {package} - {desc}")

    if missing_deps:
        print(f"\n缺少必需依赖: {', '.join(missing_deps)}")
        if 'PySide6' in missing_deps:
            print("安装命令: pip install PySide6")
        if 'cv2' in missing_deps:
            print("安装命令: pip install opencv-python")
        if 'numpy' in missing_deps:
            print("安装命令: pip install numpy")
        if 'matplotlib' in missing_deps:
            print("安装命令: pip install matplotlib")
        return False

    print("依赖检查通过\n")
    return True

def main():
    """主函数"""
    print("=" * 60)
    print("      网格检测系统 - Grid Detection System v1.0")
    print("=" * 60)

    # Windows特定：在应用程序启动前设置任务栏图标
    if sys.platform == "win32":
        try:
            import ctypes
            # 尽早设置应用程序用户模型ID
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('GridDetectionTeam.GridDetectionSystem.1.0')
        except Exception:
            pass

    # 检查依赖
    if not check_dependencies():
        print("请安装缺失的依赖后重新运行")
        input("按回车键退出...")
        return 1

    try:
        # 导入Qt模块
        from PySide6.QtWidgets import QApplication
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QIcon
        from gui.main_window import GridDetectionMainWindow
        from gui.style_manager import GridStyleManager

        print("正在启动GUI界面...")

        # 创建Qt应用程序
        # 注意：PySide6已默认启用高DPI支持，无需手动设置
        app = QApplication(sys.argv)

        # 设置应用程序属性
        app.setApplicationName("Grid Detection System")
        app.setApplicationVersion("1.0.0")
        app.setOrganizationName("Grid Detection Team")
        
        # 设置应用程序图标
        icon_path = current_dir / "gui" / "assets" / "logo.png"
        if icon_path.exists():
            app_icon = QIcon(str(icon_path))
            app.setWindowIcon(app_icon)
            
            # Windows特定设置：确保任务栏图标正确显示
            if sys.platform == "win32":
                # 设置应用程序ID，使Windows能正确识别应用程序
                try:
                    import ctypes
                    # 设置应用程序用户模型ID
                    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('GridDetectionTeam.GridDetectionSystem.1.0')
                    
                    # 额外的Windows任务栏图标设置
                    from ctypes import wintypes
                    import os
                    
                    # 创建ICO格式的临时文件（如果需要的话）
                    icon_file = str(icon_path)
                    
                    # 尝试设置进程图标
                    try:
                        # 获取当前进程句柄
                        kernel32 = ctypes.windll.kernel32
                        user32 = ctypes.windll.user32
                        
                        # 这些API调用有助于确保任务栏显示正确图标
                        hInstance = kernel32.GetModuleHandleW(None)
                        
                    except Exception:
                        pass
                        
                except Exception:
                    pass  # 如果设置失败，不影响程序运行

        # 应用与 MOS₂ v2.0 一致的主题
        GridStyleManager.apply_application_theme(app)

        # 创建并显示主窗口
        window = GridDetectionMainWindow()
        
        # 确保窗口图标设置在显示之前
        if icon_path.exists():
            window_icon = QIcon(str(icon_path))
            window.setWindowIcon(window_icon)
            # 再次设置应用程序图标，确保任务栏显示
            app.setWindowIcon(window_icon)
        
        window.show()

        # Windows特定：窗口显示后的额外设置
        if sys.platform == "win32":
            try:
                # 强制刷新任务栏图标
                window.activateWindow()
                window.raise_()
            except Exception:
                pass

        print("GUI界面启动成功！")
        print("=" * 60)

        # 运行应用程序
        return app.exec()

    except ImportError as e:
        print(f"\n导入模块失败: {e}")
        print("\n解决方案:")
        print("1. 确保已安装PySide6: pip install PySide6")
        print("2. 确保已安装OpenCV: pip install opencv-python")
        print("3. 确保已安装NumPy: pip install numpy")
        print("4. 检查Python环境是否正确")
        input("按回车键退出...")
        return 1

    except Exception as e:
        print(f"\n启动失败: {e}")
        print("请检查系统环境和依赖安装")
        input("按回车键退出...")
        return 1

if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n用户中断，程序退出")
        sys.exit(0)