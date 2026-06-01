@echo off
title 网格检测系统 GUI 启动器
echo ====================================================
echo       网格检测系统 - Grid Detection System
echo ====================================================
echo.

cd /d "%~dp0"

echo 检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo 错误: 未找到Python，请确保已安装Python并添加到PATH
    pause
    exit /b 1
)

echo.
echo 启动GUI界面...
python gui_app.py

if errorlevel 1 (
    echo.
    echo 启动失败，可能需要安装依赖:
    echo pip install PySide6 opencv-python numpy matplotlib
    pause
)

exit /b 0