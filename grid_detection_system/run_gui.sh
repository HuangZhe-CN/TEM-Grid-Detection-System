#!/bin/bash

echo "===================================================="
echo "     网格检测系统 - Grid Detection System"
echo "===================================================="
echo

cd "$(dirname "$0")"

echo "检查Python环境..."
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到Python3，请确保已安装Python3"
    exit 1
fi

echo
echo "启动GUI界面..."
python3 gui_app.py

if [ $? -ne 0 ]; then
    echo
    echo "启动失败，可能需要安装依赖:"
    echo "pip3 install PySide6 opencv-python numpy matplotlib"
    echo "按回车键退出..."
    read
fi

exit 0