#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
网格检测系统 - 主入口
提供命令行接口和批量处理功能
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

# 添加项目路径到sys.path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def setup_logging(log_level: str = 'INFO') -> None:
    """设置日志配置"""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def check_dependencies() -> bool:
    """检查必要依赖"""
    missing_deps = []

    required_packages = [
        ('cv2', 'OpenCV'),
        ('numpy', '数值计算'),
        ('matplotlib', '图像显示'),
        ('pathlib', '路径处理')
    ]

    for package, desc in required_packages:
        try:
            __import__(package)
            print(f"[OK] {package} - {desc}")
        except ImportError:
            missing_deps.append(package)
            print(f"[MISSING] {package} - {desc}")

    if missing_deps:
        print(f"\n缺少必需依赖: {', '.join(missing_deps)}")
        print("安装命令: pip install opencv-python numpy matplotlib")
        return False

    print("依赖检查通过")
    return True

def process_grid_correction(input_path: Path, output_path: Optional[Path] = None) -> bool:
    """网格扶正处理"""
    try:
        from core.grid_corrector import GridCrossCorrector
        from utils.cv_unicode_io import imread_unicode, imwrite_unicode

        corrector = GridCrossCorrector()
        image = imread_unicode(str(input_path))

        if image is None:
            print(f"无法读取图像: {input_path}")
            return False

        result_dict = corrector.process_single_image(str(input_path))

        if output_path is None:
            output_path = input_path.parent / f"corrected_{input_path.name}"

        # Extract the corrected image from the result dictionary
        if result_dict.get('success') and 'corrected_image' in result_dict:
            corrected_image = result_dict['corrected_image']
            success = imwrite_unicode(str(output_path), corrected_image)
        else:
            print(f"网格扶正失败: {result_dict.get('error', '未知错误')}")
            return False
        if success:
            print(f"网格扶正完成: {output_path}")
            return True
        else:
            print(f"保存失败: {output_path}")
            return False

    except Exception as e:
        print(f"网格扶正处理失败: {e}")
        return False

def process_grid_analysis(input_path: Path) -> bool:
    """网格分析处理"""
    try:
        from core.grid_analyzer import analyze_grid_line_width

        print(f"分析网格图像: {input_path}")
        analyze_grid_line_width(str(input_path))
        return True

    except Exception as e:
        print(f"网格分析处理失败: {e}")
        return False

def process_grid_filtering(input_dir: Path, output_dir: Optional[Path] = None) -> bool:
    """网格过滤处理"""
    try:
        from core.grid_filter import process_image, list_membrane_images

        if output_dir is None:
            output_dir = input_dir.parent / "grid_filter_imgs"

        output_dir.mkdir(exist_ok=True)

        # 获取所有图像文件
        image_files = list_membrane_images(input_dir)
        if not image_files:
            print(f"在 {input_dir} 中未找到图像文件")
            return False

        print(f"找到 {len(image_files)} 张图片待处理")

        success_count = 0
        for image_path in image_files:
            try:
                result_path = process_image(image_path, output_dir)
                if result_path:
                    print(f"[SUCCESS] 成功处理: {result_path.name}")
                    success_count += 1
                else:
                    print(f"[FAILED] 处理失败: {image_path.name}")
            except Exception as e:
                print(f"[ERROR] 处理图片 {image_path.name} 时出错: {e}")

        print(f"网格过滤完成，成功处理 {success_count}/{len(image_files)} 张图片")
        print(f"结果保存到: {output_dir}")
        return success_count > 0

    except Exception as e:
        print(f"网格过滤处理失败: {e}")
        return False

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='网格检测系统')
    parser.add_argument('--mode', choices=['correct', 'analyze', 'filter'],
                       required=True, help='处理模式: correct(扶正), analyze(分析), filter(过滤)')
    parser.add_argument('--input', type=str, required=True, help='输入路径')
    parser.add_argument('--output', type=str, help='输出路径')
    parser.add_argument('--log-level', default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='日志级别')

    args = parser.parse_args()

    # 设置日志
    setup_logging(args.log_level)

    # 检查依赖
    if not check_dependencies():
        sys.exit(1)

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None

    print(f"开始执行 {args.mode} 模式...")

    success = False

    if args.mode == 'correct':
        if not input_path.exists():
            print(f"输入文件不存在: {input_path}")
            sys.exit(1)
        success = process_grid_correction(input_path, output_path)

    elif args.mode == 'analyze':
        if not input_path.exists():
            print(f"输入文件不存在: {input_path}")
            sys.exit(1)
        success = process_grid_analysis(input_path)

    elif args.mode == 'filter':
        if not input_path.exists():
            print(f"输入目录不存在: {input_path}")
            sys.exit(1)
        if not input_path.is_dir():
            print(f"输入路径不是目录: {input_path}")
            sys.exit(1)
        success = process_grid_filtering(input_path, output_path)

    if success:
        print("处理完成！")
        sys.exit(0)
    else:
        print("处理失败！")
        sys.exit(1)

if __name__ == '__main__':
    main()