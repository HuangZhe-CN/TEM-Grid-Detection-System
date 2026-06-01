#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
命令行接口
提供网格检测系统的命令行访问功能
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

from .core.grid_corrector import GridCrossCorrector
from .core.grid_filter import process_single_image, analyze_membrane_content
from .core.grid_analyzer import analyze_grid_line_width
from .core.offset_tuner import analyze_precise_grid_boundaries
from .core.grid_slicer import slice_grid_image, batch_slice_grid_images
from .utils.cv_unicode_io import imread_unicode
from .config.app_config import AppConfig

def create_parser():
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description='网格检测系统命令行工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  %(prog)s correct input.png -o corrected.png
  %(prog)s filter input.png -t 0.75 -s 9
  %(prog)s analyze input.png
  %(prog)s tune input.png
  %(prog)s slice input.png -o sliced_output/                    # 自动扶正后切图
  %(prog)s slice images/ --batch -o sliced_output/             # 批量扶正后切图
  %(prog)s slice corrected_image.png -o sliced_output/ --no-correct  # 直接切图(已扶正图像)
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='可用命令')

    # 网格扶正命令
    correct_parser = subparsers.add_parser('correct', help='网格扶正')
    correct_parser.add_argument('input', type=str, help='输入图像路径')
    correct_parser.add_argument('-o', '--output', type=str, help='输出图像路径')
    correct_parser.add_argument('--show-debug', action='store_true', help='显示调试信息')

    # 网格过滤命令
    filter_parser = subparsers.add_parser('filter', help='网格过滤')
    filter_parser.add_argument('input', type=str, help='输入图像路径')
    filter_parser.add_argument('-o', '--output', type=str, help='输出图像路径')
    filter_parser.add_argument('-t', '--threshold', type=float, default=0.75, help='膜区域阈值')
    filter_parser.add_argument('-s', '--size', type=int, default=9, help='网格大小')
    filter_parser.add_argument('-w', '--white-threshold', type=int, default=250, help='白色阈值')

    # 网格分析命令
    analyze_parser = subparsers.add_parser('analyze', help='网格分析')
    analyze_parser.add_argument('input', type=str, help='输入图像路径')
    analyze_parser.add_argument('--line-width', action='store_true', help='分析线宽')
    analyze_parser.add_argument('--membrane', action='store_true', help='分析膜内容')

    # 偏移调优命令
    tune_parser = subparsers.add_parser('tune', help='偏移调优')
    tune_parser.add_argument('input', type=str, help='输入图像路径')

    # 网格切图命令
    slice_parser = subparsers.add_parser('slice', help='网格切图')
    slice_parser.add_argument('input', type=str, help='输入图像路径或目录')
    slice_parser.add_argument('-o', '--output', type=str, required=True, help='输出目录路径')
    slice_parser.add_argument('-s', '--size', type=int, default=9, help='网格尺寸 (默认9)')
    slice_parser.add_argument('-f', '--format', type=str, default='png',
                            choices=['png', 'jpg', 'jpeg'], help='输出格式 (默认png)')
    slice_parser.add_argument('-p', '--pattern', type=str, default='*.png', help='批量处理文件模式 (默认*.png)')
    slice_parser.add_argument('--batch', action='store_true', help='批量处理模式')
    slice_parser.add_argument('--no-correct', action='store_true', help='跳过自动扶正工序 (默认启用扶正)')

    return parser

def cmd_correct(args):
    """执行网格扶正"""
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 输入文件不存在: {input_path}")
        return 1

    print(f"正在扶正图像: {input_path}")

    try:
        corrector = GridCrossCorrector()
        result = corrector.process_single_image(str(input_path))

        if result is None or 'corrected_image' not in result:
            print("错误: 网格扶正失败")
            return 1

        # 保存结果
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = input_path.parent / f"{input_path.stem}_corrected{input_path.suffix}"

        import cv2
        corrected_image = result['corrected_image']
        cv2.imwrite(str(output_path), corrected_image)
        print(f"扶正结果已保存: {output_path}")

        return 0

    except Exception as e:
        print(f"错误: {e}")
        return 1

def cmd_filter(args):
    """执行网格过滤"""
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 输入文件不存在: {input_path}")
        return 1

    print(f"正在过滤图像: {input_path}")

    try:
        result = process_single_image(
            str(input_path),
            membrane_threshold=args.threshold,
            grid_size=args.size,
            white_threshold=args.white_threshold
        )

        if result is None:
            print("错误: 网格过滤失败")
            return 1

        # 保存结果
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = input_path.parent / f"{input_path.stem}_filtered{input_path.suffix}"

        import cv2
        cv2.imwrite(str(output_path), result)
        print(f"过滤结果已保存: {output_path}")

        return 0

    except Exception as e:
        print(f"错误: {e}")
        return 1

def cmd_analyze(args):
    """执行网格分析"""
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 输入文件不存在: {input_path}")
        return 1

    print(f"正在分析图像: {input_path}")

    try:
        if args.line_width:
            result = analyze_grid_line_width(str(input_path))
            print(f"网格线宽分析结果: {result}")

        if args.membrane:
            # 加载图像并分析膜内容
            try:
                image = imread_unicode(str(input_path))
                if image is not None:
                    # 分析整个图像的平均膜含量
                    membrane_result = analyze_membrane_content(image)
                    print(f"膜内容分析结果: {membrane_result:.4f}")
                else:
                    print("错误: 无法加载图像")
                    return 1
            except Exception as e:
                print(f"膜内容分析失败: {e}")
                return 1

        if not args.line_width and not args.membrane:
            # 默认执行所有分析
            line_width = analyze_grid_line_width(str(input_path))
            print(f"网格线宽: {line_width}")

            # 膜内容分析
            try:
                image = imread_unicode(str(input_path))
                if image is not None:
                    membrane = analyze_membrane_content(image)
                    print(f"膜内容比例: {membrane:.4f}")
                else:
                    print("警告: 无法加载图像进行膜内容分析")
            except Exception as e:
                print(f"膜内容分析失败: {e}")

        return 0

    except Exception as e:
        print(f"错误: {e}")
        return 1

def cmd_tune(args):
    """执行偏移调优"""
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 输入文件不存在: {input_path}")
        return 1

    print(f"正在调优偏移: {input_path}")

    try:
        result = analyze_precise_grid_boundaries(str(input_path))
        if result:
            upper_offset, lower_offset = result
            print(f"建议上偏移: {upper_offset} 像素")
            print(f"建议下偏移: {lower_offset} 像素")

        return 0

    except Exception as e:
        print(f"错误: {e}")
        return 1

def cmd_slice(args):
    """执行网格切图"""
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        print(f"错误: 输入路径不存在: {input_path}")
        return 1

    # 确定是否启用扶正
    auto_correct = not args.no_correct
    print(f"开始网格切图: {input_path} -> {output_path}")
    print(f"自动扶正: {'启用' if auto_correct else '禁用'}")

    try:
        if args.batch or input_path.is_dir():
            # 批量处理模式
            if not input_path.is_dir():
                print(f"批量处理模式需要输入目录: {input_path}")
                return 1

            print(f"批量处理目录: {input_path}")
            print(f"文件模式: {args.pattern}")
            print(f"输出目录: {output_path}")

            result = batch_slice_grid_images(
                input_dir=str(input_path),
                output_dir=str(output_path),
                grid_size=args.size,
                output_format=args.format,
                file_pattern=args.pattern,
                auto_correct=auto_correct
            )

            if result and 'error' not in result:
                print(f"\n批量处理完成:")
                print(f"  处理图像: {result['processed_images']}/{result['total_images']}")
                print(f"  总格子数: {result['total_cells']}")
                print(f"  成功切分: {result['successful_slices']}")
                print(f"  失败切分: {result['failed_slices']}")
                print(f"  成功率: {result['overall_success_rate']:.2%}")
                return 0
            else:
                print(f"批量处理失败: {result.get('error', '未知错误')}")
                return 1

        else:
            # 单文件处理模式
            if not input_path.is_file():
                print(f"单文件模式需要输入文件: {input_path}")
                return 1

            print(f"处理单个图像: {input_path}")

            result = slice_grid_image(
                image_path=str(input_path),
                output_dir=str(output_path),
                grid_size=args.size,
                output_format=args.format,
                auto_correct=auto_correct
            )

            if result:
                print(f"\n图像处理完成:")
                print(f"  图像名: {result['image_name']}")
                print(f"  扶正状态: {'已扶正' if result.get('was_corrected', False) else '未扶正'}")
                print(f"  总格子数: {result['total_cells']}")
                print(f"  成功切分: {result['successful_slices']}")
                print(f"  失败切分: {result['failed_slices']}")
                print(f"  成功率: {result['success_rate']:.2%}")
                print(f"  输出目录: {result['output_dir']}")
                return 0
            else:
                print("图像处理失败")
                return 1

    except Exception as e:
        print(f"切图处理错误: {e}")
        return 1

def main():
    """主函数"""
    parser = create_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    # 执行对应的命令
    command_map = {
        'correct': cmd_correct,
        'filter': cmd_filter,
        'analyze': cmd_analyze,
        'tune': cmd_tune,
        'slice': cmd_slice
    }

    if args.command in command_map:
        return command_map[args.command](args)
    else:
        print(f"未知命令: {args.command}")
        return 1

if __name__ == '__main__':
    sys.exit(main())