#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
缺陷分布映射可视化模块

基于CSV缺陷检测结果生成：
1. 缺陷分布散点图 (Defect Scatter Mapping)
2. 网格合格率评判图 (Pass/Fail Grid Mapping)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

logger = logging.getLogger(__name__)

# Nature期刊风格配置
mpl.rcParams['font.family'] = 'Arial'
mpl.rcParams['font.size'] = 8
mpl.rcParams['axes.linewidth'] = 0.5
mpl.rcParams['xtick.major.width'] = 0.5
mpl.rcParams['ytick.major.width'] = 0.5
mpl.rcParams['xtick.major.size'] = 2
mpl.rcParams['ytick.major.size'] = 2
mpl.rcParams['legend.frameon'] = False
mpl.rcParams['legend.fontsize'] = 7
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False


@dataclass
class MappingConfig:
    """映射图配置"""
    # 合格率判定
    metric: str = "count"  # "count", "area", "density"
    threshold: float = 5.0  # 阈值
    
    # 显示配置
    grid_size: int = 9
    dpi: int = 300
    
    # 散点图配置
    scatter_alpha: float = 0.75
    scatter_jitter: float = 0.35
    min_point_size: float = 0.5
    max_point_size: float = 5.0
    
    # 颜色配置 - 科学配色方案（色盲友好）
    colors_palette: Optional[List[str]] = None
    
    def __post_init__(self):
        if self.colors_palette is None:
            self.colors_palette = [
                '#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2',
                '#D55E00', '#CC79A7', '#999999', '#7570B3', '#E7298A'
            ]


class MappingVisualizer:
    """缺陷分布映射可视化器"""

    def __init__(self, config: Optional[MappingConfig] = None):
        """
        初始化映射可视化器

        Args:
            config: 映射图配置
        """
        self.config = config or MappingConfig()
        logger.info("缺陷分布映射可视化器初始化完成")

    def load_csv_data(self, csv_path: Path) -> pd.DataFrame:
        """
        加载CSV数据

        Args:
            csv_path: CSV文件路径

        Returns:
            数据框
        """
        try:
            # 尝试UTF-8编码
            df = pd.read_csv(csv_path, encoding='utf-8')
        except Exception:
            try:
                # 回退到GBK编码
                df = pd.read_csv(csv_path, encoding='gbk')
            except Exception:
                # 最后尝试UTF-8-SIG
                df = pd.read_csv(csv_path, encoding='utf-8-sig')
        
        logger.info(f"成功加载CSV数据: {len(df)} 条记录")
        return df

    def get_all_defects(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, str, str, str, str]:
        """
        获取所有缺陷记录（不聚合），用于绘制散点图

        Args:
            df: 原始数据框

        Returns:
            (处理后的数据框, 行列名, 列列名, 类别列名, 面积列名)
        """
        cols = df.columns
        row_col = '行号' if '行号' in cols else 'row'
        col_col = '列号' if '列号' in cols else 'col'
        cat_col = '缺陷类别' if '缺陷类别' in cols else 'category'
        area_col = '缺陷面积' if '缺陷面积' in cols else 'area'

        df = df.copy()
        df[row_col] = pd.to_numeric(df[row_col], errors='coerce')
        df[col_col] = pd.to_numeric(df[col_col], errors='coerce')
        df[area_col] = pd.to_numeric(df[area_col], errors='coerce').fillna(0)

        # 过滤有效数据
        df = df[(df[row_col] >= 1) & (df[row_col] <= 9) &
                (df[col_col] >= 1) & (df[col_col] <= 9) &
                (df[area_col] > 0)].copy()

        logger.info(f"有效缺陷记录: {len(df)} 条")
        return df, row_col, col_col, cat_col, area_col

    def plot_defect_scatter(self, csv_path: Path, output_path: Path) -> bool:
        """
        绘制缺陷分布散点图

        Args:
            csv_path: CSV文件路径
            output_path: 输出路径

        Returns:
            成功返回True
        """
        try:
            logger.info("开始绘制缺陷分布散点图...")
            
            # 加载数据
            df_raw = self.load_csv_data(csv_path)
            df, row_col, col_col, cat_col, area_col = self.get_all_defects(df_raw)
            
            if len(df) == 0:
                logger.warning("没有有效的缺陷数据")
                return False

            nrows, ncols = self.config.grid_size, self.config.grid_size
            
            # 获取缺陷类别和配色
            categories = sorted(df[cat_col].unique())
            colors_palette = self.config.colors_palette or [
                '#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2',
                '#D55E00', '#CC79A7', '#999999', '#7570B3', '#E7298A'
            ]
            color_map = {cat: colors_palette[i % len(colors_palette)] 
                        for i, cat in enumerate(categories)}

            # 创建图形
            fig, ax = plt.subplots(figsize=(6.5, 6.0), dpi=self.config.dpi)

            # 设置网格
            ax.set_xlim(0.5, ncols + 0.5)
            ax.set_ylim(0.5, nrows + 0.5)
            ax.set_xticks(np.arange(1, ncols + 1))
            ax.set_yticks(np.arange(1, nrows + 1))
            ax.set_xticklabels([str(i) for i in range(1, ncols + 1)])
            ax.set_yticklabels([str(i) for i in range(1, nrows + 1)])
            ax.grid(which='both', color='#E0E0E0', linestyle='-', linewidth=0.3, zorder=0)
            ax.invert_yaxis()

            # 绘制网格边框
            for i in range(1, ncols + 1):
                for j in range(1, nrows + 1):
                    rect = Rectangle((i - 0.5, j - 0.5), 1, 1, fill=False,
                                    edgecolor='#CCCCCC', linewidth=0.3)
                    ax.add_patch(rect)

            # 计算缺陷面积范围用于尺寸映射
            areas = df[area_col].values
            log_areas = np.log10(np.clip(np.array(areas), 1, None))
            min_log = log_areas.min()
            max_log = log_areas.max()
            if max_log == min_log:
                max_log = min_log + 1

            # 按网格分组，为同一格内的点随机抖动避免重叠
            np.random.seed(42)
            for (r, c), sub_df in df.groupby([row_col, col_col]):
                r = int(r)
                c = int(c)
                n = len(sub_df)
                # 在单元格内均匀随机分布（抖动范围±0.35）
                jitter_x = np.random.uniform(-self.config.scatter_jitter, 
                                            self.config.scatter_jitter, n)
                jitter_y = np.random.uniform(-self.config.scatter_jitter, 
                                            self.config.scatter_jitter, n)

                for i, (idx, row) in enumerate(sub_df.iterrows()):
                    cat = row[cat_col]
                    area = max(1.0, float(row[area_col]))
                    log_a = np.log10(area)
                    # 归一化到 [0,1]
                    norm_size = (log_a - min_log) / (max_log - min_log)
                    # 映射到极小点尺寸
                    size_pt = self.config.min_point_size + norm_size * (
                        self.config.max_point_size - self.config.min_point_size)

                    px = c + jitter_x[i]
                    py = r + jitter_y[i]
                    ax.scatter(px, py, s=size_pt, color=color_map.get(cat, '#000000'),
                             alpha=self.config.scatter_alpha, edgecolors='none', 
                             linewidths=0, zorder=10)

            # 图例
            legend_elements = [Line2D([0], [0], marker='o', color='w', label=cat,
                                     markerfacecolor=color_map[cat], markersize=4,
                                     markeredgewidth=0) for cat in categories]
            ax.legend(handles=legend_elements, title='Defect Type',
                     loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)

            ax.set_xlabel('Column', fontsize=8)
            ax.set_ylabel('Row', fontsize=8)
            ax.set_title(f'Defect Mapping ({self.config.grid_size}x{self.config.grid_size} Grid)', 
                        fontsize=9, pad=8)

            plt.tight_layout()
            
            # 确保输出目录存在
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=self.config.dpi, bbox_inches='tight', 
                       facecolor='white')
            plt.close()
            
            logger.info(f"缺陷分布散点图保存成功: {output_path}")
            logger.info(f"总缺陷数: {len(df)}")
            return True

        except Exception as e:
            logger.error(f"绘制缺陷分布散点图失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    def aggregate_cells(self, df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, str, str]:
        """
        按网格聚合：计算每个(行,列)的总缺陷面积、网格面积、密度和缺陷计数

        Args:
            df_raw: 原始数据框

        Returns:
            (聚合后的数据框, 行列名, 列列名)
        """
        cols = df_raw.columns
        row_col = '行号' if '行号' in cols else 'row'
        col_col = '列号' if '列号' in cols else 'col'
        area_col = '缺陷面积' if '缺陷面积' in cols else 'area'
        grid_area_col = '网格面积' if '网格面积' in cols else 'grid_area'

        df = df_raw.copy()
        df[row_col] = pd.to_numeric(df[row_col], errors='coerce')
        df[col_col] = pd.to_numeric(df[col_col], errors='coerce')
        df[area_col] = pd.to_numeric(df[area_col], errors='coerce').fillna(0)
        
        if grid_area_col in df.columns:
            df[grid_area_col] = pd.to_numeric(df[grid_area_col], errors='coerce')
        else:
            # 若无网格面积，使用1以防除零
            df[grid_area_col] = 1.0

        grouped = df.groupby([row_col, col_col], as_index=False).agg(
            total_area=(area_col, 'sum'),
            grid_area=(grid_area_col, 'first'),
            count=(area_col, 'count')
        )
        
        # 计算密度
        grouped['density'] = grouped['total_area'] / grouped['grid_area'].replace({0: np.nan})
        
        logger.info(f"网格聚合完成: {len(grouped)} 个网格")
        return grouped, row_col, col_col

    def plot_passfail_grid(self, csv_path: Path, output_path: Path) -> bool:
        """
        绘制合格/不合格网格图

        Args:
            csv_path: CSV文件路径
            output_path: 输出路径

        Returns:
            成功返回True
        """
        try:
            logger.info("开始绘制合格率评判图...")
            
            # 加载数据
            df_raw = self.load_csv_data(csv_path)
            grouped, row_col, col_col = self.aggregate_cells(df_raw)
            
            nrows, ncols = self.config.grid_size, self.config.grid_size
            
            # 选择评判指标
            metric_map = {
                'count': 'count',
                'area': 'total_area',
                'density': 'density'
            }
            metric_col = metric_map.get(self.config.metric, 'count')
            
            # 构建二维数组，默认为NaN
            grid_vals = np.full((nrows, ncols), np.nan)
            for _, row in grouped.iterrows():
                r = int(row[row_col])
                c = int(row[col_col])
                if 1 <= r <= nrows and 1 <= c <= ncols:
                    grid_vals[r - 1, c - 1] = row.get(metric_col, np.nan)

            # 判定合格（True）或不合格（False）
            # 使用阈值模式：metric <= threshold 为合格（数值越小越好）
            pass_mask = grid_vals <= self.config.threshold

            # 创建图形
            fig, ax = plt.subplots(figsize=(6.5, 6.0), dpi=self.config.dpi)
            ax.set_xlim(0, ncols)
            ax.set_ylim(0, nrows)
            ax.invert_yaxis()
            ax.set_xticks(np.arange(0.5, ncols + 0.5))
            ax.set_yticks(np.arange(0.5, nrows + 0.5))
            ax.set_xticklabels([str(i) for i in range(1, ncols + 1)])
            ax.set_yticklabels([str(i) for i in range(1, nrows + 1)])
            ax.grid(False)

            # 绘制每个单元格背景色
            pass_count = 0
            fail_count = 0
            for i in range(nrows):
                for j in range(ncols):
                    val = grid_vals[i, j]
                    if np.isnan(val):
                        face = '#FFFFFF'  # 白色表示无数据
                    else:
                        if pass_mask[i, j]:
                            face = '#66c2a5'  # 绿色表示合格
                            pass_count += 1
                        else:
                            face = '#C00000'  # 红色表示不合格
                            fail_count += 1
                    
                    rect = Rectangle((j, i), 1, 1, facecolor=face, 
                                    edgecolor='#CCCCCC', linewidth=0.4)
                    ax.add_patch(rect)
                    
                    # 在单元格中间添加数值（可选：显示metric值）
                    if not np.isnan(val):
                        txt = f"{val:.2f}" if val < 100 else f"{val:.0f}"
                        ax.text(j + 0.5, i + 0.5, txt, ha='center', va='center', 
                               fontsize=6, color='#222222')

            # 添加统计信息
            total_grids = pass_count + fail_count
            pass_rate = (pass_count / total_grids * 100) if total_grids > 0 else 0
            stats_text = f"Pass: {pass_count}/{total_grids} ({pass_rate:.1f}%)"
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   fontsize=8, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

            ax.set_xlabel('Column', fontsize=8)
            ax.set_ylabel('Row', fontsize=8)
            
            metric_names = {
                'count': 'Defect Count',
                'area': 'Defect Area',
                'density': 'Defect Density'
            }
            metric_name = metric_names.get(self.config.metric, 'Metric')
            title = f'Pass/Fail Grid ({metric_name} ≤ {self.config.threshold})'
            ax.set_title(title, fontsize=9, pad=8)

            plt.tight_layout()
            
            # 确保输出目录存在
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=self.config.dpi, bbox_inches='tight', 
                       facecolor='white')
            plt.close()
            
            logger.info(f"合格率评判图保存成功: {output_path}")
            logger.info(f"合格率: {pass_rate:.1f}% ({pass_count}/{total_grids})")
            return True

        except Exception as e:
            logger.error(f"绘制合格率评判图失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    def create_all_mappings(self, csv_path: Path, output_dir: Path, 
                           prefix: str = "mapping") -> Dict[str, bool]:
        """
        创建所有映射图

        Args:
            csv_path: CSV文件路径
            output_dir: 输出目录
            prefix: 文件名前缀

        Returns:
            各图表生成状态字典
        """
        logger.info(f"开始生成映射图，输出目录: {output_dir}")
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = {}
        
        # 1. 缺陷分布散点图
        scatter_path = output_dir / f"{prefix}_defect_scatter.png"
        results['scatter'] = self.plot_defect_scatter(csv_path, scatter_path)
        
        # 2. 合格率评判图
        passfail_path = output_dir / f"{prefix}_passfail_grid.png"
        results['passfail'] = self.plot_passfail_grid(csv_path, passfail_path)
        
        success_count = sum(results.values())
        logger.info(f"映射图生成完成: {success_count}/{len(results)} 个成功")
        
        return results


# 便捷函数
def generate_mappings_from_csv(csv_path: str, output_dir: str = "./mappings",
                              prefix: str = "mapping",
                              metric: str = "count",
                              threshold: float = 5.0) -> Dict[str, bool]:
    """
    从CSV文件生成映射图

    Args:
        csv_path: CSV文件路径
        output_dir: 输出目录
        prefix: 文件名前缀
        metric: 评判指标 ("count", "area", "density")
        threshold: 合格阈值

    Returns:
        生成状态字典
    """
    try:
        config = MappingConfig(metric=metric, threshold=threshold)
        visualizer = MappingVisualizer(config)
        return visualizer.create_all_mappings(Path(csv_path), Path(output_dir), prefix)
    except Exception as e:
        logger.error(f"生成映射图失败: {str(e)}")
        return {"scatter": False, "passfail": False}


if __name__ == "__main__":
    # 测试代码
    import sys
    from pathlib import Path

    # 设置日志
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "./mappings"
        prefix = sys.argv[3] if len(sys.argv) > 3 else "test"

        results = generate_mappings_from_csv(csv_path, output_dir, prefix)
        
        if all(results.values()):
            print("所有映射图生成成功！")
        else:
            print("部分映射图生成失败")
    else:
        print("用法: python mapping_visualizer.py <csv_path> [output_dir] [prefix]")
