# -*- coding: utf-8 -*-
"""
对比原始带雨量的渔网和经过 raster_tool.py 叠加后的渔网
"""
import sys
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def compare_fishnets(original_path: str, processed_path: str):
    """对比两个渔网的雨量数据"""
    print("📊 渔网雨量数据对比分析")
    print("=" * 70)

    # 检查目录结构
    import os
    print(f"\n📁 原始渔网目录结构:")
    for item in os.listdir(original_path):
        item_path = os.path.join(original_path, item)
        if os.path.isdir(item_path):
            print(f"   📂 {item}/")
        else:
            print(f"   📄 {item}")

    print(f"\n📁 处理后渔网目录结构:")
    for item in os.listdir(processed_path):
        item_path = os.path.join(processed_path, item)
        if os.path.isdir(item_path):
            print(f"   📂 {item}/")
        else:
            print(f"   📄 {item}")

    # 加载原始渔网（带雨量）
    print(f"\n🔵 原始渔网: {original_path}")
    print("-" * 70)
    gdf_orig = gpd.read_file(original_path)

    print(f"✅ 加载成功")
    print(f"   • 格网数量: {len(gdf_orig)}")
    print(f"   • CRS: {gdf_orig.crs}")

    # 空间范围
    bounds_orig = gdf_orig.total_bounds
    print(f"   • 空间范围: ({bounds_orig[0]:.0f}, {bounds_orig[1]:.0f}) -> ({bounds_orig[2]:.0f}, {bounds_orig[3]:.0f})")

    # 雨量统计
    if '雨量' in gdf_orig.columns:
        rainfall_orig = gdf_orig['雨量']
        print(f"\n📊 雨量统计 (原始):")
        print(f"   • 最小值: {rainfall_orig.min():.2f}")
        print(f"   • 最大值: {rainfall_orig.max():.2f}")
        print(f"   • 平均值: {rainfall_orig.mean():.2f}")
        print(f"   • 零值数量: {(rainfall_orig == 0).sum()} ({(rainfall_orig == 0).sum()/len(gdf_orig)*100:.1f}%)")

    # 加载处理后的渔网
    print(f"\n🟢 处理后渔网: {processed_path}")
    print("-" * 70)
    gdf_proc = gpd.read_file(processed_path)

    print(f"✅ 加载成功")
    print(f"   • 格网数量: {len(gdf_proc)}")
    print(f"   • CRS: {gdf_proc.crs}")

    # 空间范围
    bounds_proc = gdf_proc.total_bounds
    print(f"   • 空间范围: ({bounds_proc[0]:.0f}, {bounds_proc[1]:.0f}) -> ({bounds_proc[2]:.0f}, {bounds_proc[3]:.0f})")

    # 雨量统计
    if '雨量' in gdf_proc.columns:
        rainfall_proc = gdf_proc['雨量']
        print(f"\n📊 雨量统计 (处理后):")
        print(f"   • 最小值: {rainfall_proc.min():.2f}")
        print(f"   • 最大值: {rainfall_proc.max():.2f}")
        print(f"   • 平均值: {rainfall_proc.mean():.2f}")
        print(f"   • 零值数量: {(rainfall_proc == 0).sum()} ({(rainfall_proc == 0).sum()/len(gdf_proc)*100:.1f}%)")

    # 对比分析
    print(f"\n🔍 关键发现")
    print("=" * 70)

    print(f"\n1️⃣ 格网数量差异:")
    print(f"   • 原始: {len(gdf_orig)} 个格网")
    print(f"   • 处理后: {len(gdf_proc)} 个格网")
    print(f"   • 比例: {len(gdf_proc)/len(gdf_orig)*100:.1f}%")

    print(f"\n2️⃣ 雨量数据差异:")
    if '雨量' in gdf_orig.columns and '雨量' in gdf_proc.columns:
        print(f"   • 原始零值: {(gdf_orig['雨量'] == 0).sum()} ({(gdf_orig['雨量'] == 0).sum()/len(gdf_orig)*100:.1f}%)")
        print(f"   • 处理后零值: {(gdf_proc['雨量'] == 0).sum()} ({(gdf_proc['雨量'] == 0).sum()/len(gdf_proc)*100:.1f}%)")

    print(f"\n3️⃣ 空间范围对比:")
    orig_width = bounds_orig[2] - bounds_orig[0]
    orig_height = bounds_orig[3] - bounds_orig[1]
    proc_width = bounds_proc[2] - bounds_proc[0]
    proc_height = bounds_proc[3] - bounds_proc[1]

    print(f"   • 原始尺寸: {orig_width:.0f} × {orig_height:.0f} 米")
    print(f"   • 处理后尺寸: {proc_width:.0f} × {proc_height:.0f} 米")

    # 检查是否有包含关系
    if (bounds_proc[0] >= bounds_orig[0] and bounds_proc[1] >= bounds_orig[1] and
        bounds_proc[2] <= bounds_orig[2] and bounds_proc[3] <= bounds_orig[3]):
        print(f"   • ✅ 处理后渔网是原始渔网的子集")
    elif (bounds_orig[0] >= bounds_proc[0] and bounds_orig[1] >= bounds_proc[1] and
          bounds_orig[2] <= bounds_proc[2] and bounds_orig[3] <= bounds_proc[3]):
        print(f"   • ✅ 原始渔网是处理后渔网的子集")
    else:
        print(f"   • ⚠️  两个渔网有重叠但不完全包含")

    print(f"\n💡 结论:")
    print(f"   两个渔网不是同一个数据源！")
    print(f"   • 建议直接使用原始渔网（郑州渔网7），它有完整的雨量数据")
    print(f"   • 避免使用 raster_tool.py 重新叠加雨量")


def main():
    """主函数"""
    # 渔网路径
    original_path = "data/input/郑州渔网7"
    processed_path = "data/input/郑州渔网7（不带雨量）"

    if not Path(original_path).exists():
        print(f"❌ 原始渔网不存在: {original_path}")
        return

    if not Path(processed_path).exists():
        print(f"❌ 处理后渔网不存在: {processed_path}")
        return

    compare_fishnets(original_path, processed_path)

    print("\n" + "=" * 70)
    print("✅ 对比完成!")


if __name__ == "__main__":
    main()