# -*- coding: utf-8 -*-
"""
调试雨量叠加脚本 - 对比脚本结果和原始数据
"""
import sys
from pathlib import Path
import rasterio
import geopandas as gpd
import numpy as np

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


def debug_overlay(fishnet_path: str, tif_path: str):
    """调试叠加逻辑"""
    print("🔍 调试雨量叠加逻辑")
    print("=" * 70)

    # 1. 读取原始渔网（有正确雨量）
    print("\n📁 加载原始渔网...")
    gdf_orig = gpd.read_file(fishnet_path)
    print(f"   • 格网数: {len(gdf_orig)}")
    print(f"   • CRS: {gdf_orig.crs}")
    print(f"   • 雨量字段存在: {'雨量' in gdf_orig.columns}")

    if '雨量' in gdf_orig.columns:
        orig_rainfall = gdf_orig['雨量'].values
        print(f"   • 原始雨量范围: {orig_rainfall.min():.2f} ~ {orig_rainfall.max():.2f}")

    # 2. 读取 TIF
    print(f"\n📁 加载TIF文件...")
    with rasterio.open(tif_path) as src:
        tif_crs = src.crs
        tif_transform = src.transform
        tif_data = src.read(1)
        nodata = src.nodata
        print(f"   • TIF CRS: {tif_crs}")
        print(f"   • TIF 尺寸: {tif_data.shape}")
        print(f"   • TIF bounds: {src.bounds}")
        print(f"   • NoData: {nodata}")

        # 检查TIF数据
        valid_mask = tif_data != nodata if nodata is not None else np.ones_like(tif_data, dtype=bool)
        valid_data = tif_data[valid_mask]
        if len(valid_data) > 0:
            print(f"   • TIF 有效值范围: {valid_data.min():.2f} ~ {valid_data.max():.2f}")
            print(f"   • TIF 有效像素数: {len(valid_data)}/{tif_data.size}")

    # 3. 检查坐标系是否一致
    print(f"\n🔍 坐标系检查:")
    print(f"   • 渔网 CRS: {gdf_orig.crs}")
    print(f"   • TIF CRS: {tif_crs}")
    print(f"   • 是否一致: {gdf_orig.crs == tif_crs}")

    # 如果不一致，转换渔网
    if gdf_orig.crs != tif_crs:
        print(f"   ⚠️  坐标系不一致，转换渔网到TIF坐标系...")
        gdf = gdf_orig.to_crs(tif_crs)
    else:
        gdf = gdf_orig

    # 4. 使用脚本逻辑提取雨量（双线性插值）
    print(f"\n🔧 使用双线性插值提取雨量...")
    script_rainfall = []
    out_of_bounds = 0
    nodata_count = 0

    for idx, row in gdf.iterrows():
        centroid = row.geometry.centroid
        x, y = centroid.x, centroid.y

        # 转换为行列号（浮点数）
        col_float, row_float = ~tif_transform * (x, y)

        # 检查边界
        if (0 <= row_float < tif_data.shape[0] and 0 <= col_float < tif_data.shape[1]):
            row_idx = int(np.floor(row_float))
            col_idx = int(np.floor(col_float))
            row_frac = row_float - row_idx
            col_frac = col_float - col_idx

            # 获取周围4个像素的值
            v00 = tif_data[row_idx, col_idx]
            v01 = tif_data[row_idx, min(col_idx+1, tif_data.shape[1]-1)]
            v10 = tif_data[min(row_idx+1, tif_data.shape[0]-1), col_idx]
            v11 = tif_data[min(row_idx+1, tif_data.shape[0]-1), min(col_idx+1, tif_data.shape[1]-1)]

            # 检查NoData
            if nodata is not None:
                if v00 == nodata or v01 == nodata or v10 == nodata or v11 == nodata:
                    # 如果周围有NoData，使用最近邻
                    value = tif_data[int(round(row_float)), int(round(col_float))]
                    if value == nodata:
                        value = 0
                        nodata_count += 1
                else:
                    # 双线性插值
                    value = (1-row_frac)*(1-col_frac)*v00 + (1-row_frac)*col_frac*v01 + \
                            row_frac*(1-col_frac)*v10 + row_frac*col_frac*v11
            else:
                value = (1-row_frac)*(1-col_frac)*v00 + (1-row_frac)*col_frac*v01 + \
                        row_frac*(1-col_frac)*v10 + row_frac*col_frac*v11

            if np.isnan(value) or np.isinf(value):
                value = 0
                nodata_count += 1
        else:
            value = 0
            out_of_bounds += 1

        script_rainfall.append(value)

    script_rainfall = np.array(script_rainfall)

    print(f"   • 脚本提取范围: {script_rainfall.min():.2f} ~ {script_rainfall.max():.2f}")
    print(f"   • 超出边界: {out_of_bounds} ({out_of_bounds/len(gdf)*100:.1f}%)")
    print(f"   • NoData值: {nodata_count} ({nodata_count/len(gdf)*100:.1f}%)")

    # 5. 对比原始值和脚本提取值
    if '雨量' in gdf_orig.columns:
        print(f"\n📊 对比分析:")
        print(f"   • 原始雨量范围: {orig_rainfall.min():.2f} ~ {orig_rainfall.max():.2f}")
        print(f"   • 脚本提取范围: {script_rainfall.min():.2f} ~ {script_rainfall.max():.2f}")

        # 计算差异
        diff = orig_rainfall - script_rainfall
        abs_diff = np.abs(diff)

        print(f"\n🔍 差异统计:")
        print(f"   • 完全相同: {(abs_diff < 0.01).sum()} ({(abs_diff < 0.01).sum()/len(abs_diff)*100:.1f}%)")
        print(f"   • 平均差异: {abs_diff.mean():.2f}")
        print(f"   • 最大差异: {abs_diff.max():.2f}")

        # 显示前10个对比
        print(f"\n📋 前10个格网对比:")
        print(f"   {'索引':<6} {'原始雨量':<12} {'脚本提取':<12} {'差异':<10}")
        print(f"   {'-'*6} {'-'*12} {'-'*12} {'-'*10}")
        for i in range(min(10, len(orig_rainfall))):
            print(f"   {i:<6} {orig_rainfall[i]:<12.2f} {script_rainfall[i]:<12.2f} {diff[i]:<10.2f}")

        # 检查是否有超出边界的格网
        if out_of_bounds > 0:
            print(f"\n⚠️  发现 {out_of_bounds} 个格网超出TIF边界！")
            print(f"   这可能是因为:")
            print(f"   1. 渔网范围比TIF大")
            print(f"   2. 坐标系转换不正确")

        # 检查坐标系转换
        if gdf_orig.crs != tif_crs:
            print(f"\n🔍 坐标系转换详情:")
            print(f"   • 转换前渔网范围: {gdf_orig.total_bounds}")
            print(f"   • 转换后渔网范围: {gdf.total_bounds}")
            print(f"   • TIF范围: {src.bounds}")

            # 检查转换后的范围是否重叠
            gdf_bounds = gdf.total_bounds
            tif_bounds = src.bounds

            overlap_w = min(tif_bounds.right, gdf_bounds[2]) - max(tif_bounds.left, gdf_bounds[0])
            overlap_h = min(tif_bounds.top, gdf_bounds[3]) - max(tif_bounds.bottom, gdf_bounds[1])

            if overlap_w > 0 and overlap_h > 0:
                print(f"   • 重叠区域: {overlap_w:.0f} × {overlap_h:.0f}")
            else:
                print(f"   • ⚠️  没有重叠！")


def main():
    fishnet_path = "data/input/郑州渔网7"
    tif_path = "data/input/郑州市雨量1.tif"

    if not Path(fishnet_path).exists():
        print(f"❌ 渔网不存在: {fishnet_path}")
        return

    if not Path(tif_path).exists():
        print(f"❌ TIF不存在: {tif_path}")
        return

    debug_overlay(fishnet_path, tif_path)


if __name__ == "__main__":
    main()