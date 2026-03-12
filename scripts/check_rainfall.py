# -*- coding: utf-8 -*-
"""
检查雨量数据脚本
"""
import sys
from pathlib import Path
import rasterio
import numpy as np
import geopandas as gpd

project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

def check_rainfall_tif(tif_path: str):
    """检查雨量 TIF 文件"""
    print(f"📂 检查 TIF 文件: {tif_path}")
    print("=" * 60)

    with rasterio.open(tif_path) as src:
        print(f"✅ 文件成功打开")
        print(f"   • 尺寸: {src.width} x {src.height}")
        print(f"   • 波段数: {src.count}")
        print(f"   • CRS: {src.crs}")
        print(f"   • Transform: {src.transform}")
        print(f"   • Bounds: {src.bounds}")

        # 读取数据
        data = src.read(1)
        nodata = src.nodata

        print(f"\n📊 数据统计:")
        print(f"   • 总像素数: {data.size}")
        print(f"   • NoData值: {nodata}")

        # 排除 NoData 值
        if nodata is not None:
            valid_data = data[data != nodata]
        else:
            valid_data = data.flatten()

        print(f"   • 有效数据点: {valid_data.size}")
        print(f"   • 最小值: {valid_data.min():.2f}")
        print(f"   • 最大值: {valid_data.max():.2f}")
        print(f"   • 平均值: {valid_data.mean():.2f}")
        print(f"   • 中位数: {np.median(valid_data):.2f}")
        print(f"   • 标准差: {valid_data.std():.2f}")

        # 零值和异常值检查
        zero_count = np.sum(valid_data == 0)
        positive_count = np.sum(valid_data > 0)

        print(f"\n🔍 数据分布:")
        print(f"   • 零值数量: {zero_count} ({zero_count/valid_data.size*100:.1f}%)")
        print(f"   • 正值数量: {positive_count} ({positive_count/valid_data.size*100:.1f}%)")

        # 分位数
        print(f"\n📈 分位数:")
        for q in [25, 50, 75, 90, 95, 99]:
            val = np.percentile(valid_data, q)
            print(f"   • {q}%: {val:.2f} mm")

    return valid_data


def check_fishnet_rainfall(fishnet_path: str, rainfall_col: str = "雨量"):
    """检查渔网中的雨量字段"""
    print(f"\n📂 检查渔网数据: {fishnet_path}")
    print("=" * 60)

    gdf = gpd.read_file(fishnet_path)

    print(f"✅ 渔网成功加载")
    print(f"   • 格网数量: {len(gdf)}")
    print(f"   • CRS: {gdf.crs}")
    print(f"   • 列名: {list(gdf.columns)}")

    if rainfall_col in gdf.columns:
        rainfall = gdf[rainfall_col]
        print(f"\n📊 雨量字段统计:")
        print(f"   • 最小值: {rainfall.min():.2f}")
        print(f"   • 最大值: {rainfall.max():.2f}")
        print(f"   • 平均值: {rainfall.mean():.2f}")
        print(f"   • 中位数: {rainfall.median():.2f}")
        print(f"   • 零值数量: {(rainfall == 0).sum()}")
        print(f"   • 空值数量: {rainfall.isna().sum()}")

        # 显示前几个值
        print(f"\n📋 前10个格网的雨量值:")
        for i, val in enumerate(rainfall.head(10)):
            print(f"   • 格网 {i+1}: {val:.2f} mm")
    else:
        print(f"\n⚠️  未找到 '{rainfall_col}' 字段!")
        print(f"   可用字段: {list(gdf.columns)}")


def check_spatial_coverage(tif_path: str, fishnet_path: str):
    """检查空间覆盖情况"""
    print(f"\n🗺️  空间覆盖分析")
    print("=" * 60)

    import rasterio
    import geopandas as gpd

    # TIF 信息
    with rasterio.open(tif_path) as src:
        tif_bounds = src.bounds
        tif_crs = src.crs
        tif_data = src.read(1)
        nodata = src.nodata

    # 渔网信息
    gdf = gpd.read_file(fishnet_path)
    fishnet_crs = gdf.crs

    # 转换到同一坐标系
    gdf_4326 = gdf.to_crs('EPSG:4326')
    fishnet_bounds = gdf_4326.total_bounds  # minx, miny, maxx, maxy

    print(f"TIF 范围 (WGS84):")
    print(f"   • 西: {tif_bounds.left:.4f}, 东: {tif_bounds.right:.4f}")
    print(f"   • 南: {tif_bounds.bottom:.4f}, 北: {tif_bounds.top:.4f}")
    print(f"   • 宽度: {tif_bounds.right - tif_bounds.left:.4f}° ≈ {(tif_bounds.right - tif_bounds.left) * 111:.1f} km")
    print(f"   • 高度: {tif_bounds.top - tif_bounds.bottom:.4f}° ≈ {(tif_bounds.top - tif_bounds.bottom) * 111:.1f} km")

    print(f"\n渔网范围 (WGS84):")
    print(f"   • 西: {fishnet_bounds[0]:.4f}, 东: {fishnet_bounds[2]:.4f}")
    print(f"   • 南: {fishnet_bounds[1]:.4f}, 北: {fishnet_bounds[3]:.4f}")
    print(f"   • 宽度: {fishnet_bounds[2] - fishnet_bounds[0]:.4f}° ≈ {(fishnet_bounds[2] - fishnet_bounds[0]) * 111:.1f} km")
    print(f"   • 高度: {fishnet_bounds[3] - fishnet_bounds[1]:.4f}° ≈ {(fishnet_bounds[3] - fishnet_bounds[1]) * 111:.1f} km")

    # 检查重叠
    overlap_w = min(tif_bounds.right, fishnet_bounds[2]) - max(tif_bounds.left, fishnet_bounds[0])
    overlap_h = min(tif_bounds.top, fishnet_bounds[3]) - max(tif_bounds.bottom, fishnet_bounds[1])

    print(f"\n重叠分析:")
    if overlap_w > 0 and overlap_h > 0:
        print(f"   • 重叠宽度: {overlap_w:.4f}° ≈ {overlap_w * 111:.1f} km")
        print(f"   • 重叠高度: {overlap_h:.4f}° ≈ {overlap_h * 111:.1f} km")
        print(f"   • 重叠面积: ~{overlap_w * overlap_h * 111 * 111:.0f} km²")
    else:
        print(f"   • ⚠️  没有重叠!")

    # TIF 分辨率
    pixel_w = (tif_bounds.right - tif_bounds.left) / src.width
    pixel_h = (tif_bounds.top - tif_bounds.bottom) / src.height
    print(f"\nTIF 分辨率:")
    print(f"   • 像素大小: {pixel_w:.4f}° × {pixel_h:.4f}°")
    print(f"   • 地面尺寸: ~{pixel_w * 111:.1f} km × {pixel_h * 111:.1f} km")
    print(f"   • 单像素面积: ~{pixel_w * pixel_h * 111 * 111:.1f} km²")


def main():
    """主函数"""
    print("🌧️  雨量数据检查工具")
    print("=" * 60)

    # TIF 文件路径
    tif_path = "data/input/郑州市雨量1.tif"
    fishnet_path = "data/input/郑州渔网7（不带雨量）"

    # 检查 TIF 文件
    if Path(tif_path).exists():
        check_rainfall_tif(tif_path)
    else:
        print(f"❌ TIF 文件不存在: {tif_path}")

    # 检查渔网中的雨量
    if Path(fishnet_path).exists():
        check_fishnet_rainfall(fishnet_path)
    else:
        print(f"❌ 渔网不存在: {fishnet_path}")

    # 检查空间覆盖
    if Path(tif_path).exists() and Path(fishnet_path).exists():
        check_spatial_coverage(tif_path, fishnet_path)

    print("\n" + "=" * 60)
    print("✅ 检查完成!")


if __name__ == "__main__":
    main()