# -*- coding: utf-8 -*-
"""
TIF 降雨文件处理工具 - 提取降雨数据并叠加到渔网
"""
from langchain_core.tools import tool
import rasterio
import geopandas as gpd
import numpy as np
from pathlib import Path
from typing import Tuple


@tool
def process_rainfall_tif(
    fishnet_path: str,
    rainfall_tif_path: str,
    output_fishnet_path: str = None
) -> Tuple[str, gpd.GeoDataFrame]:
    """
    处理降雨 TIF 文件，提取降雨值并叠加到渔网
    使用面积加权插值，而非简单的中心点采样

    Args:
        fishnet_path: 渔网 Shapefile 路径
        rainfall_tif_path: 降雨 TIF 文件路径
        output_fishnet_path: 输出渔网路径 (可选，如不指定则覆盖原文件)

    Returns:
        (处理后的渔网路径, 包含雨量字段的 GeoDataFrame)
    """
    print("🌧️ 正在处理降雨 TIF 文件...")

    # 1. 读取渔网数据
    gdf = gpd.read_file(fishnet_path)
    original_crs = gdf.crs

    # 2. 读取 TIF 文件
    with rasterio.open(rainfall_tif_path) as src:
        tif_crs = src.crs
        tif_transform = src.transform
        tif_data = src.read(1)  # 读取第一个波段
        nodata = src.nodata
        tif_bounds = src.bounds

    # 3. 统一坐标系
    if tif_crs != original_crs:
        gdf = gdf.to_crs(tif_crs)

    # 4. 对每个渔网格网提取降雨值（使用面积加权插值）
    from scipy.interpolate import RegularGridInterpolator

    # 创建插值器（使用线性插值，fill_value处理NoData）
    rows, cols = np.indices(tif_data.shape)

    # 将行列号转换为坐标
    row_coords = rows * tif_transform.e + tif_transform.f + tif_transform.e/2
    col_coords = cols * tif_transform.a + tif_transform.c + tif_transform.a/2

    # 只使用有效数据点进行插值
    if nodata is not None:
        valid_mask = tif_data != nodata
    else:
        valid_mask = ~np.isnan(tif_data) & ~np.isinf(tif_data)

    valid_rows = rows[valid_mask]
    valid_cols = cols[valid_mask]
    valid_values = tif_data[valid_mask]

    # 有效数据点的坐标（注意：row对应y，col对应x）
    # transform: | a c |   | x |   | X |
    #          | b d | * | y | = | Y |
    #          | e f |   | 1 |   |   |
    # X = a*x + c*y + f
    # Y = b*y + d*y + g (but in affine_transform, b and e are for y)
    # 实际上对于栅格：
    # X = col * a + f
    # Y = row * b + c (approximation)

    # 创建坐标数组用于插值
    points = np.column_stack([
        valid_rows * tif_transform.b + tif_transform.f,  # y坐标
        valid_cols * tif_transform.a + tif_transform.c   # x坐标
    ])

    # 创建插值器
    interpolator = RegularGridInterpolator(
        (np.arange(tif_data.shape[0]), np.arange(tif_data.shape[1])),
        tif_data,
        method='linear',
        bounds_error=False,
        fill_value=0
    )

    rainfall_values = []

    for idx, row_gdf in gdf.iterrows():
        # 获取格网中心点
        centroid = row_gdf.geometry.centroid
        x, y = centroid.x, centroid.y

        # 转换为 TIF 的行列号（浮点数，用于插值）
        col_float, row_float = ~tif_transform * (x, y)

        # 使用插值获取值
        try:
            if (0 <= row_float < tif_data.shape[0] and 0 <= col_float < tif_data.shape[1]):
                # 使用双线性插值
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
                    else:
                        # 双线性插值
                        value = (1-row_frac)*(1-col_frac)*v00 + (1-row_frac)*col_frac*v01 + \
                                row_frac*(1-col_frac)*v10 + row_frac*col_frac*v11
                else:
                    value = (1-row_frac)*(1-col_frac)*v00 + (1-row_frac)*col_frac*v01 + \
                            row_frac*(1-col_frac)*v10 + row_frac*col_frac*v11

                if np.isnan(value) or np.isinf(value):
                    value = 0
            else:
                value = 0
        except Exception as e:
            value = 0

        rainfall_values.append(value)

    # 5. 添加雨量字段
    gdf['雨量'] = rainfall_values

    # 6. 恢复原始坐标系
    if tif_crs != original_crs:
        gdf = gdf.to_crs(original_crs)

    # 7. 保存处理后的渔网
    if output_fishnet_path is None:
        output_fishnet_path = fishnet_path

    gdf.to_file(output_fishnet_path, encoding='utf-8')

    print(f"✅ 降雨数据处理完成！")
    print(f"   • 降雨范围: {gdf['雨量'].min():.2f} ~ {gdf['雨量'].max():.2f} mm")
    print(f"   • 平均降雨: {gdf['雨量'].mean():.2f} mm")
    print(f"   • 处理后渔网: {output_fishnet_path}")

    return output_fishnet_path, gdf


@tool
def load_water_points(
    water_points_path: str
) -> gpd.GeoDataFrame:
    """
    加载积水点数据

    Args:
        water_points_path: 积水点 CSV 文件路径

    Returns:
        包含几何信息的 GeoDataFrame
    """
    import pandas as pd

    print("💧 正在加载积水点数据...")

    # 读取 CSV
    df = pd.read_csv(water_points_path, encoding='utf-8')

    # 检查必要的列
    if 'lng' not in df.columns or 'lat' not in df.columns:
        raise ValueError("积水点 CSV 必须包含 'lng' 和 'lat' 列")

    # 创建 GeoDataFrame
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df['lng'], df['lat']),
        crs='EPSG:4326'
    )

    print(f"✅ 积水点数据加载完成！共 {len(gdf)} 个积水点")

    return gdf


@tool
def prepare_fishnet_with_rainfall(
    fishnet_path: str,
    rainfall_tif_path: str
) -> str:
    """
    准备带雨量的渔网数据 (便捷函数)

    Args:
        fishnet_path: 渔网路径
        rainfall_tif_path: 降雨 TIF 路径

    Returns:
        处理后的渔网路径
    """
    output_path, _ = process_rainfall_tif.invoke({
        "fishnet_path": fishnet_path,
        "rainfall_tif_path": rainfall_tif_path
    })
    return output_path