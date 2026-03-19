# -*- coding: utf-8 -*-
"""
GIS集成工具 - 自动化ArcGIS手动操作流程

该模块实现了从行政区划边界和栅格数据自动生成渔网的完整流程，
对应ArcGIS的以下操作：
1. Create Fishnet -> 创建渔网
2. Clip -> 裁剪到行政边界
3. Add Field (UniqueID) -> 添加唯一标识
4. Zonal Statistics -> 提取栅格值
5. Join -> 数据融合

使用的Python GIS库：
- geopandas: 矢量数据处理
- rasterio: 栅格数据读取
- shapely: 几何操作
"""
from langchain_core.tools import tool
from shapely.geometry import box
import geopandas as gpd
import rasterio
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# 导入因子映射
import sys
from pathlib import Path as PathLib
project_root = PathLib(__file__).parent.parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.gis_config import FACTOR_MAPPING, TARGET_CRS


def _create_rectangular_grid(bounds, grid_size, crs):
    """
    创建矩形渔网（对应ArcGIS的Create Fishnet工具）

    Args:
        bounds: (min_x, min_y, max_x, max_y)
        grid_size: 网格大小（米）
        crs: 坐标系

    Returns:
        GeoDataFrame with grid polygons
    """
    min_x, min_y, max_x, max_y = bounds

    # 计算网格行列数
    cols = int(np.ceil((max_x - min_x) / grid_size))
    rows = int(np.ceil((max_y - min_y) / grid_size))

    logger.info(f"创建矩形渔网: {cols}列 × {rows}行 = {cols * rows}个网格")

    # 生成网格
    grids = []
    for i in range(cols):
        for j in range(rows):
            x0 = min_x + i * grid_size
            y0 = min_y + j * grid_size
            x1 = min(x0 + grid_size, max_x)
            y1 = min(y0 + grid_size, max_y)
            grids.append(box(x0, y0, x1, y1))

    return gpd.GeoDataFrame(geometry=grids, crs=crs)


def _extract_raster_value_at_point(geom, raster_data, transform, nodata=None):
    """
    在几何体中心点提取栅格值（双线性插值）

    复用 raster_tool.py 第96-141行的逻辑

    Args:
        geom: 几何对象
        raster_data: 栅格数据数组
        transform: 仿射变换参数
        nodata: NoData值

    Returns:
        插值后的栅格值
    """
    centroid = geom.centroid
    x, y = centroid.x, centroid.y

    # 转换为行列号（浮点数）
    col_float, row_float = ~transform * (x, y)

    rows, cols = raster_data.shape
    # 边界检查：使用 <= 处理边界情况
    if not (0 <= row_float < rows and 0 <= col_float < cols):
        return 0

    # 确保不越界（处理边界上的点）
    row_float = min(row_float, rows - 1.001)
    col_float = min(col_float, cols - 1.001)

    # 双线性插值
    row_idx = int(np.floor(row_float))
    col_idx = int(np.floor(col_float))
    row_frac = row_float - row_idx
    col_frac = col_float - col_idx

    # 获取周围4个像素
    v00 = raster_data[row_idx, col_idx]
    v01 = raster_data[row_idx, min(col_idx+1, cols-1)]
    v10 = raster_data[min(row_idx+1, rows-1), col_idx]
    v11 = raster_data[min(row_idx+1, rows-1), min(col_idx+1, cols-1)]

    # 检查NoData
    if nodata is not None:
        if v00 == nodata or v01 == nodata or v10 == nodata or v11 == nodata:
            value = raster_data[int(round(row_float)), int(round(col_float))]
            if value == nodata:
                value = 0
        else:
            value = (1-row_frac)*(1-col_frac)*v00 + (1-row_frac)*col_frac*v01 + \
                    row_frac*(1-col_frac)*v10 + row_frac*col_frac*v11
    else:
        value = (1-row_frac)*(1-col_frac)*v00 + (1-row_frac)*col_frac*v01 + \
                row_frac*(1-col_frac)*v10 + row_frac*col_frac*v11

    return value if not np.isnan(value) and not np.isinf(value) else 0


@tool
def create_fishnet_from_boundary(
    boundary_shp: str,
    grid_size: float = 1000,
    output_path: str = None
) -> str:
    """
    从行政区划边界创建渔网

    对应ArcGIS操作：
    1. Create Fishnet - 创建矩形网格
    2. Clip - 裁剪到行政边界
    3. Add Field - 添加UniqueID和Id字段

    Args:
        boundary_shp: 行政区划Shapefile路径
        grid_size: 网格大小（米），默认1000m
        output_path: 输出路径，默认为data/output/generated_fishnet.shp

    Returns:
        生成的渔网路径
    """
    logger.info(f"开始创建渔网: boundary={boundary_shp}, grid_size={grid_size}m")

    # 读取行政边界
    boundary = gpd.read_file(boundary_shp)

    # 只保留Polygon类型的要素（过滤掉LineString等）
    boundary_polys = boundary[boundary.geometry.type.isin(['Polygon', 'MultiPolygon'])]
    if len(boundary_polys) == 0:
        raise ValueError("行政区划文件中没有找到Polygon类型的要素")

    logger.info(f"使用{len(boundary_polys)}个Polygon要素进行裁剪")

    # 确保坐标系为EPSG:32650
    if boundary_polys.crs != TARGET_CRS:
        logger.info(f"转换行政区划坐标系: {boundary_polys.crs} -> {TARGET_CRS}")
        boundary_polys = boundary_polys.to_crs(TARGET_CRS)

    # 合并所有Polygon
    boundary_union = boundary_polys.unary_union
    boundary_clipped = gpd.GeoDataFrame(geometry=[boundary_union], crs=boundary_polys.crs)

    bounds = boundary_clipped.total_bounds
    crs = boundary_clipped.crs

    logger.info(f"行政边界范围: {bounds}, CRS: {crs}")

    # 创建矩形渔网
    fishnet = _create_rectangular_grid(bounds, grid_size, crs)
    logger.info(f"创建矩形渔网: {len(fishnet)}个网格")

    # 裁剪到行政边界（对应ArcGIS的Clip）
    try:
        fishnet_clipped = gpd.clip(fishnet, boundary_clipped)
        logger.info(f"裁剪后网格数: {len(fishnet_clipped)}")
    except Exception as e:
        logger.warning(f"裁剪失败 ({e})，使用完整渔网")
        fishnet_clipped = fishnet

    # 添加UniqueID字段（对应ArcGIS的Add Field）
    fishnet_clipped['UniqueID'] = range(1, len(fishnet_clipped) + 1)
    fishnet_clipped['Id'] = 0  # 保持与"郑州渔网7"格式一致

    # 保存
    if output_path is None:
        output_path = "data/output/generated_fishnet.shp"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fishnet_clipped.to_file(str(output_path), encoding='utf-8')

    logger.info(f"渔网已保存: {output_path}")
    return str(output_path)


@tool
def create_fishnet_from_raster_bounds(
    raster_path: str,
    grid_size: float = 1000,
    output_path: str = None
) -> str:
    """
    基于栅格数据范围创建渔网（推荐方法）

    直接使用栅格数据的范围创建渔网，确保完全对齐。
    这种方法避免了行政区划文件的坐标系和拓扑问题。

    Args:
        raster_path: 栅格文件路径（用于确定范围和坐标系）
        grid_size: 网格大小（米），默认1000m
        output_path: 输出路径

    Returns:
        生成的渔网路径
    """
    logger.info(f"基于栅格创建渔网: raster={raster_path}, grid_size={grid_size}m")

    # 读取栅格数据获取范围和坐标系
    with rasterio.open(raster_path) as src:
        raster_bounds = src.bounds
        raster_crs = src.crs
        raster_transform = src.transform
        raster_shape = src.shape

    logger.info(f"栅格范围: {raster_bounds}, CRS: {raster_crs}")
    logger.info(f"栅格尺寸: {raster_shape}, 像素大小: {raster_transform.a}m x {abs(raster_transform.b)}m")

    # 确保坐标系正确
    if raster_crs != TARGET_CRS:
        logger.warning(f"栅格坐标系({raster_crs})与目标({TARGET_CRS})不一致")

    # 使用栅格范围创建渔网
    fishnet = _create_rectangular_grid(
        (raster_bounds.left, raster_bounds.bottom, raster_bounds.right, raster_bounds.top),
        grid_size,
        raster_crs
    )

    logger.info(f"创建渔网: {len(fishnet)}个网格")

    # 添加字段（与"郑州渔网7"格式一致）
    fishnet['UniqueID'] = range(1, len(fishnet) + 1)
    fishnet['Id'] = 0

    # 保存
    if output_path is None:
        output_path = "data/output/generated_fishnet.shp"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fishnet.to_file(str(output_path), encoding='utf-8')

    logger.info(f"渔网已保存: {output_path}")
    return str(output_path)


@tool
def extract_raster_to_fishnet(
    fishnet_path: str,
    raster_paths: Dict[str, str],
    factor_mapping: Dict[str, str] = None,
    target_crs: str = TARGET_CRS
) -> Dict:
    """
    提取栅格值到渔网（对应ArcGIS的Zonal Statistics as Table）

    对每个渔网格网的中心点，从各个栅格中提取对应的值，
    使用双线性插值确保精度。

    Args:
        fishnet_path: 渔网路径
        raster_paths: 栅格文件路径映射 {"dem": "path/to/dem.tif", ...}
        factor_mapping: 因子名称映射 {"dem": "地形", "imp": "不透水", ...}
        target_crs: 目标坐标系，默认EPSG:32650

    Returns:
        {
            "fishnet_path": str,  # 更新后的渔网路径
            "factors": List[str],  # 提取的因子列表
            "statistics": Dict  # 各因子统计信息
        }
    """
    if factor_mapping is None:
        factor_mapping = FACTOR_MAPPING

    logger.info(f"开始提取栅格值到渔网: {len(raster_paths)}个栅格文件")

    # 读取渔网
    gdf = gpd.read_file(fishnet_path)

    # 确保坐标系一致
    if gdf.crs != target_crs:
        logger.info(f"转换渔网坐标系: {gdf.crs} -> {target_crs}")
        gdf = gdf.to_crs(target_crs)

    # 为每个栅格提取值
    statistics = {}
    for raster_key, raster_path in raster_paths.items():
        factor_name = factor_mapping.get(raster_key, raster_key)
        logger.info(f"处理栅格: {raster_key} -> {factor_name} ({raster_path})")

        try:
            with rasterio.open(raster_path) as src:
                # 检查坐标系
                if src.crs != target_crs:
                    logger.warning(f"栅格坐标系({src.crs})与目标({target_crs})不一致，可能导致偏差")

                raster_data = src.read(1)
                transform = src.transform
                nodata = src.nodata

                logger.info(f"  栅格尺寸: {raster_data.shape}, NoData: {nodata}")

                # 提取值
                values = []
                for geom in gdf.geometry:
                    value = _extract_raster_value_at_point(
                        geom, raster_data, transform, nodata
                    )
                    values.append(value)

                gdf[factor_name] = values

                # 统计信息（处理空数组情况）
                if len(values) > 0:
                    statistics[factor_name] = {
                        "min": float(np.min(values)),
                        "max": float(np.max(values)),
                        "mean": float(np.mean(values)),
                        "std": float(np.std(values)),
                        "nodata_count": int(sum(1 for v in values if v == 0))
                    }
                else:
                    statistics[factor_name] = {
                        "min": 0.0,
                        "max": 0.0,
                        "mean": 0.0,
                        "std": 0.0,
                        "nodata_count": 0
                    }
                    logger.warning(f"渔网为空，因子{factor_name}无数据")

                logger.info(f"  提取完成: 范围[{statistics[factor_name]['min']:.2f}, "
                          f"{statistics[factor_name]['max']:.2f}], "
                          f"均值={statistics[factor_name]['mean']:.2f}")

        except Exception as e:
            logger.error(f"处理栅格{raster_key}时出错: {e}")
            raise

    # 保存更新后的渔网
    gdf.to_file(fishnet_path, encoding='utf-8')

    return {
        "fishnet_path": fishnet_path,
        "factors": list(factor_mapping.values()),
        "statistics": statistics
    }


@tool
def generate_fishnet_from_rasters(
    raster_files: Dict[str, str],
    boundary_shp: str = None,
    grid_size: float = 1000,
    output_dir: str = "data/output",
    reference_fishnet: str = None
) -> Dict:
    """
    完整流程：从行政区划和栅格数据生成渔网

    对应ArcGIS流程：
    1. Create Fishnet -> 创建渔网
    2. Clip -> 裁剪到行政边界
    3. Add Field (UniqueID) -> 添加唯一标识
    4. Zonal Statistics -> 提取栅格值
    5. Join -> 数据融合（这里直接合并到一张表）
    6. Export Data -> 导出最终渔网

    Args:
        raster_files: 栅格文件路径映射
        boundary_shp: 行政区划Shapefile路径（用于裁剪）
        grid_size: 网格大小（米）
        output_dir: 输出目录
        reference_fishnet: 参考渔网路径（用于确定裁剪范围）

    Returns:
        {
            "fishnet_path": str,  # 最终渔网路径
            "grid_count": int,  # 网格数量
            "factors": List[str],  # 因子列表
            "crs": str,  # 坐标系
            "statistics": Dict  # 各因子统计信息
        }
    """
    logger.info("=" * 70)
    logger.info("开始生成渔网（完整流程）")
    logger.info("=" * 70)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 确定裁剪边界
    clip_boundary = None

    if reference_fishnet and Path(reference_fishnet).exists():
        # 使用参考渔网的范围
        logger.info(f"使用参考渔网确定裁剪范围: {reference_fishnet}")
        ref_gdf = gpd.read_file(reference_fishnet)
        clip_boundary = ref_gdf

    elif boundary_shp and Path(boundary_shp).exists():
        # 使用行政区划文件
        logger.info(f"使用行政区划确定裁剪范围: {boundary_shp}")
        boundary = gpd.read_file(boundary_shp)

        # 确保坐标系正确
        if boundary.crs != TARGET_CRS:
            boundary = boundary.to_crs(TARGET_CRS)

        # 只保留Polygon类型，并使用buffer(0)修复几何问题
        boundary_polys = boundary[boundary.geometry.type.isin(['Polygon', 'MultiPolygon'])].copy()
        if len(boundary_polys) > 0:
            # 使用buffer(0)来清理几何问题
            boundary_polys['geometry'] = boundary_polys.geometry.buffer(0)

            # 使用第一个Polygon（通常是完整的行政区划）
            clip_boundary = gpd.GeoDataFrame(geometry=[boundary_polys.geometry.iloc[0]], crs=boundary_polys.crs)

            logger.info(f"使用第一个Polygon进行裁剪")
        else:
            logger.warning("行政区划文件中没有找到Polygon要素，使用完整栅格范围")
            clip_boundary = None

    # 创建渔网范围 - 始终使用栅格范围（确保正确对齐）
    first_raster = list(raster_files.values())[0]
    with rasterio.open(first_raster) as src:
        raster_bounds = src.bounds
        raster_crs = src.crs

    logger.info(f"使用栅格范围创建渔网: {raster_bounds}, CRS: {raster_crs}")
    bounds = raster_bounds
    crs = raster_crs

    # 1. 创建渔网
    logger.info("\n[步骤1/4] 创建渔网...")
    temp_fishnet_path = str(output_path / "generated_fishnet.shp")

    fishnet = _create_rectangular_grid(bounds, grid_size, crs)
    logger.info(f"创建矩形渔网: {len(fishnet)}个网格")

    # 裁剪渔网
    if clip_boundary is not None:
        # 确保边界与渔网在同一坐标系
        if clip_boundary.crs != fishnet.crs:
            logger.info(f"转换边界坐标系: {clip_boundary.crs} -> {fishnet.crs}")
            clip_boundary = clip_boundary.to_crs(fishnet.crs)

        try:
            # 使用intersect代替clip，可能更稳定
            fishnet['intersects'] = fishnet.intersects(clip_boundary.geometry.iloc[0])
            fishnet_clipped = fishnet[fishnet['intersects']].copy()
            fishnet_clipped = fishnet_clipped.drop(columns=['intersects'])
            logger.info(f"裁剪后网格数: {len(fishnet_clipped)}")

            # 如果裁剪后网格数为0，说明边界与渔网不重叠，使用完整渔网
            if len(fishnet_clipped) == 0:
                logger.warning("边界与渔网不重叠（0个网格），使用完整渔网范围")
                fishnet_clipped = fishnet
        except Exception as e:
            logger.warning(f"裁剪失败 ({e})，尝试使用clip方法")
            try:
                fishnet_clipped = gpd.clip(fishnet, clip_boundary)
                logger.info(f"clip裁剪后网格数: {len(fishnet_clipped)}")
                if len(fishnet_clipped) == 0:
                    logger.warning("clip结果为空，使用完整渔网")
                    fishnet_clipped = fishnet
            except Exception as e2:
                logger.warning(f"clip也失败 ({e2})，使用完整渔网")
                fishnet_clipped = fishnet
    else:
        fishnet_clipped = fishnet

    # 添加字段
    fishnet_clipped['UniqueID'] = range(1, len(fishnet_clipped) + 1)
    fishnet_clipped['Id'] = 0
    fishnet_clipped.to_file(temp_fishnet_path, encoding='utf-8')

    # 2. 提取栅格值
    logger.info("\n[步骤2/4] 提取栅格值...")
    extract_result = extract_raster_to_fishnet.invoke({
        "fishnet_path": temp_fishnet_path,
        "raster_paths": raster_files
    })

    # 3. 数据类型转换（与"郑州渔网7"保持一致）
    logger.info("\n[步骤3/4] 转换数据类型...")
    gdf = gpd.read_file(temp_fishnet_path)

    # 转换整数类型字段（与原始渔网一致）
    int_fields = ['地形', '不透水', '人口']
    for field in int_fields:
        if field in gdf.columns:
            gdf[field] = gdf[field].round().astype('int64')

    # 4. 保存最终渔网（对应ArcGIS的Export Data）
    logger.info("\n[步骤4/4] 保存最终渔网...")
    final_path = str(output_path / "fishnet_with_factors.shp")
    gdf.to_file(final_path, encoding='utf-8')

    logger.info(f"\n✅ 渔网生成完成: {final_path}")
    logger.info(f"   网格数: {len(gdf)}")
    logger.info(f"   因子: {', '.join(extract_result['factors'])}")
    logger.info(f"   坐标系: {gdf.crs}")

    return {
        "fishnet_path": final_path,
        "grid_count": len(gdf),
        "factors": extract_result['factors'],
        "crs": str(gdf.crs),
        "statistics": extract_result['statistics']
    }


@tool
def validate_fishnet_completeness(
    fishnet_path: str,
    required_factors: List[str] = None
) -> Dict:
    """
    验证渔网数据完整性

    检查：
    - 必需字段是否存在
    - 空值情况
    - 数据范围合理性

    Args:
        fishnet_path: 渔网路径
        required_factors: 必需的因子字段列表

    Returns:
        {
            "is_valid": bool,
            "missing_fields": List[str],
            "null_counts": Dict[str, int],
            "statistics": Dict[str, Dict]
        }
    """
    if required_factors is None:
        from config.gis_config import REQUIRED_FACTORS
        required_factors = REQUIRED_FACTORS

    logger.info(f"验证渔网完整性: {fishnet_path}")

    gdf = gpd.read_file(fishnet_path)

    # 检查字段
    missing_fields = [f for f in required_factors if f not in gdf.columns]
    logger.info(f"字段检查: 缺少{len(missing_fields)}个字段")

    # 空值统计
    null_counts = {}
    for field in required_factors:
        if field in gdf.columns:
            null_count = gdf[field].isna().sum()
            null_counts[field] = int(null_count)
            if null_count > 0:
                logger.warning(f"  {field}: {null_count}个空值")

    # 数据范围统计
    stats = {}
    for field in required_factors:
        if field in gdf.columns:
            # 过滤掉空值
            valid_data = gdf[field].dropna()
            if len(valid_data) > 0:
                stats[field] = {
                    "min": float(valid_data.min()),
                    "max": float(valid_data.max()),
                    "mean": float(valid_data.mean()),
                    "std": float(valid_data.std()),
                    "count": int(len(valid_data))
                }
            else:
                stats[field] = {
                    "min": None,
                    "max": None,
                    "mean": None,
                    "std": None,
                    "count": 0
                }

    is_valid = len(missing_fields) == 0

    logger.info(f"验证结果: {'通过' if is_valid else '失败'}")

    return {
        "is_valid": is_valid,
        "missing_fields": missing_fields,
        "null_counts": null_counts,
        "statistics": stats
    }
