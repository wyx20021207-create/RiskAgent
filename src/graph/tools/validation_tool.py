# -*- coding: utf-8 -*-
"""
验证与对比工具 - 比较全局 AHP 与分区 AHP 的效果
使用积水点数据验证两种方法的准确性

包含书稿 3.4 节的验证方法：
1. ROC & AUC 分析
2. SRC（成功率曲线）分析
3. 空间一致性检验
"""
from langchain_core.tools import tool
import numpy as np
import geopandas as gpd
import pandas as pd
from typing import Dict, List, Optional
import logging
from pathlib import Path
from sklearn.metrics import roc_curve, auc

logger = logging.getLogger(__name__)


@tool
def calculate_waterlogging_density(
    fishnet_path: str,
    water_points_path: str
) -> Dict:
    """
    计算每个渔网的积水点密度

    Args:
        fishnet_path: 渔网数据路径
        water_points_path: 积水点 CSV 路径

    Returns:
        每个渔网的积水点计数和密度
    """
    # 加载渔网
    gdf = gpd.read_file(fishnet_path)

    # 加载积水点
    if water_points_path.endswith('.csv'):
        # CSV 格式，需要转换为 GeoDataFrame
        df = pd.read_csv(water_points_path, encoding='utf-8')
        # 假设有 lng, lat 列
        geometry = gpd.points_from_xy(df['lng'], df['lat'])
        water_points = gpd.GeoDataFrame(df, geometry=geometry, crs='EPSG:4326')
    else:
        water_points = gpd.read_file(water_points_path)

    # 确保坐标系一致
    if water_points.crs != gdf.crs:
        water_points = water_points.to_crs(gdf.crs)

    # 空间连接：统计每个渔网的积水点数量
    joined = gpd.sjoin(water_points, gdf, how='inner', predicate='within')

    # 统计每个渔网的积水点数量
    water_counts = joined.groupby('index_right').size()
    gdf['water_count'] = 0
    gdf.loc[water_counts.index, 'water_count'] = water_counts.values

    # 计算密度（积水点数量/面积）
    gdf['water_density'] = gdf['water_count'] / (gdf.geometry.area / 1e6)  # 每平方公里

    return {
        'fishnet_with_water': gdf,
        'total_water_points': len(water_points),
        'grids_with_water': (gdf['water_count'] > 0).sum(),
        'total_grids': len(gdf)
    }


@tool
def validate_global_weights(
    fishnet_path: str,
    water_points_path: str,
    global_weights: Dict[str, float]
) -> Dict:
    """
    验证全局 AHP 权重的效果

    Args:
        fishnet_path: 渔网数据路径
        water_points_path: 积水点数据路径
        global_weights: 全局权重字典

    Returns:
        验证结果指标
    """
    # 计算积水密度
    result = calculate_waterlogging_density.invoke({
        "fishnet_path": fishnet_path,
        "water_points_path": water_points_path
    })
    gdf = result['fishnet_with_water']

    # 计算风险值（使用全局权重）
    factor_cols_map = {
        '地形高程': '地形',
        '不透水地表': '不透水',
        '植被覆盖': '植被',
        '地形湿度指数': '湿度',
        '人口密度': '人口',
        '道路密度': '道路'
    }

    # 标准化因子（0-1）
    gdf_norm = gdf.copy()
    for col in ['地形', '不透水', '植被', '湿度', '人口', '道路']:
        min_val = gdf[col].min()
        max_val = gdf[col].max()
        gdf_norm[f'{col}_norm'] = (gdf[col] - min_val) / (max_val - min_val + 1e-10)

    # 计算风险值
    gdf_norm['risk_value'] = 0
    for factor_name, weight in global_weights.items():
        col = factor_cols_map.get(factor_name)
        if col and f'{col}_norm' in gdf_norm.columns:
            gdf_norm['risk_value'] += weight * gdf_norm[f'{col}_norm']

    # 计算相关性
    from scipy.stats import spearmanr, pearsonr

    # 只分析有积水点的渔网
    grids_with_water = gdf_norm[gdf_norm['water_count'] > 0]
    grids_all = gdf_norm

    # Spearman 相关性
    spearman_corr, spearman_p = spearmanr(
        grids_all['risk_value'],
        grids_all['water_density']
    )

    # Pearson 相关性
    pearson_corr, pearson_p = pearsonr(
        grids_all['risk_value'],
        grids_all['water_density']
    )

    # 高风险区的积水点比例
    high_risk_threshold = grids_all['risk_value'].quantile(0.75)
    high_risk_grids = grids_all[grids_all['risk_value'] >= high_risk_threshold]
    high_risk_water_ratio = (high_risk_grids['water_count'] > 0).sum() / len(high_risk_grids)

    # 低风险区的积水点比例
    low_risk_threshold = grids_all['risk_value'].quantile(0.25)
    low_risk_grids = grids_all[grids_all['risk_value'] <= low_risk_threshold]
    low_risk_water_ratio = (low_risk_grids['water_count'] > 0).sum() / len(low_risk_grids)

    return {
        'spearman_correlation': float(spearman_corr),
        'spearman_p_value': float(spearman_p),
        'pearson_correlation': float(pearson_corr),
        'pearson_p_value': float(pearson_p),
        'high_risk_water_ratio': float(high_risk_water_ratio),
        'low_risk_water_ratio': float(low_risk_water_ratio),
        'grids_with_water': int(result['grids_with_water']),
        'total_grids': int(result['total_grids'])
    }


@tool
def validate_zonal_weights(
    fishnet_path: str,
    water_points_path: str,
    zone_assignments: List[int],
    zone_weights: Dict[str, Dict]
) -> Dict:
    """
    验证分区 AHP 权重的效果

    Args:
        fishnet_path: 渔网数据路径
        water_points_path: 积水点数据路径
        zone_assignments: 分区分配列表
        zone_weights: 各分区权重

    Returns:
        验证结果指标
    """
    # 计算积水密度
    result = calculate_waterlogging_density.invoke({
        "fishnet_path": fishnet_path,
        "water_points_path": water_points_path
    })
    gdf = result['fishnet_with_water']
    gdf = gdf.copy()
    gdf['zone'] = zone_assignments

    # 标准化因子
    for col in ['地形', '不透水', '植被', '湿度', '人口', '道路']:
        min_val = gdf[col].min()
        max_val = gdf[col].max()
        gdf[f'{col}_norm'] = (gdf[col] - min_val) / (max_val - min_val + 1e-10)

    # 为每个渔网计算风险值（使用其所属分区的权重）
    # 创建分区权重映射
    zone_weight_map = {}
    for zone_key, info in zone_weights.items():
        zone_id = info['zone_id']
        weights = list(info['exposure_weights']) + list(info['vulnerability_weights'])
        zone_weight_map[zone_id] = weights

    # 计算每个渔网的风险值
    gdf['risk_value'] = 0.0
    factor_cols = ['地形_norm', '不透水_norm', '植被_norm', '湿度_norm', '人口_norm', '道路_norm']

    for idx, row in gdf.iterrows():
        zone_id = row['zone']
        weights = zone_weight_map.get(zone_id, [1/6] * 6)

        risk = sum(w * row[col] for w, col in zip(weights, factor_cols))
        gdf.at[idx, 'risk_value'] = risk

    # 计算相关性
    from scipy.stats import spearmanr, pearsonr

    spearman_corr, spearman_p = spearmanr(gdf['risk_value'], gdf['water_density'])
    pearson_corr, pearson_p = pearsonr(gdf['risk_value'], gdf['water_density'])

    # 高风险区的积水点比例
    high_risk_threshold = gdf['risk_value'].quantile(0.75)
    high_risk_grids = gdf[gdf['risk_value'] >= high_risk_threshold]
    high_risk_water_ratio = (high_risk_grids['water_count'] > 0).sum() / len(high_risk_grids)

    # 低风险区的积水点比例
    low_risk_threshold = gdf['risk_value'].quantile(0.25)
    low_risk_grids = gdf[gdf['risk_value'] <= low_risk_threshold]
    low_risk_water_ratio = (low_risk_grids['water_count'] > 0).sum() / len(low_risk_grids)

    # 按分区统计
    zone_stats = {}
    for zone_id in np.unique(zone_assignments):
        zone_data = gdf[gdf['zone'] == zone_id]
        zone_corr, _ = spearmanr(zone_data['risk_value'], zone_data['water_density'])
        zone_stats[f'zone_{zone_id}'] = {
            'count': len(zone_data),
            'water_grids': (zone_data['water_count'] > 0).sum(),
            'correlation': float(zone_corr) if not np.isnan(zone_corr) else 0.0
        }

    return {
        'spearman_correlation': float(spearman_corr),
        'spearman_p_value': float(spearman_p),
        'pearson_correlation': float(pearson_corr),
        'pearson_p_value': float(pearson_p),
        'high_risk_water_ratio': float(high_risk_water_ratio),
        'low_risk_water_ratio': float(low_risk_water_ratio),
        'zone_statistics': zone_stats,
        'grids_with_water': int(result['grids_with_water']),
        'total_grids': int(result['total_grids'])
    }


@tool
def compare_global_vs_zonal(
    fishnet_path: str,
    water_points_path: str,
    global_weights: Dict[str, float],
    zone_assignments: List[int],
    zone_weights: Dict[str, Dict]
) -> Dict:
    """
    对比全局 AHP 与分区 AHP 的效果

    Args:
        fishnet_path: 渔网数据路径
        water_points_path: 积水点数据路径
        global_weights: 全局权重
        zone_assignments: 分区分配列表
        zone_weights: 各分区权重

    Returns:
        对比结果
    """
    logger.info("验证全局 AHP...")
    global_result = validate_global_weights.invoke({
        "fishnet_path": fishnet_path,
        "water_points_path": water_points_path,
        "global_weights": global_weights
    })

    logger.info("验证分区 AHP...")
    zonal_result = validate_zonal_weights.invoke({
        "fishnet_path": fishnet_path,
        "water_points_path": water_points_path,
        "zone_assignments": zone_assignments,
        "zone_weights": zone_weights
    })

    # 对比
    spearman_improvement = (
        zonal_result['spearman_correlation'] - global_result['spearman_correlation']
    )
    pearson_improvement = (
        zonal_result['pearson_correlation'] - global_result['pearson_correlation']
    )

    # 判断哪种方法更好
    better_method = "zonal" if spearman_improvement > 0 else "global"
    if abs(spearman_improvement) < 0.01:
        better_method = "similar"

    return {
        'global_ahp': global_result,
        'zonal_ahp': zonal_result,
        'comparison': {
            'spearman_improvement': float(spearman_improvement),
            'pearson_improvement': float(pearson_improvement),
            'better_method': better_method,
            'improvement_percentage': float(
                spearman_improvement / abs(global_result['spearman_correlation']) * 100
                if global_result['spearman_correlation'] != 0 else 0
            )
        }
    }


# ============================================================
# 书稿 3.4 节验证方法
# ============================================================

@tool
def calculate_spatial_accuracy(
    gdf: gpd.GeoDataFrame,
    water_points_path: str,
    high_risk_threshold: float = None,
    very_high_risk_threshold: float = None
) -> Dict:
    """
    计算空间一致性准确率（书稿 3.4.2）

    统计历史积水点落在高风险/极高风险区的比例

    Args:
        gdf: 带风险值的渔网数据（需包含 RiskScore 列）
        water_points_path: 历史积水点 CSV 路径
        high_risk_threshold: 高风险阈值（如果为None，使用自然断点法计算）
        very_high_risk_threshold: 极高风险阈值（如果为None，使用自然断点法计算）

    Returns:
        {
            "total_water_points": 总积水点数,
            "high_risk_points": 落在高风险区的积水点数,
            "accuracy": 准确率,
            "high_risk_area_ratio": 高风险区面积占比,
            "very_high_risk_area_ratio": 极高风险区面积占比,
            "very_high_risk_points_ratio": 极高风险区的积水点占比
        }
    """
    # 使用自然断点法计算阈值（与风险等级划分一致）
    if high_risk_threshold is None or very_high_risk_threshold is None:
        try:
            import mapclassify as mc
            classifier = mc.NaturalBreaks(gdf['RiskScore'], k=5)
            bins = classifier.bins.tolist()
            # 高风险阈值 = 第3个断点（等级4的起点）
            # 极高风险阈值 = 第4个断点（等级5的起点）
            if high_risk_threshold is None:
                high_risk_threshold = bins[2]  # 等级3以上
            if very_high_risk_threshold is None:
                very_high_risk_threshold = bins[3]  # 等级4以上
        except ImportError:
            logger.warning("mapclassify 未安装，使用固定阈值 0.4 和 0.6")
            if high_risk_threshold is None:
                high_risk_threshold = 0.4
            if very_high_risk_threshold is None:
                very_high_risk_threshold = 0.6

    logger.info(f"空间一致性检验阈值: 高风险>={high_risk_threshold:.4f}, 极高风险>={very_high_risk_threshold:.4f}")

    # 1. 计算高风险区域面积占比
    high_risk_gdf = gdf[gdf['RiskScore'] >= high_risk_threshold]
    very_high_risk_gdf = gdf[gdf['RiskScore'] >= very_high_risk_threshold]

    high_risk_area = high_risk_gdf.geometry.area.sum() / 1e6  # km²
    very_high_risk_area = very_high_risk_gdf.geometry.area.sum() / 1e6  # km²
    total_area = gdf.geometry.area.sum() / 1e6  # km²

    high_risk_area_ratio = high_risk_area / total_area if total_area > 0 else 0
    very_high_risk_area_ratio = very_high_risk_area / total_area if total_area > 0 else 0

    # 2. 加载历史积水点
    wp_df = pd.read_csv(water_points_path)
    total_points = len(wp_df)

    # 3. 将积水点转换为 GeoDataFrame 并匹配到渔网
    from shapely.geometry import Point
    wp_gdf = gpd.GeoDataFrame(
        wp_df,
        geometry=[Point(xy) for xy in zip(wp_df['lng'], wp_df['lat'])],
        crs='EPSG:4326'
    )

    # 转换到渔网的坐标系
    if gdf.crs and gdf.crs != 'EPSG:4326':
        wp_gdf = wp_gdf.to_crs(gdf.crs)

    # 4. 空间连接：判断每个积水点落在哪个风险等级的网格中
    joined = gpd.sjoin(wp_gdf, gdf, how='inner', predicate='intersects')

    # 5. 统计落在高风险/极高风险区的积水点数量
    high_risk_points = len(joined[joined['RiskScore'] >= high_risk_threshold])
    very_high_risk_points = len(joined[joined['RiskScore'] >= very_high_risk_threshold])

    # 计算准确率
    accuracy = high_risk_points / total_points if total_points > 0 else 0
    very_high_points_ratio = very_high_risk_points / total_points if total_points > 0 else 0

    logger.info(f"空间一致性检验：")
    logger.info(f"  总积水点数: {total_points}")
    logger.info(f"  落入高风险区(≥{high_risk_threshold})的积水点: {high_risk_points} ({accuracy*100:.2f}%)")
    logger.info(f"  落入极高风险区(≥0.8)的积水点: {very_high_risk_points} ({very_high_points_ratio*100:.2f}%)")
    logger.info(f"  高风险区面积占比: {high_risk_area_ratio*100:.2f}%")
    logger.info(f"  极高风险区面积占比: {very_high_risk_area_ratio*100:.2f}%")

    return {
        "total_water_points": total_points,
        "high_risk_points": high_risk_points,
        "accuracy": accuracy,
        "high_risk_area_ratio": high_risk_area_ratio,
        "very_high_risk_area_ratio": very_high_risk_area_ratio,
        "very_high_risk_points_ratio": very_high_points_ratio,
        "very_high_risk_points": very_high_risk_points
    }


@tool
def calculate_roc_auc(
    gdf: gpd.GeoDataFrame,
    water_points_path: str
) -> Dict:
    """
    计算 ROC 曲线和 AUC 值（书稿 3.4.1）

    Args:
        gdf: 带风险值的渔网数据
        water_points_path: 历史积水点 CSV 路径

    Returns:
        {
            "auc": AUC 值,
            "fpr": 假阳性率数组,
            "tpr": 真阳性率数组,
            "thresholds": 阈值数组
        }
    """
    # 加载积水点
    wp_df = pd.read_csv(water_points_path)

    from shapely.geometry import Point
    wp_gdf = gpd.GeoDataFrame(
        wp_df,
        geometry=[Point(xy) for xy in zip(wp_df['lng'], wp_df['lat'])],
        crs='EPSG:4326'
    )

    # 转换坐标系
    if gdf.crs and gdf.crs != 'EPSG:4326':
        wp_gdf = wp_gdf.to_crs(gdf.crs)

    # 空间连接：获取每个积水点所在网格的风险值
    joined = gpd.sjoin(wp_gdf, gdf[['RiskScore', 'geometry']], how='inner', predicate='intersects')
    point_risk_values = joined['RiskScore'].values

    # 创建标签：积水点为正样本(1)，所有网格为负样本(0)
    gdf_copy = gdf.copy()
    gdf_copy['has_water'] = 0
    gdf_copy.loc[gdf_copy.index.isin(joined.index_right), 'has_water'] = 1

    # 准备数据
    y_true = gdf_copy['has_water'].values
    y_scores = gdf_copy['RiskScore'].values

    # 计算 ROC 曲线
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    logger.info(f"ROC & AUC 分析：")
    logger.info(f"  AUC 值: {roc_auc:.4f}")
    logger.info(f"  正样本数（有积水点的网格）: {sum(y_true)}")
    logger.info(f"  总网格数: {len(y_true)}")

    return {
        "auc": roc_auc,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist()
    }


@tool
def calculate_src(
    gdf: gpd.GeoDataFrame,
    water_points_path: str
) -> Dict:
    """
    计算成功率曲线（SRC）及其面积（书稿 3.4.1）

    SRC 曲线用于评估风险结果对历史事件的解释力。
    横坐标：按风险由高到低排列的累积面积占比
    纵坐标：覆盖的历史积水点累积占比

    Args:
        gdf: 带风险值的渔网数据
        water_points_path: 历史积水点 CSV 路径

    Returns:
        {
            "src_area": SRC 曲线下面积,
            "cumulative_area_ratios": 累积面积占比数组,
            "cumulative_point_ratios": 累积水点占比数组
        }
    """
    # 1. 按风险值降序排序，保留原始索引
    gdf_sorted = gdf.sort_values('RiskScore', ascending=False).reset_index()

    # 2. 计算累积面积占比
    gdf_sorted['area'] = gdf_sorted.geometry.area / 1e6  # km²
    gdf_sorted['cumulative_area'] = gdf_sorted['area'].cumsum()
    total_area = gdf_sorted['area'].sum()
    gdf_sorted['cumulative_area_ratio'] = gdf_sorted['cumulative_area'] / total_area

    # 3. 加载积水点并匹配
    wp_df = pd.read_csv(water_points_path)
    from shapely.geometry import Point
    wp_gdf = gpd.GeoDataFrame(
        wp_df,
        geometry=[Point(xy) for xy in zip(wp_df['lng'], wp_df['lat'])],
        crs='EPSG:4326'
    )

    if gdf.crs and gdf.crs != 'EPSG:4326':
        wp_gdf = wp_gdf.to_crs(gdf.crs)

    # 4. 统计每个网格的积水点数量
    joined = gpd.sjoin(wp_gdf, gdf_sorted[['index', 'RiskScore', 'geometry']], how='inner', predicate='intersects')
    point_counts = joined.groupby('index_right').size().reset_index(name='point_count')

    # 5. 将积水点数量合并回排序后的渔网
    gdf_sorted['point_count'] = 0
    gdf_sorted.loc[point_counts['index_right'], 'point_count'] = point_counts['point_count'].values

    # 6. 计算累积积水点占比
    gdf_sorted['cumulative_points'] = gdf_sorted['point_count'].cumsum()
    total_points = gdf_sorted['point_count'].sum()
    gdf_sorted['cumulative_point_ratio'] = gdf_sorted['cumulative_points'] / total_points if total_points > 0 else 0

    # 7. 计算 SRC 曲线下面积（使用梯形法则）
    x = gdf_sorted['cumulative_area_ratio'].values
    y = gdf_sorted['cumulative_point_ratio'].values
    src_area = np.trapz(y, x)

    logger.info(f"SRC 分析：")
    logger.info(f"  SRC 曲线下面积: {src_area:.4f}")
    logger.info(f"  总积水点数: {total_points}")

    return {
        "src_area": src_area,
        "cumulative_area_ratios": x.tolist(),
        "cumulative_point_ratios": y.tolist()
    }


@tool
def run_full_validation(
    fishnet_path: str,
    water_points_path: str,
    output_dir: str = "data/output"
) -> Dict:
    """
    运行完整验证（书稿 3.4 节）

    包括：
    1. ROC & AUC 分析
    2. SRC 曲线分析
    3. 空间一致性检验

    Args:
        fishnet_path: 带风险值的渔网数据路径
        water_points_path: 历史积水点 CSV 路径
        output_dir: 输出目录

    Returns:
        完整的验证结果字典
    """
    logger.info("=" * 60)
    logger.info("开始模型性能验证（书稿 3.4 节）")
    logger.info("=" * 60)

    # 加载渔网数据
    gdf = gpd.read_file(fishnet_path)

    results = {}

    # 1. ROC & AUC
    logger.info("\n[1/3] ROC & AUC 分析...")
    roc_result = calculate_roc_auc.invoke({
        "gdf": gdf,
        "water_points_path": water_points_path
    })
    results['roc_auc'] = roc_result

    # 2. SRC 曲线
    logger.info("\n[2/3] SRC 曲线分析...")
    src_result = calculate_src.invoke({
        "gdf": gdf,
        "water_points_path": water_points_path
    })
    results['src'] = src_result

    # 3. 空间一致性检验
    logger.info("\n[3/3] 空间一致性检验...")
    spatial_result = calculate_spatial_accuracy.invoke({
        "gdf": gdf,
        "water_points_path": water_points_path
    })
    results['spatial_accuracy'] = spatial_result

    # 打印汇总
    logger.info("\n" + "=" * 60)
    logger.info("验证结果汇总")
    logger.info("=" * 60)
    logger.info(f"1. ROC AUC: {roc_result['auc']:.4f}")
    logger.info(f"2. SRC 曲线下面积: {src_result['src_area']:.4f}")
    logger.info(f"3. 空间一致性准确率: {spatial_result['accuracy']*100:.2f}%")
    logger.info(f"   - 极高风险区(≥0.8)面积占比: {spatial_result['very_high_risk_area_ratio']*100:.2f}%")
    logger.info(f"   - 极高风险区积水点占比: {spatial_result['very_high_risk_points_ratio']*100:.2f}%")
    logger.info("=" * 60)

    # 保存结果到 JSON
    import json
    json_path = f"{output_dir}/validation_results.json"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"\n验证结果已保存到: {json_path}")

    return results
