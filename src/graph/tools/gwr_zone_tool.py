# -*- coding: utf-8 -*-
"""
GWR 空间分区工具 - 基于 GWR 思想的无监督空间聚类
不依赖积水点数据，仅基于因子特征进行空间分区
"""
from langchain_core.tools import tool
import numpy as np
import geopandas as gpd
from pathlib import Path
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from scipy.spatial.distance import pdist, squareform
from typing import Dict, List, Optional, Tuple
import logging

# 随机种子，确保可重复性
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

logger = logging.getLogger(__name__)

# 默认因子列
DEFAULT_FACTOR_COLS = ['地形', '不透水', '植被', '湿度', '人口', '道路', '雨量']


def _calculate_spatial_weights(coords: np.ndarray, bandwidth: float) -> np.ndarray:
    """
    计算空间权重矩阵（高斯核函数）

    Args:
        coords: 坐标数组 (n, 2)
        bandwidth: 带宽（米）

    Returns:
        权重矩阵 (n, n)
    """
    # 计算欧氏距离矩阵
    dist_matrix = squareform(pdist(coords, metric='euclidean'))

    # 高斯核函数
    W = np.exp(-0.5 * (dist_matrix / bandwidth) ** 2)

    return W


def _calculate_local_features(
    X: np.ndarray,
    W: np.ndarray
) -> np.ndarray:
    """
    计算邻域特征（GWR 思想）

    对于每个点，计算其空间邻域的加权平均特征

    Args:
        X: 标准化后的特征矩阵 (n, p)
        W: 空间权重矩阵 (n, n)

    Returns:
        邻域特征矩阵 (n, p)
    """
    n, p = X.shape
    local_features = np.zeros((n, p))

    for i in range(n):
        # 获取点 i 的空间权重
        weights = W[i]

        # 归一化权重
        weights = weights / (weights.sum() + 1e-10)

        # 加权平均邻域特征
        local_features[i] = (X * weights[:, np.newaxis]).sum(axis=0)

    return local_features


def _find_optimal_zones(
    X_combined: np.ndarray,
    min_zones: int = 3,
    max_zones: int = 10,
    sample_size: int = 10000  # 增加采样大小，10000以下基本不采样
) -> int:
    """
    自动确定最优分区数量

    使用轮廓系数 (Silhouette Score) 和 Calinski-Harabasz 指数综合评估

    Args:
        X_combined: 组合特征矩阵
        min_zones: 最小分区数
        max_zones: 最大分区数
        sample_size: 采样大小（加速计算）

    Returns:
        最优分区数量
    """
    logger.info(f"自动确定最优分区数量 (范围: {min_zones}-{max_zones})...")

    # 如果数据量过大，进行采样（使用固定随机种子）
    if len(X_combined) > sample_size:
        rng = np.random.RandomState(RANDOM_SEED)
        indices = rng.choice(len(X_combined), sample_size, replace=False)
        X_sample = X_combined[indices]
        logger.info(f"数据量较大({len(X_combined)})，使用采样({sample_size})进行评估")
    else:
        X_sample = X_combined

    scores = []

    for n in range(min_zones, max_zones + 1):
        # 执行聚类
        clustering = AgglomerativeClustering(
            n_clusters=n,
            linkage='ward'
        )
        labels = clustering.fit_predict(X_sample)

        # 计算轮廓系数（范围 -1 到 1，越大越好）
        sil_score = silhouette_score(X_sample, labels)

        # 计算 Calinski-Harabasz 指数（越大越好）
        ch_score = calinski_harabasz_score(X_sample, labels)

        # 综合评分（归一化后加权）
        scores.append({
            'n_zones': n,
            'silhouette': sil_score,
            'ch': ch_score
        })

        logger.info(f"  n={n}: 轮廓系数={sil_score:.3f}, CH指数={ch_score:.1f}")

    # 选择轮廓系数最大的分区数
    best = max(scores, key=lambda x: x['silhouette'])
    optimal_zones = best['n_zones']

    logger.info(f"✓ 最优分区数量: {optimal_zones} (轮廓系数={best['silhouette']:.3f})")

    return optimal_zones


def _get_zone_number_name(zone_id: int) -> str:
    """
    获取分区编号名称（客观命名，不推断类型）

    Args:
        zone_id: 分区ID

    Returns:
        分区名称，如"分区1"、"分区2"等
    """
    return f"分区{zone_id + 1}"


def _create_zone_visualization(
    gdf: gpd.GeoDataFrame,
    zones: np.ndarray,
    fishnet_path: str,
    output_dir: str = "data/output"
) -> str:
    """
    生成分区可视化地图

    Args:
        gdf: 带分区标签的渔网数据
        zones: 分区分配数组
        fishnet_path: 原始渔网路径

    Returns:
        保存的地图路径
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.colors import ListedColormap

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建画布
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # 1. 分区地图
        n_zones = len(np.unique(zones))
        cmap = plt.cm.Set3(np.linspace(0, 1, n_zones))

        gdf.plot(column='zone', cmap='Set3', categorical=True,
                legend=True, ax=axes[0], edgecolor='gray', linewidth=0.1)

        axes[0].set_title('空间分区结果', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('经度')
        axes[0].set_ylabel('纬度')
        axes[0].grid(True, alpha=0.3)

        # 添加分区标签（使用代表性点而非 centroid.mean()）
        for zone_id in np.unique(zones):
            zone_data = gdf[gdf['zone'] == zone_id]
            # 取第一个网格的中心点作为标签位置
            label_point = zone_data.geometry.iloc[0].centroid
            axes[0].text(label_point.x, label_point.y, f'  {zone_id + 1}',
                        fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

        # 2. 分区统计表格
        axes[1].axis('off')

        # 计算各分区统计
        zone_stats = []
        for zone_id in sorted(np.unique(zones)):
            zone_data = gdf[gdf['zone'] == zone_id]
            stats = {
                '分区': f'分区{zone_id + 1}',
                '网格数': len(zone_data),
                '占比': f'{len(zone_data)/len(gdf)*100:.1f}%',
                '地形(m)': f'{zone_data["地形"].mean():.0f}',
                '不透水(%)': f'{zone_data["不透水"].mean():.0f}',
                '人口': f'{zone_data["人口"].mean():.0f}',
                '道路': f'{zone_data["道路"].mean():.1f}'
            }
            zone_stats.append(stats)

        # 创建表格
        table_data = [[stats['分区'], stats['网格数'], stats['占比'],
                       stats['地形(m)'], stats['不透水(%)'], stats['人口'], stats['道路']]
                      for stats in zone_stats]

        table = axes[1].table(cellText=table_data,
                             colLabels=['分区', '网格数', '占比', '地形(m)', '不透水(%)', '人口', '道路'],
                             cellLoc='center', loc='center',
                             colWidths=[0.12, 0.12, 0.12, 0.15, 0.15, 0.17, 0.17])

        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)

        # 设置表头样式
        for i in range(len(table_data[0])):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')

        # 设置斑马纹
        for i in range(1, len(zone_stats) + 1):
            for j in range(len(table_data[0])):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')

        axes[1].set_title('分区特征统计', fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout()

        # 保存图片
        output_path = Path(output_dir) / 'zone_map.png'
        output_path.parent.mkdir(parents=True, exist_ok=True)

        plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"分区可视化地图已保存: {output_path}")
        return str(output_path)

    except ImportError:
        logger.warning("matplotlib 未安装，跳过分区可视化")
        return None
    except Exception as e:
        logger.warning(f"生成分区可视化失败: {e}")
        return None


@tool
def create_gwr_zones(
    fishnet_path: str,
    n_zones: int = None,
    bandwidth: float = 5000,
    feature_cols: Optional[List[str]] = None,
    output_dir: str = "data/output",
    auto_zones: bool = True,
    min_zones: int = 3,
    max_zones: int = 10
) -> Dict:
    """
    基于 GWR 思想的空间分区（无监督聚类）

    不依赖积水点数据，仅基于因子特征进行空间分区。

    核心思想：
    1. 使用空间权重矩阵捕捉局部邻域特征
    2. 组合原始特征和邻域特征进行聚类
    3. 产生连续、紧凑的空间分区

    Args:
        fishnet_path: 渔网数据路径 (.shp)
        n_zones: 分区数量 (None=自动确定, 默认None)
        bandwidth: 空间带宽，单位米 (默认 5000)
        feature_cols: 用于聚类的特征列 (默认使用所有因子)
        output_dir: 输出目录 (默认 "data/output")
        auto_zones: 是否自动确定分区数量 (默认 True)
        min_zones: 自动分区时的最小值 (默认 3)
        max_zones: 自动分区时的最大值 (默认 10)

    Returns:
        {
            "zone_summary": dict,        # 各分区特征摘要
            "zone_assignments": list,    # 每个渔网的分区ID
            "n_zones": int,              # 分区数量
            "zoned_shp_path": str        # 带分区标签的渔网路径
        }
    """
    logger.info(f"开始 GWR 空间分区: n_zones={n_zones}, bandwidth={bandwidth}m")

    # 1. 加载渔网数据
    gdf = gpd.read_file(fishnet_path)
    logger.info(f"加载渔网数据: {len(gdf)} 个网格")

    # 使用默认因子列
    if feature_cols is None:
        feature_cols = DEFAULT_FACTOR_COLS

    # 检查所有列是否存在
    missing_cols = [col for col in feature_cols if col not in gdf.columns]
    if missing_cols:
        raise ValueError(f"渔网数据缺少以下列: {missing_cols}")

    # 2. 标准化特征
    X_raw = gdf[feature_cols].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)
    logger.info(f"使用 {len(feature_cols)} 个特征进行聚类")

    # 3. 计算坐标和空间权重
    coords = np.column_stack([
        gdf.geometry.centroid.x.values,
        gdf.geometry.centroid.y.values
    ])

    logger.info("计算空间权重矩阵...")
    W = _calculate_spatial_weights(coords, bandwidth)

    # 4. 计算邻域特征（GWR 思想）
    logger.info("计算邻域特征...")
    local_features = _calculate_local_features(X, W)

    # 5. 组合特征
    X_combined = np.hstack([X, local_features])

    # 6. 确定分区数量
    if n_zones is None and auto_zones:
        n_zones = _find_optimal_zones(X_combined, min_zones, max_zones)
    elif n_zones is None:
        n_zones = 5  # 默认值
        logger.info(f"使用默认分区数量: {n_zones}")

    # 7. 空间聚类
    logger.info(f"执行 Agglomerative 层次聚类 (n_clusters={n_zones})...")
    clustering = AgglomerativeClustering(
        n_clusters=n_zones,
        linkage='ward'
    )
    zones = clustering.fit_predict(X_combined)

    # 8. 添加到 GeoDataFrame
    gdf = gdf.copy()
    gdf['zone'] = zones

    # 9. 分析每个分区的特征
    logger.info("分析分区特征...")
    zone_summary = {}

    for zone_id in sorted(np.unique(zones)):
        zone_mask = zones == zone_id
        zone_data = gdf[zone_mask]

        # 计算分区特征
        mean_elevation = float(zone_data['地形'].mean())
        mean_impervious = float(zone_data['不透水'].mean())
        mean_population = float(zone_data['人口'].mean())

        # 客观命名：分区1、分区2...
        zone_name = _get_zone_number_name(zone_id)

        zone_summary[f'zone_{zone_id}'] = {
            'zone_id': int(zone_id),
            'zone_name': zone_name,
            'count': int(len(zone_data)),
            'percentage': float(len(zone_data) / len(gdf) * 100),
            # 孕灾环境因子
            'mean_elevation': mean_elevation,
            'std_elevation': float(zone_data['地形'].std()),
            'mean_impervious': mean_impervious,
            'std_impervious': float(zone_data['不透水'].std()),
            'mean_vegetation': float(zone_data['植被'].mean()),
            'std_vegetation': float(zone_data['植被'].std()),
            'mean_twi': float(zone_data['湿度'].mean()),
            'std_twi': float(zone_data['湿度'].std()),
            # 脆弱性因子
            'mean_population': mean_population,
            'std_population': float(zone_data['人口'].std()),
            'mean_road': float(zone_data['道路'].mean()),
            'std_road': float(zone_data['道路'].std()),
            # 降雨因子
            'mean_rainfall': float(zone_data['雨量'].mean()),
            'std_rainfall': float(zone_data['雨量'].std()),
            # 空间特征
            'centroid': {
                'x': float(zone_data.geometry.centroid.x.mean()),
                'y': float(zone_data.geometry.centroid.y.mean())
            }
        }

        logger.info(f"  {zone_name}: "
                   f"{len(zone_data)} 网格 ({len(zone_data)/len(gdf)*100:.1f}%) "
                   f"[地形={mean_elevation:.1f}m, 不透水={mean_impervious:.1%}, 人口={mean_population:.0f}]")

    # 9. 保存带分区标签的渔网
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    zoned_shp_path = str(output_path / 'fishnet_zoned.shp')
    gdf.to_file(zoned_shp_path, encoding='utf-8')
    logger.info(f"保存带分区标签的渔网: {zoned_shp_path}")

    # 10. 生成分区可视化地图
    zone_map_path = _create_zone_visualization(gdf, zones, fishnet_path, output_dir)

    return {
        'zone_summary': zone_summary,
        'zone_assignments': zones.tolist(),
        'n_zones': n_zones,
        'zoned_shp_path': zoned_shp_path,
        'zone_map_path': zone_map_path
    }


@tool
def analyze_zone_characteristics(
    fishnet_path: str,
    zone_assignments: List[int],
    feature_cols: Optional[List[str]] = None
) -> Dict:
    """
    分析每个分区的详细特征

    Args:
        fishnet_path: 渔网数据路径
        zone_assignments: 分区分配列表
        feature_cols: 要分析的特征列

    Returns:
        各分区的详细特征统计
    """
    gdf = gpd.read_file(fishnet_path)
    gdf = gdf.copy()
    gdf['zone'] = zone_assignments

    if feature_cols is None:
        feature_cols = DEFAULT_FACTOR_COLS

    analysis = {}

    for zone_id in sorted(np.unique(zone_assignments)):
        zone_data = gdf[gdf['zone'] == zone_id]

        zone_analysis = {
            'zone_id': int(zone_id),
            'count': len(zone_data),
            'statistics': {},
            'spatial': {}
        }

        # 统计特征
        for col in feature_cols:
            if col in zone_data.columns:
                zone_analysis['statistics'][col] = {
                    'min': float(zone_data[col].min()),
                    'max': float(zone_data[col].max()),
                    'mean': float(zone_data[col].mean()),
                    'std': float(zone_data[col].std()),
                    'median': float(zone_data[col].median())
                }

        # 空间特征
        zone_analysis['spatial'] = {
            'area_km2': float(zone_data.geometry.area.sum() / 1e6),
            'centroid': {
                'lon': float(zone_data.geometry.centroid.x.mean()),
                'lat': float(zone_data.geometry.centroid.y.mean())
            },
            'bounds': {
                'min_x': float(zone_data.total_bounds[0]),
                'min_y': float(zone_data.total_bounds[1]),
                'max_x': float(zone_data.total_bounds[2]),
                'max_y': float(zone_data.total_bounds[3])
            }
        }

        # 紧凑度（面积/凸包面积）
        try:
            convex_hull_area = zone_data.unary_union.convex_hull.area
            zone_analysis['spatial']['compactness'] = float(
                zone_data.geometry.area.sum() / convex_hull_area
            )
        except Exception:
            zone_analysis['spatial']['compactness'] = None

        analysis[f'zone_{zone_id}'] = zone_analysis

    return analysis
