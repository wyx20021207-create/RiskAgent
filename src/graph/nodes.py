# -*- coding: utf-8 -*-
"""
LangGraph 节点函数 - 分区AHP风险评估
"""
import sys
import json
import logging
from langchain_core.messages import AIMessage
from pathlib import Path
import pandas as pd
import numpy as np

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.graph.state import RiskAssessmentState
from src.graph.tools.gwr_zone_tool import create_gwr_zones
from src.chains.ahp_chain import run_ahp_scoring
from config.path_config import get_output_path, OUTPUT_FILES

logger = logging.getLogger(__name__)


def create_zones_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """空间分区节点"""
    logger.info("=== 节点: create_zones ===")

    # 执行 GWR 空间分区（自动确定最优分区数量）
    zone_result = create_gwr_zones.invoke({
        "fishnet_path": state["fishnet_path"],
        "bandwidth": 5000,  # 5km 带宽
        "output_dir": state["output_dir"]
    })

    # 保存分区结果
    state["zones"] = zone_result["zone_summary"]
    state["zone_assignments"] = zone_result["zone_assignments"]
    state["zoned_shp_path"] = zone_result["zoned_shp_path"]

    # 生成分区摘要消息
    zone_summary_text = "\n".join([
        f"  • 分区 {info['zone_id']} ({info['zone_name']}): "
        f"{info['count']} 网格 ({info['percentage']:.1f}%)"
        for info in state["zones"].values()
    ])

    state["messages"].append(AIMessage(
        content=f"🗺️ 空间分区完成\n" +
                 f"  • 分区数量: {zone_result['n_zones']}\n" +
                 f"  • 总网格数: {len(state['zone_assignments'])}\n" +
                 zone_summary_text
    ))

    return state


def _generate_zone_context(zone_name: str, zone_info: dict) -> str:
    """
    智能生成分区特定的提示词

    根据分区特征动态生成有针对性的权重调整建议
    """
    # 提取关键特征值
    elev = zone_info['mean_elevation']
    impervious = zone_info['mean_impervious'] * 100  # 转换为百分比
    vegetation = zone_info['mean_vegetation']
    population = zone_info['mean_population']
    std_elev = zone_info['std_elevation']

    # 生成针对性建议
    suggestions = []

    # 地形因子分析
    if elev > 200:
        suggestions.append("• 高海拔区域，地形因子应赋予最高权重")
    elif elev < 50:
        suggestions.append("• 低洼区域，地形因子应赋予较高权重")
    else:
        suggestions.append("• 地形中等，地形因子保持中等权重")

    # 不透水地表分析
    if impervious > 80:
        suggestions.append(f"• 不透水占比极高（{impervious:.0f}%），不透水因子应赋予最高权重")
    elif impervious < 20:
        suggestions.append(f"• 不透水占比较低（{impervious:.0f}%），不透水因子赋予较低权重")
    else:
        suggestions.append(f"• 不透水占比中等（{impervious:.0f}%），不透水因子保持中等权重")

    # 人口密度分析
    if population > 5000:
        suggestions.append(f"• 人口密度极高（{population:.0f}人/km²），人口因子应赋予最高权重")
    elif population < 100:
        suggestions.append(f"• 人口稀少（{population:.0f}人/km²），人口因子赋予较低权重")

    # 生成完整提示词
    zone_context = f"""

【分区特定信息】
{zone_name} 的实际测量特征值：
- 地形高程：{zone_info['mean_elevation']:.1f}m
- 不透水地表：{zone_info['mean_impervious']:.1f}%
- 人口密度：{zone_info['mean_population']:.0f}人/km²

【权重分配建议】
{chr(10).join(suggestions)}

请在构造判断矩阵时参考以上建议。
"""

    return zone_context


def _initialize_sampling_state(state: RiskAssessmentState) -> RiskAssessmentState:
    """初始化循环 AHP 采样的状态变量"""
    zones = state["zones"]
    zone_keys = list(zones.keys())

    state["current_zone_index"] = 0
    state["zone_sample_weights"] = {zk: [] for zk in zone_keys}
    state["zone_sample_counts"] = {zk: 0 for zk in zone_keys}
    state["target_samples_per_zone"] = 5
    state["max_attempts_per_zone"] = 20
    state["current_zone_attempts"] = 0

    logger.info(f"初始化采样状态: {len(zone_keys)} 个分区, 每区 {state['target_samples_per_zone']} 个有效样本")
    return state


def _calculate_average_weights(sample_weights: list) -> dict:
    """
    计算多个有效样本的平均权重

    Args:
        sample_weights: 有效样本列表，每个包含 exposure_weights, vulnerability_weights

    Returns:
        平均后的权重字典
    """
    n_samples = len(sample_weights)
    if n_samples == 0:
        raise ValueError("没有有效样本可用于计算平均权重")

    # 提取所有权重数组
    exp_weights_list = [np.array(s['exposure_weights']) for s in sample_weights]
    vul_weights_list = [np.array(s['vulnerability_weights']) for s in sample_weights]

    # 计算平均值
    avg_exp_weights = np.mean(exp_weights_list, axis=0)
    avg_vul_weights = np.mean(vul_weights_list, axis=0)

    # 归一化（确保权重和为 1）
    avg_exp_weights = avg_exp_weights / avg_exp_weights.sum()
    avg_vul_weights = avg_vul_weights / avg_vul_weights.sum()

    # 计算标准差（用于评估一致性）
    exp_std = np.std(exp_weights_list, axis=0)
    vul_std = np.std(vul_weights_list, axis=0)

    # 计算平均 CR
    avg_combined_cr = np.mean([s['combined_cr'] for s in sample_weights])

    return {
        'exposure_weights': avg_exp_weights.tolist(),
        'vulnerability_weights': avg_vul_weights.tolist(),
        'exposure_std': exp_std.tolist(),
        'vulnerability_std': vul_std.tolist(),
        'combined_cr': avg_combined_cr,
        'sample_count': n_samples
    }


def zone_ahp_scoring_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """分区 AHP 打分节点（循环版本 - 单次处理一个分区的一个样本）"""
    logger.info("=== 节点: zone_ahp_scoring (循环模式) ===")

    # 首次进入时初始化采样状态
    if state.get("zone_sample_weights") is None:
        state = _initialize_sampling_state(state)

    # 获取当前分区信息
    current_idx = state["current_zone_index"]
    zone_keys = list(state["zones"].keys())
    current_zone_key = zone_keys[current_idx]
    zone_info = state["zones"][current_zone_key]

    zone_id = zone_info['zone_id']
    zone_name = zone_info['zone_name']
    current_attempts = state.get("current_zone_attempts", 0)

    logger.info(f"处理分区 {zone_id} ({zone_name}) - 尝试 #{current_attempts + 1}")

    # 构造分区特定的提示词
    zone_context = _generate_zone_context(zone_name, zone_info)

    # 运行 LLM-AHP
    llm_output = run_ahp_scoring(
        user_description=state["user_description"] + zone_context
    )

    # 解析权重
    if "```json" in llm_output:
        json_start = llm_output.find("```json") + 7
        json_end = llm_output.find("```", json_start)
        json_str = llm_output[json_start:json_end].strip()
    else:
        json_str = llm_output.strip()

    ahp_json = json.loads(json_str)

    # 一致性检验
    from src.graph.tools.consistency_tool import check_consistency

    exp_matrix = ahp_json["exposure_ahp"]["matrix"]
    vul_matrix = ahp_json["vulnerability_ahp"]["matrix"]

    result = check_consistency.invoke({
        "exposure_matrix": exp_matrix,
        "vulnerability_matrix": vul_matrix
    })

    # 检查 CR 是否通过
    if result["passed"]:
        # 保存有效样本
        sample_data = {
            'exposure_weights': result["exposure_weights"],
            'vulnerability_weights': result["vulnerability_weights"],
            'exposure_cr': result["exposure_cr"],
            'vulnerability_cr': result["vulnerability_cr"],
            'combined_cr': result["combined_cr"]
        }

        state["zone_sample_weights"][current_zone_key].append(sample_data)
        state["zone_sample_counts"][current_zone_key] += 1

        sample_count = state["zone_sample_counts"][current_zone_key]
        logger.info(f"  ✓ 样本通过 CR 检验 ({result['combined_cr']:.4f} < 0.1) - "
                   f"分区 {zone_id} 已收集 {sample_count}/{state['target_samples_per_zone']} 个有效样本")
    else:
        logger.info(f"  ✗ 样本未通过 CR 检验 ({result['combined_cr']:.4f} >= 0.1) - 丢弃")

    # 更新尝试次数
    state["current_zone_attempts"] = current_attempts + 1

    return state


def advance_to_next_zone_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """切换到下一个分区的节点"""
    current_idx = state["current_zone_index"]
    state["current_zone_index"] = current_idx + 1
    state["current_zone_attempts"] = 0  # 重置尝试次数

    zone_keys = list(state["zones"].keys())
    next_zone_key = zone_keys[current_idx + 1]
    next_zone_info = state["zones"][next_zone_key]

    logger.info(f"切换到分区 {next_zone_info['zone_id']} ({next_zone_info['zone_name']})")
    return state


def finalize_zone_weights_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """计算各分区的平均权重"""
    logger.info("=== 节点: finalize_zone_weights ===")

    zone_sample_weights = state["zone_sample_weights"]
    final_weights = {}

    for zone_key, samples in zone_sample_weights.items():
        if len(samples) == 0:
            logger.warning(f"分区 {zone_key} 没有有效样本!")
            continue

        # 计算平均权重
        avg_weights = _calculate_average_weights(samples)

        zone_info = state["zones"][zone_key]
        avg_weights['zone_id'] = zone_info['zone_id']
        avg_weights['zone_name'] = zone_info['zone_name']

        final_weights[zone_key] = avg_weights

        logger.info(f"分区 {zone_key} 平均权重: "
                   f"exp={avg_weights['exposure_weights']}, "
                   f"vul={avg_weights['vulnerability_weights']}, "
                   f"CR={avg_weights['combined_cr']:.4f} ± {avg_weights.get('exposure_std', [0])[0]:.4f}")

    state["zone_weights"] = final_weights

    # 生成摘要消息
    weight_summary = "\n".join([
        f"  • 分区 {info['zone_id']} ({info['zone_name']}):\n"
        f"    - 样本数: {info['sample_count']}\n"
        f"    - 地形: {info['exposure_weights'][0]:.3f}, "
        f"不透水: {info['exposure_weights'][1]:.3f}, "
        f"植被: {info['exposure_weights'][2]:.3f}, "
        f"湿度: {info['exposure_weights'][3]:.3f}\n"
        f"    - 人口: {info['vulnerability_weights'][0]:.3f}, "
        f"道路: {info['vulnerability_weights'][1]:.3f}\n"
        f"    - 平均 CR: {info['combined_cr']:.4f}"
        for info in final_weights.values()
    ])

    state["messages"].append(AIMessage(
        content=f"📊 分区 AHP 权重计算完成\n" +
                 f"  • 分区数量: {len(final_weights)}\n" +
                 weight_summary
    ))

    return state


def handle_sampling_error_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """处理采样失败的节点"""
    current_idx = state["current_zone_index"]
    zone_keys = list(state["zones"].keys())
    current_zone_key = zone_keys[current_idx]
    zone_info = state["zones"][current_zone_key]

    sample_count = state["zone_sample_counts"][current_zone_key]
    target_samples = state["target_samples_per_zone"]
    max_attempts = state["max_attempts_per_zone"]

    error_msg = (f"分区 {zone_info['zone_id']} ({zone_info['zone_name']}) 采样失败: "
                f"经过 {max_attempts} 次尝试仅收集到 {sample_count}/{target_samples} 个有效样本")

    logger.error(error_msg)
    state["error_message"] = error_msg
    state["current_step"] = "error"

    return state


def _generate_zonal_map(
    gdf,
    output_html_path: str,
    water_points_path: str = None
) -> str:
    """
    生成分区风险地图（辅助函数）

    直接使用已计算的 RiskScore，避免重新计算
    """
    import geopandas as gpd
    import folium
    import mapclassify as mc
    import pandas as pd

    # 转换坐标系
    if gdf.crs and gdf.crs != 'EPSG:4326':
        logger.info(f"转换坐标系: {gdf.crs} -> EPSG:4326")
        gdf = gdf.to_crs('EPSG:4326')

    # 获取中心点 (使用 bounds 避免地理坐标系下 centroid 警告)
    bounds = gdf.total_bounds  # [minx, miny, maxx, maxy]
    center_lon = (bounds[0] + bounds[2]) / 2
    center_lat = (bounds[1] + bounds[3]) / 2

    # 创建地图
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles='OpenStreetMap'
    )

    # 颜色映射 - 科研风格配色 (ColorBrewer RdYlGn_r 风格)
    colors = ['#FEF0D9', '#FDD49E', '#FD994A', '#E65C00', '#990000']
    risk_labels = ['低风险', '较低风险', '中等风险', '较高风险', '极高风险']

    # 计算自然断点阈值
    try:
        classifier = mc.NaturalBreaks(gdf['RiskScore'], k=5)
        bins = [0.0] + classifier.bins.tolist()
        bins[-1] = max(bins[-1], gdf['RiskScore'].max())
        threshold_text = f"阈值: {bins[1]:.3f}, {bins[2]:.3f}, {bins[3]:.3f}, {bins[4]:.3f}"
    except:
        threshold_text = "自然断点法"

    # 添加风险网格
    for idx, row in gdf.iterrows():
        risk_class = int(row['risk_class'])
        folium.GeoJson(
            data=row['geometry'].__geo_interface__,
            style_function=lambda _, rc=risk_class: {
                'fillColor': colors[rc],
                'color': colors[rc],
                'weight': 1,
                'fillOpacity': 0.6
            },
            tooltip=folium.Tooltip(
                f"风险值: {row['RiskScore']:.3f}<br>"
                f"风险等级: {risk_labels[risk_class]}<br>"
                f"分区: {int(row['zone']) + 1}<br>"
                f"地形: {row['地形']:.1f}m<br>"
                f"不透水: {row['不透水']:.0f}<br>"
                f"人口: {row['人口']:.0f}人/km²"
            )
        ).add_to(m)

    # 添加积水点
    if water_points_path:
        import pandas as pd
        wp_df = pd.read_csv(water_points_path)
        for _, wp in wp_df.iterrows():
            folium.CircleMarker(
                location=[wp['lat'], wp['lng']],
                radius=3,
                color='blue',
                fill=True,
                fillColor='blue',
                fillOpacity=0.7,
                tooltip=folium.Tooltip(f"{wp['location']} (积水{wp['count']}次)")
            ).add_to(m)

    # 添加图例
    legend_html = f'''
    <div style="position: fixed; bottom: 50px; right: 50px; width: 230px; background-color: white; border: 2px solid grey; z-index: 9999; font-size: 13px; padding: 10px; border-radius: 5px;">
    <p style="margin: 0 0 10px 0; font-weight: bold; font-size: 14px;">风险等级 (自然断点法)</p>
    '''
    for color, label in zip(colors, risk_labels):
        legend_html += f'<p style="margin: 5px 0;"><span style="color:{color}; font-size: 16px;">■</span> {label}</p>'
    legend_html += f'<p style="margin: 10px 0 0 0; font-size: 11px; color: #555;">{threshold_text}</p>'
    legend_html += '</div>'

    m.get_root().html.add_child(folium.Element(legend_html))

    # 保存
    m.save(output_html_path)
    return output_html_path


def generate_risk_map_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """生成分区变权风险地图节点"""
    logger.info("=== 节点: generate_risk_map ===")

    import geopandas as gpd
    import numpy as np

    output_path = str(get_output_path(OUTPUT_FILES["risk_map"], str(state["output_dir"])))

    # 加载带分区标签的渔网
    gdf = gpd.read_file(state["zoned_shp_path"])

    # 获取分区权重
    zone_weights = state["zone_weights"]

    # 创建权重映射（分区ID -> 权重数组）
    zone_weight_map = {}
    exp_factors = ["地形", "不透水", "植被", "湿度"]
    vul_factors = ["人口", "道路"]

    for zone_key, info in zone_weights.items():
        zone_id = info['zone_id']
        # 组合孕灾环境和脆弱性权重
        weights = list(info['exposure_weights']) + list(info['vulnerability_weights'])
        zone_weight_map[zone_id] = weights

    # 为每个渔网计算风险值（使用其所属分区的权重）
    factor_cols = ['地形', '不透水', '植被', '湿度', '人口', '道路']

    # 计算全局最小最大值
    global_min_max = {}
    for col in factor_cols:
        global_min_max[col] = (gdf[col].min(), gdf[col].max())

    # 归一化函数
    def normalize_value(value, col, is_negative=False):
        min_v, max_v = global_min_max[col]
        if max_v == min_v:
            return 0
        # 负向因子：值越大风险越小（地形、植被）
        if is_negative:
            return (max_v - value) / (max_v - min_v)
        else:
            return (value - min_v) / (max_v - min_v)

    # 为每个渔网计算归一化后的风险值
    # 根据书稿公式：UFR = 1/3 × H + 1/3 × E + 1/3 × V
    risk_values = []
    LAYER_WEIGHT = 1.0 / 3  # 每个准则层的权重

    for idx, row in gdf.iterrows():
        zone_id = int(row['zone'])
        weights = zone_weight_map[zone_id]

        # 归一化因子值（0-1）
        norm_factors = [
            normalize_value(row['地形'], '地形', is_negative=True),
            normalize_value(row['不透水'], '不透水', is_negative=False),
            normalize_value(row['植被'], '植被', is_negative=True),
            normalize_value(row['湿度'], '湿度', is_negative=False),
            normalize_value(row['人口'], '人口', is_negative=False),
            normalize_value(row['道路'], '道路', is_negative=False)
        ]

        # 分离孕灾环境和脆弱性因子
        exposure_weights = weights[:4]
        vulnerability_weights = weights[4:]
        exposure_factors = norm_factors[:4]
        vulnerability_factors = norm_factors[4:]

        # 计算各准则层的风险值
        exposure_risk = sum(w * v for w, v in zip(exposure_weights, exposure_factors))
        vulnerability_risk = sum(w * v for w, v in zip(vulnerability_weights, vulnerability_factors))

        # 雨量因子（致灾因子 H）：暂未使用
        hazard_risk = 0

        # 根据书稿公式：UFR = 1/3 × H + 1/3 × E + 1/3 × V
        risk = LAYER_WEIGHT * hazard_risk + LAYER_WEIGHT * exposure_risk + LAYER_WEIGHT * vulnerability_risk
        risk_values.append(risk)

    # 归一化到 [0, 1]
    risk_values = np.array(risk_values)
    risk_min, risk_max = risk_values.min(), risk_values.max()
    if risk_max > risk_min:
        risk_values = (risk_values - risk_min) / (risk_max - risk_min)
    else:
        risk_values = np.zeros_like(risk_values)

    gdf['RiskScore'] = risk_values.tolist()

    # 添加风险等级分类（使用自然断点法）
    try:
        import mapclassify as mc
        classifier = mc.NaturalBreaks(gdf['RiskScore'], k=5)
        bins = [0.0] + classifier.bins.tolist()
        bins[-1] = max(bins[-1], gdf['RiskScore'].max())
    except ImportError:
        logger.warning("mapclassify 未安装，使用分位数法")
        quantiles = gdf['RiskScore'].quantile([0.2, 0.4, 0.6, 0.8]).tolist()
        bins = [0.0] + quantiles + [1.0]

    gdf['risk_class'] = pd.cut(
        gdf['RiskScore'],
        bins=bins,
        labels=[0, 1, 2, 3, 4],
        include_lowest=True
    ).astype(int)

    # 记录阈值
    logger.info(f"风险等级划分阈值 (自然断点法):")
    for i, (low, high) in enumerate(zip(bins[:-1], bins[1:])):
        count = ((gdf['risk_class'] == i).sum())
        logger.info(f"  等级{i}: [{low:.4f}, {high:.4f}) - {count} 网格 ({count/len(gdf)*100:.1f}%)")

    # 保存带分区标签和风险值的渔网
    gdf.to_file(state["zoned_shp_path"], encoding='utf-8')

    # 生成风险地图
    result = _generate_zonal_map(
        gdf=gdf,
        output_html_path=output_path,
        water_points_path=state.get("water_points_path")
    )

    state["risk_map_path"] = result

    # 保存分区权重 JSON
    json_path = str(get_output_path(OUTPUT_FILES["ahp_output"], str(state["output_dir"])))
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "zones": state["zones"],
            "zone_weights": zone_weights,
            "zone_assignments": state["zone_assignments"],
            "input_description": state["user_description"],
            "water_points": state.get("water_points_path")
        }, f, ensure_ascii=False, indent=2)

    state["json_output_path"] = json_path

    water_info = f"  • 积水点: {state['water_points_path']}" if state.get("water_points_path") else ""

    state["messages"].append(AIMessage(
        content=f"🎨 分区变权风险地图生成完成\n" +
                 f"  • 地图: {result}\n" +
                 f"  • JSON: {json_path}\n" +
                 water_info +
                 f"\n✅ 分区风险评估流程完成!"
    ))

    return state


# ========== 新增：GIS处理节点 ==========

def generate_fishnet_from_rasters_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """从栅格数据生成渔网节点"""
    from src.graph.tools.gis_integration_tool import generate_fishnet_from_rasters

    logger.info("=== 节点: generate_fishnet_from_rasters ===")

    result = generate_fishnet_from_rasters.invoke({
        "raster_files": state["raster_data_paths"],
        "boundary_shp": state["boundary_shp_path"],
        "grid_size": state.get("grid_size", 1000),
        "output_dir": state["output_dir"]
    })

    state["fishnet_path"] = result["fishnet_path"]
    state["generated_fishnet_path"] = result["fishnet_path"]

    state["messages"].append(AIMessage(
        content=f"🗺️ 渔网生成完成\n" +
                 f"  • 网格数: {result['grid_count']}\n" +
                 f"  • 因子: {', '.join(result['factors'])}\n" +
                 f"  • 坐标系: {result['crs']}\n" +
                 f"  • 路径: {result['fishnet_path']}"
    ))

    return state


def validate_fishnet_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """验证渔网数据完整性节点"""
    from src.graph.tools.gis_integration_tool import validate_fishnet_completeness
    import geopandas as gpd

    logger.info("=== 节点: validate_fishnet ===")

    validation = validate_fishnet_completeness.invoke({
        "fishnet_path": state["fishnet_path"]
    })

    if not validation["is_valid"]:
        error_msg = f"渔网数据验证失败: 缺少字段 {validation['missing_fields']}"
        logger.error(error_msg)
        state["error_message"] = error_msg
        state["current_step"] = "error"
        return state

    # 统计信息
    stats_text = "\n".join([
        f"  • {field}: {stats['min']:.2f} ~ {stats['max']:.2f} (均值: {stats['mean']:.2f})"
        for field, stats in validation["statistics"].items()
    ])

    gdf = gpd.read_file(state["fishnet_path"])

    state["messages"].append(AIMessage(
        content=f"✅ 渔网数据验证通过\n" +
                 f"  • 网格数: {len(gdf)}\n" +
                 f"  • 字段完整性: ✓\n" +
                 stats_text
    ))

    return state
