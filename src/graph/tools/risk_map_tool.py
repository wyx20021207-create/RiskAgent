# -*- coding: utf-8 -*-
"""
风险图生成工具 - 参考 风险图生成-调整2.py 的逻辑
"""
import os
from langchain_core.tools import tool
import geopandas as gpd
import pandas as pd
import numpy as np
import folium
import mapclassify as mc
from typing import Dict, Optional
from pathlib import Path

# 设置环境变量以处理不完整的 Shapefile
os.environ['SHAPE_RESTORE_SHX'] = 'YES'

# 因子映射配置
FACTOR_MAPPING = {
    '雨量': '雨量',
    '地形高程': '地形',
    '不透水地表': '不透水',
    '植被覆盖': '植被',
    '地形湿度指数': '湿度',
    '人口密度': '人口',
    '道路密度': '道路'
}

# 负向因子 (值越大风险越低)
NEGATIVE_FACTORS = ['地形高程', '植被覆盖']

# 需要对数变换的因子
LOG_TRANSFORM_FIELDS = ['人口密度', '雨量', '道路密度']


def _normalize_series(series, is_negative=False, use_log=False):
    """归一化序列"""
    s = pd.to_numeric(series, errors='coerce').fillna(0)
    if use_log:
        s = np.log1p(s.clip(lower=0))
    min_v, max_v = s.min(), s.max()
    if max_v == min_v:
        return pd.Series(0, index=s.index)
    return (max_v - s) / (max_v - min_v) if is_negative else (s - min_v) / (max_v - min_v)


@tool
def generate_risk_map(
    fishnet_path: str,
    output_html_path: str,
    combined_weights: Dict[str, float],
    layer_weights: Dict[str, float] = None,
    water_points_path: str = None
) -> str:
    """
    生成风险评估地图

    Args:
        fishnet_path: 渔网 shapefile 路径 (需包含雨量字段)
        output_html_path: 输出 HTML 文件路径
        combined_weights: 各因子的最终权重
        layer_weights: 层级权重 (可选)
        water_points_path: 历史积水点 CSV 路径 (可选)

    Returns:
        生成的 HTML 文件路径
    """
    # 默认层级权重
    if layer_weights is None:
        layer_weights = {"Hazard": 0.3333, "Exposure": 0.3333, "Vulnerability": 0.3333}

    print("🚀 正在加载并处理数据...")

    # 1. 加载渔网数据
    gdf = gpd.read_file(fishnet_path)

    # 4. 归一化各因子
    norm_df = pd.DataFrame(index=gdf.index)
    for logic_name, col_name in FACTOR_MAPPING.items():
        if col_name in gdf.columns:
            norm_df[logic_name] = _normalize_series(
                gdf[col_name],
                logic_name in NEGATIVE_FACTORS,
                logic_name in LOG_TRANSFORM_FIELDS
            )

    # 5. 计算风险得分
    exposure_factors = ['地形高程', '不透水地表', '植被覆盖', '地形湿度指数']
    vulnerability_factors = ['人口密度', '道路密度']

    exposure_score = sum(norm_df[f] * combined_weights.get(f, 0) for f in exposure_factors)
    vulnerability_score = sum(norm_df[f] * combined_weights.get(f, 0) for f in vulnerability_factors)

    gdf['RiskScore'] = (
        layer_weights['Hazard'] * norm_df['雨量'] +
        layer_weights['Exposure'] * exposure_score +
        layer_weights['Vulnerability'] * vulnerability_score
    )

    # 归一化到 [0, 1]
    gdf['RiskScore'] = (gdf['RiskScore'] - gdf['RiskScore'].min()) / (gdf['RiskScore'].max() - gdf['RiskScore'].min())

    # 6. 准备可视化
    gdf_web = gdf.to_crs(epsg=4326)

    # Natural Breaks 分类
    classifier = mc.NaturalBreaks(gdf_web['RiskScore'], k=5)
    bins = [0] + classifier.bins.tolist()
    colors = ['#0000FF', '#40BFFF', '#BFFF7F', '#FFBF00', '#FF0000']
    labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']

    # 7. 创建 Folium 地图
    m = folium.Map(
        location=[gdf_web.unary_union.centroid.y, gdf_web.unary_union.centroid.x],
        zoom_start=11,
        tiles='CartoDB Positron',
        control_scale=True
    )

    # 绘制渔网格网
    def get_color(score):
        for i in range(len(bins) - 1):
            if bins[i] <= score <= bins[i + 1]:
                return colors[i]
        return colors[-1]

    folium.GeoJson(
        gdf_web,
        style_function=lambda x: {
            'fillColor': get_color(x['properties']['RiskScore']),
            'color': 'none',
            'fillOpacity': 0.75
        }
    ).add_to(m)

    # 行政区划边界和名称标注已移除（仅保留风险分级图）

    # 标注历史积水点 (如果提供)
    if water_points_path:
        from src.graph.tools.raster_tool import load_water_points

        water_points = load_water_points.invoke({"water_points_path": water_points_path})
        water_points_web = water_points.to_crs(epsg=4326)

        # 根据积水次数分大小
        if 'count' in water_points_web.columns:
            max_count = water_points_web['count'].max()

            for idx, row in water_points_web.iterrows():
                count = row.get('count', 1)
                # 圆圈大小根据积水次数 (5-20)
                radius = 5 + (count / max_count) * 15
                # 颜色根据积水次数 (黄色->红色)
                intensity = min(count / max_count, 1)
                red = int(255 * intensity)
                yellow = int(255 * (1 - intensity))
                color = f'#{red:02x}{yellow:02x}00'

                popup_content = f"<b>{row.get('location', '未知位置')}</b><br>积水次数: {count}"

                folium.CircleMarker(
                    location=[row.geometry.centroid.y, row.geometry.centroid.x],
                    radius=radius,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.6,
                    popup=folium.Popup(popup_content, max_width=200),
                    tooltip=f"{row.get('location', '未知')}: {count}次"
                ).add_to(m)
        else:
            # 没有积水次数，统一大小
            for idx, row in water_points_web.iterrows():
                location_name = row.get('location', '未知位置')
                folium.CircleMarker(
                    location=[row.geometry.centroid.y, row.geometry.centroid.x],
                    radius=8,
                    color='orange',
                    fill=True,
                    fill_color='orange',
                    fill_opacity=0.6,
                    popup=folium.Popup(f"<b>{location_name}</b>", max_width=200),
                    tooltip=location_name
                ).add_to(m)

        # 添加积水点图例
        water_legend_html = f'''
        <div style="position: fixed; bottom: 200px; right: 50px; width: 140px; z-index:9999;
                    background: white; padding: 10px; border: 2px solid grey; font-family: serif; font-size: 10pt;">
            <b>📍 历史积水点</b><br>
            <span style="color:#FF0000;">●</span> 高频积水<br>
            <span style="color:#FFFF00;">●</span> 低频积水<br>
            共 {len(water_points_web)} 个点位
        </div>
        '''
        m.get_root().html.add_child(folium.Element(water_legend_html))

    # 添加图例和指南针
    legend_items = "".join([
        f'<i style="background:{colors[i]};width:18px;height:14px;float:left;margin-right:8px;margin-top:3px;"></i>{labels[i]}<br>'
        for i in range(4, -1, -1)
    ])
    legend_html = f'''
    <div style="position: fixed; bottom: 50px; right: 50px; width: 120px; z-index:9999;
                background: white; padding: 10px; border: 2px solid grey; font-family: serif;">
        <b>Risk Level</b><br>
        {legend_items}
    </div>
    <div style="position: fixed; top: 30px; right: 30px; z-index:9999; text-align:center;">
        <b style="font-size: 20px;">N</b><br>
        <div style="width: 0; height: 0; border-left: 10px solid transparent;
                  border-right: 10px solid transparent; border-bottom: 30px solid black;"></div>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))

    # 8. 保存
    Path(output_html_path).parent.mkdir(parents=True, exist_ok=True)
    m.save(output_html_path)

    print(f"✅ 完成！结果已保存至: {output_html_path}")
    return output_html_path