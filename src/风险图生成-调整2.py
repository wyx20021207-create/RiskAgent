# -*- coding: utf-8 -*-
import geopandas as gpd
import pandas as pd
import numpy as np
import os
import folium
from folium import plugins
import mapclassify as mc
import branca.colormap as cm

# =============================================================================
# 1. 核心配置区域
# =============================================================================
CONFIG = {
    # 输入渔网 SHP 路径
    'SHP_FILE': r'D:\Pycharm_WorkSpace\data_clear\新实验\数据\郑州渔网7\郑州渔网7.shp',
    # [新增] 郑州市行政区划边界 SHP 路径 (用于绘制黑色区界和标注名称)
    'DISTRICT_SHP': r'D:\桌面\学习文件\数据\2021全国及分省市县行政区划矢量图\2021全国及分省市县行政区划矢量图\county.shp',
    # 输出路径
    'OUTPUT_HTML': r'D:\Pycharm_WorkSpace\data_clear\新实验\调整实验\风险图\郑州720_风险图_调整2.html',

    'MAPPING': {
        '雨量': '雨量', '地形高程': '地形', '不透水地表': '不透水',
        '植被覆盖': '植被', '地形湿度指数': '湿度', '人口密度': '人口', '道路密度': '道路'
    }
}

NEGATIVE_FACTORS = ['地形高程', '植被覆盖']
LOG_TRANSFORM_FIELDS = ['人口密度', '雨量', '道路密度']

# 权重配置
FAHP_WEIGHTS = {
    'exposure': {'地形高程': 0.3224, '不透水地表': 0.2285, '植被覆盖': 0.1923, '地形湿度指数': 0.2568},
    'vulnerability': {'人口密度': 0.6873, '道路密度': 0.3127}
}
EWM_GLOBAL = {
    '不透水地表': 0.390553, '人口密度': 0.360299, '道路密度': 0.123144,
    '雨量': 0.075271, '植被覆盖': 0.028410, '地形湿度指数': 0.018007, '地形高程': 0.004317
}
LAYER_WEIGHTS = {'Hazard': 0.3333, 'Exposure': 0.3333, 'Vulnerability': 0.3333}


# =============================================================================
# 2. 算法工具
# =============================================================================

def normalize_series(series, is_negative=False, use_log=False):
    s = pd.to_numeric(series, errors='coerce').fillna(0)
    if use_log: s = np.log1p(s.clip(lower=0))
    min_v, max_v = s.min(), s.max()
    if max_v == min_v: return pd.Series(0, index=s.index)
    return (max_v - s) / (max_v - min_v) if is_negative else (s - min_v) / (max_v - min_v)


def calculate_combination_weights(factors, fahp_dict, ewm_global_dict):
    w_fahp = np.array([fahp_dict.get(f, 0) for f in factors])
    raw_ewm = np.array([ewm_global_dict.get(f, 0) for f in factors])
    w_ewm = raw_ewm / raw_ewm.sum() if raw_ewm.sum() != 0 else np.full_like(raw_ewm, 1.0 / len(factors))
    best_alpha, min_std = 0.5, float('inf')
    for alpha in np.linspace(0, 1, 101):
        w_comb = alpha * w_fahp + (1 - alpha) * w_ewm
        if np.std(w_comb) < min_std: min_std, best_alpha = np.std(w_comb), alpha
    return dict(zip(factors, best_alpha * w_fahp + (1 - best_alpha) * w_ewm))


# =============================================================================
# 3. 主程序
# =============================================================================

def main():
    print("🚀 正在加载并处理数据...")
    # 1. 加载并识别区划字段
    districts = gpd.read_file(CONFIG['DISTRICT_SHP'])

    # 自动识别区名列名 (兼容不同版本的SHP字段名)
    name_col = None
    for col in ['NAME', 'name', 'Name', '地区', 'QU_NAME', 'NAME_3']:
        if col in districts.columns:
            name_col = col
            break
    if not name_col:
        print("⚠️ 未能在行政区划文件中找到名称列，将尝试显示第一列")
        name_col = districts.columns[0]

    gdf_raw = gpd.read_file(CONFIG['SHP_FILE'])

    # --- 剔除郑州周边格网 (空间裁剪) ---
    gdf_raw = gdf_raw.to_crs(districts.crs)
    # 仅保留与郑州行政区相交的格网部分
    gdf = gpd.overlay(gdf_raw, districts[[name_col, 'geometry']], how='intersection')

    # 2. 风险得分计算
    norm_df = pd.DataFrame(index=gdf.index)
    for logic_name, col_name in CONFIG['MAPPING'].items():
        norm_df[logic_name] = normalize_series(gdf[col_name], logic_name in NEGATIVE_FACTORS,
                                               logic_name in LOG_TRANSFORM_FIELDS)

    w_exp = calculate_combination_weights(['地形高程', '不透水地表', '植被覆盖', '地形湿度指数'],
                                          FAHP_WEIGHTS['exposure'], EWM_GLOBAL)
    w_vul = calculate_combination_weights(['人口密度', '道路密度'], FAHP_WEIGHTS['vulnerability'], EWM_GLOBAL)

    gdf['RiskScore'] = (LAYER_WEIGHTS['Hazard'] * norm_df['雨量'] +
                        LAYER_WEIGHTS['Exposure'] * sum(norm_df[f] * w_exp[f] for f in w_exp) +
                        LAYER_WEIGHTS['Vulnerability'] * sum(norm_df[f] * w_vul[f] for f in w_vul))
    # 归一化
    gdf['RiskScore'] = (gdf['RiskScore'] - gdf['RiskScore'].min()) / (gdf['RiskScore'].max() - gdf['RiskScore'].min())

    # 3. 可视化要素准备
    gdf_web = gdf.to_crs(epsg=4326)
    districts_web = districts.to_crs(epsg=4326)

    classifier = mc.NaturalBreaks(gdf_web['RiskScore'], k=5)
    bins = [0] + classifier.bins.tolist()
    colors = ['#0000FF', '#40BFFF', '#BFFF7F', '#FFBF00', '#FF0000']  # 专业蓝红配色
    labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']

    # 创建地图
    m = folium.Map(location=[gdf_web.unary_union.centroid.y, gdf_web.unary_union.centroid.x],
                   zoom_start=11, tiles='CartoDB Positron', control_scale=True)  # [要素3: 标尺]

    # 绘制格网面 (无边线)
    def get_color(score):
        for i in range(len(bins) - 1):
            if bins[i] <= score <= bins[i + 1]: return colors[i]
        return colors[-1]

    folium.GeoJson(
        gdf_web,
        style_function=lambda x: {
            'fillColor': get_color(x['properties']['RiskScore']),
            'color': 'none',
            'fillOpacity': 0.75
        }
    ).add_to(m)

    # [要素1: 划分郑州市区的边界] (加粗黑色)
    folium.GeoJson(
        districts_web,
        style_function=lambda x: {'fillColor': 'none', 'color': 'black', 'weight': 2}
    ).add_to(m)

    # 标注行政区名称
    for _, row in districts_web.iterrows():
        folium.map.Marker(
            [row.geometry.centroid.y, row.geometry.centroid.x],
            icon=folium.DivIcon(
                html=f'<div style="font-size:8pt; font-weight:bold; color:black; text-shadow:1px 1px white;">{row[name_col]}</div>')
        ).add_to(m)

    # [要素2 & 4: 等级区分图例 & 指南针]
    legend_html = f'''
    <div style="position: fixed; bottom: 50px; right: 50px; width: 120px; z-index:9999; background: white; 
                padding: 10px; border: 2px solid grey; font-family: serif;">
        <b>Risk Level</b><br>
        {"".join([f'<i style="background:{colors[i]};width:18px;height:14px;float:left;margin-right:8px;margin-top:3px;"></i>{labels[i]}<br>' for i in range(4, -1, -1)])}
    </div>
    <div style="position: fixed; top: 30px; right: 30px; z-index:9999; text-align:center;">
        <b style="font-size: 20px;">N</b><br>
        <div style="width: 0; height: 0; border-left: 10px solid transparent; border-right: 10px solid transparent; border-bottom: 30px solid black;"></div>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))

    m.save(CONFIG['OUTPUT_HTML'])
    print(f"✅ 完成！结果仅包含郑州市范围，已保存至: {CONFIG['OUTPUT_HTML']}")


if __name__ == "__main__":
    main()