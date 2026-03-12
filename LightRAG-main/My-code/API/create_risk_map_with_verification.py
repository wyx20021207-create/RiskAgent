# =============================================================================
# 最终优化版：内涝风险图 + 微博积水点验证 (移除静态图绘制，专治报错)
# =============================================================================

import geopandas as gpd
import pandas as pd
import json
import mapclassify as mc  # 用于计算分级断点
import os
import folium
from folium.plugins import MarkerCluster

# --- 0. 脚本配置区域 (请核对路径) ---

# 1. 权重文件
WEIGHTS_JSON_FILE = 'output.json'

# 2. 矢量渔网文件 (你的原始shp数据)
# ⚠️注意：如果路径不对，请修改这里
SHAPEFILE_PATH = os.path.join('..', 'new_folder', '郑州渔网7.shp')

# 3. 微博积水点文件 (从上一步生成的Excel)
FLOOD_POINTS_FILE = r'D:\Pycharm_WorkSpace\LightRAG-main\My-code\API\Zhengzhou_Rain_Output_Final\郑州720_经纬度_最终可视化版.xlsx'

# 4. 矢量列名映射
COLUMN_MAPPING = {
    '雨量': '雨量',
    '地形高程': '地形',
    '不透水地表': '不透水',
    '植被覆盖': '植被',
    '地形湿度指数': '湿度',
    '人口密度': '人口',
    '道路密度': '道路',
}

# 5. 负相关因子 (值越大风险越低)
NEGATIVE_FACTORS = ['地形高程', '植被覆盖']

# 6. 输出配置
OUTPUT_DIR = 'Zhengzhou_Risk_Output_Verify'
OUTPUT_SHAPEFILE_PATH = os.path.join(OUTPUT_DIR, 'risk_grid_final.shp')
OUTPUT_HTML_MAP_FILE = os.path.join(OUTPUT_DIR, '郑州720_模型验证交互地图.html')


# --- 1. 辅助函数 ---

def load_weights_from_json(file_path: str) -> dict:
    """加载权重"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        exposure = data.get("exposure_weights", {}).get("factors", {})
        vulnerability = data.get("vulnerability_weights", {}).get("factors", {})
        return {**exposure, **vulnerability}
    except Exception as e:
        print(f"❌ 读取权重失败: {e}")
        return None


# --- 2. 主流程 ---

def main():
    print("🚀 开始执行：内涝模型计算与真实数据验证 (Web地图版)...")

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # --- 阶段一：计算风险模型 ---
    weights = load_weights_from_json(WEIGHTS_JSON_FILE)
    if not weights: return

    print("📖 正在读取渔网 Shapefile...")
    try:
        gdf = gpd.read_file(SHAPEFILE_PATH, encoding='utf-8')
    except:
        try:
            gdf = gpd.read_file(SHAPEFILE_PATH, encoding='gbk')
        except Exception as e:
            print(f"❌ 读取SHP文件失败，请检查路径: {SHAPEFILE_PATH}")
            print(f"错误详情: {e}")
            return

    print("⚡ 正在计算风险指数...")
    # 归一化与计算
    normalized_cols = {}
    for factor_name, col_name in COLUMN_MAPPING.items():
        if col_name in gdf.columns:
            series = gdf[col_name].astype(float)
            min_val, max_val = series.min(), series.max()
            if max_val == min_val:
                normalized_series = pd.Series(0.5, index=gdf.index)
            else:
                if factor_name in NEGATIVE_FACTORS:
                    normalized_series = (max_val - series) / (max_val - min_val)
                else:
                    normalized_series = (series - min_val) / (max_val - min_val)
            normalized_cols[factor_name] = normalized_series
        else:
            print(f"⚠️ 警告: 矢量文件中缺少列 '{col_name}'")

    # 计算三大指数
    try:
        gdf['Exposure'] = sum(weights.get(f, 0) * normalized_cols.get(f, 0) for f in
                              ['地形高程', '不透水地表', '植被覆盖', '地形湿度指数'])
        gdf['Vulnerability'] = sum(weights.get(f, 0) * normalized_cols.get(f, 0) for f in ['人口密度', '道路密度'])

        if '雨量' in normalized_cols:
            gdf['RiskScore'] = normalized_cols['雨量'] * gdf['Exposure'] * gdf['Vulnerability']
        else:
            print("❌ 缺少雨量数据，无法计算风险。")
            return
    except Exception as e:
        print(f"❌ 计算指数时出错: {e}")
        return

    # 保存带结果的SHP
    print("💾 正在保存计算后的 Shapefile...")
    try:
        gdf.to_file(OUTPUT_SHAPEFILE_PATH, driver='ESRI Shapefile', encoding='gbk')
    except Exception:
        pass  # 忽略保存错误，继续生成网页

    # --- 阶段二：生成交互式验证地图 ---
    print("\n🌍 正在生成交互式验证地图 (Folium)...")

    # 1. 转换坐标系 (Web地图必须WGS84)
    gdf_web = gdf.to_crs(epsg=4326)

    # 获取中心点
    center_y = gdf_web.unary_union.centroid.y
    center_x = gdf_web.unary_union.centroid.x

    # 2. 创建地图对象 (使用高德底图，匹配积水点坐标)
    m = folium.Map(
        location=[center_y, center_x],
        zoom_start=11,
        tiles='http://webrd02.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}',
        attr='高德底图'
    )

    # 3. 添加图层A：风险热力网格 (Choropleth)
    print("   - 正在渲染风险网格图层...")

    # 计算断点
    classifier = mc.NaturalBreaks(gdf_web['RiskScore'], k=10)
    bins = sorted(list(set([gdf_web['RiskScore'].min()] + classifier.bins.tolist() + [gdf_web['RiskScore'].max()])))

    # 绑定ID
    gdf_web['map_id'] = range(len(gdf_web))

    folium.Choropleth(
        geo_data=gdf_web,
        name='模型预测-风险热力图',
        data=gdf_web,
        columns=['map_id', 'RiskScore'],
        key_on='feature.properties.map_id',
        fill_color='YlOrRd',  # 黄色到红色
        fill_opacity=0.6,
        line_opacity=0.0,  # 去掉边框线，让图面更干净
        legend_name='内涝风险指数 (颜色越红风险越高)',
        bins=bins,
        highlight=True
    ).add_to(m)

    # 4. 添加图层B：微博真实积水点 (MarkerCluster)
    print(f"   - 正在读取并叠加真实积水点: {FLOOD_POINTS_FILE}")

    if os.path.exists(FLOOD_POINTS_FILE):
        try:
            df_points = pd.read_excel(FLOOD_POINTS_FILE)
            df_points = df_points.dropna(subset=['latitude', 'longitude'])
            print(f"     共加载 {len(df_points)} 个有效积水验证点")

            # 创建图层组
            marker_group = folium.FeatureGroup(name="微博真实积水点(验证)")
            marker_cluster = MarkerCluster().add_to(marker_group)

            for _, row in df_points.iterrows():
                count = row.get('count', 1)
                loc_name = str(row.get('location', '未知地点'))

                # 样式逻辑
                if count >= 5:
                    color = 'purple'  # 高频点（紫色）
                    radius = 8
                elif count >= 2:
                    color = 'red'  # 中频点（红色）
                    radius = 6
                else:
                    color = 'blue'  # 普通点（蓝色）
                    radius = 4

                # 弹窗 HTML
                popup_html = f"""
                <div style="font-family:微软雅黑; width:180px; font-size:14px;">
                    <b>📍 {loc_name}</b><br>
                    <hr style="margin:5px 0;">
                    微博提及次数: <b style="color:red; font-size:16px;">{count}</b><br>
                    <span style="color:gray; font-size:12px;">数据来源: 社交媒体挖掘</span>
                </div>
                """

                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=radius,
                    color=color,  # 边框颜色
                    weight=1,
                    fill=True,
                    fillColor=color,  # 填充颜色
                    fillOpacity=0.8,
                    popup=folium.Popup(popup_html, max_width=300),
                    tooltip=f"{loc_name} ({count}次)"
                ).add_to(marker_cluster)

            marker_group.add_to(m)
            print("     积水点叠加完成。")

        except Exception as e:
            print(f"⚠️ 读取积水点Excel失败: {e}")
    else:
        print("⚠️ 未找到积水点Excel文件，请检查路径。")

    # 5. 添加图层控制器
    folium.LayerControl(collapsed=False).add_to(m)

    # 6. 保存
    m.save(OUTPUT_HTML_MAP_FILE)
    print("-" * 30)
    print(f"✅ 验证地图生成完毕！")
    print(f"📂 文件路径: {os.path.abspath(OUTPUT_HTML_MAP_FILE)}")
    print("👉 请直接双击打开该 HTML 文件进行查看。")


if __name__ == "__main__":
    main()