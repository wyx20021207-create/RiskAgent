# -*- coding: utf-8 -*-
"""
GIS配置模块 - 栅格文件路径和因子映射

该模块定义了：
1. 栅格文件到因子名称的映射
2. 默认栅格文件路径（开发时使用rawdata中的数据）
3. 默认行政区划路径
4. 目标坐标系和网格大小配置
"""

# 栅格文件到因子的映射
FACTOR_MAPPING = {
    "dem": "地形",
    "impervious": "不透水",
    "ndvi": "植被",
    "twi": "湿度",
    "population": "人口",
    "road": "道路",
    "rainfall": "雨量"
}

# 反向映射：因子名称到栅格文件键
FACTOR_MAPPING_REVERSE = {v: k for k, v in FACTOR_MAPPING.items()}

# 默认栅格路径（开发时使用rawdata中的数据）
DEFAULT_RASTER_PATHS = {
    "dem": "rawdata/栅格数据/dem_zz_1000m.tif",
    "impervious": "rawdata/栅格数据/imp_zz_1000m.tif",
    "ndvi": "rawdata/栅格数据/ndvi_zz_1000m.tif",
    "twi": "rawdata/栅格数据/twi_zz_1000m.tif",
    "population": "rawdata/栅格数据/pop_zz_1000m.tif",
    "road": "rawdata/栅格数据/road_zz_1000m.tif",
    "rainfall": "rawdata/栅格数据/rain_zz_1000m.tif"
}

# 默认行政区划路径（郑州UTM坐标系）
DEFAULT_BOUNDARY_PATH = "rawdata/区划/zz_utm.shp"

# 目标坐标系
TARGET_CRS = "EPSG:32650"  # UTM Zone 50N

# 默认网格大小（米）
DEFAULT_GRID_SIZE = 1000

# 必需的因子字段
REQUIRED_FACTORS = ["地形", "不透水", "植被", "湿度", "人口", "道路", "雨量"]
