# -*- coding: utf-8 -*-
"""
路径配置模块 - 统一管理所有输入输出路径
"""
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# ============ 输入路径 ============
INPUT_DIR = PROJECT_ROOT / "data" / "input"

# 默认输入文件
DEFAULT_WATER_POINTS = INPUT_DIR / "积水点.csv"
DEFAULT_BOUNDARY = INPUT_DIR / "boundary.shp"

# ============ 输出路径 ============
OUTPUT_DIR = PROJECT_ROOT / "output" / "test1"

# 输出文件名配置
OUTPUT_FILES = {
    "risk_map": "risk_map.html",           # 风险地图
    "ahp_output": "ahp_output.json",       # AHP权重结果
    "zone_map": "zone_map.png",            # 分区地图
    "fishnet": "generated_fishnet.shp",    # 生成的渔网
    "zoned_shp": "zoned_fishnet.shp",      # 带分区的渔网
}

# ============ 临时文件路径 ============
TEMP_DIR = PROJECT_ROOT / "data" / "temp"

# ============ 备份路径 ============
BACKUP_DIR = PROJECT_ROOT / "data" / "backup"


def get_output_path(filename: str, output_dir: str = None, subdir: str = None) -> Path:
    """
    获取输出文件完整路径

    Args:
        filename: 文件名 (使用 OUTPUT_FILES 中的 key 或直接文件名)
        output_dir: 输出目录 (可选，默认使用配置文件中的 OUTPUT_DIR)
        subdir: 子目录 (可选)

    Returns:
        完整路径
    """
    # 如果是预定义的 key，获取实际文件名
    actual_filename = OUTPUT_FILES.get(filename, filename)

    # 使用传入的 output_dir 或配置中的默认值
    base_dir = Path(output_dir) if output_dir else OUTPUT_DIR

    if subdir:
        return base_dir / subdir / actual_filename
    return base_dir / actual_filename


def get_input_path(filename: str) -> Path:
    """
    获取输入文件完整路径

    Args:
        filename: 文件名

    Returns:
        完整路径
    """
    return INPUT_DIR / filename


def ensure_output_dir(subdir: str = None) -> Path:
    """
    确保输出目录存在，不存在则创建

    Args:
        subdir: 子目录 (可选)

    Returns:
        目录路径
    """
    path = OUTPUT_DIR / subdir if subdir else OUTPUT_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path
