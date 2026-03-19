# -*- coding: utf-8 -*-
"""
LangGraph 状态定义 - 分区AHP风险评估
"""
from typing import TypedDict, Annotated, List, Dict, Optional, Sequence
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


class RiskAssessmentState(TypedDict):
    """分区AHP风险评估智能体的全局状态"""

    # ========== 消息历史 ==========
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # ========== 输入 ==========
    user_description: str  # 暴雨场景描述
    fishnet_path: Optional[str]  # 渔网数据路径 (ArcMap 处理好的 7 因子渔网，或由GIS工具生成)
    water_points_path: Optional[str]  # 历史积水点数据（可选）

    # ========== 新增：GIS数据输入 ==========
    raster_data_paths: Optional[Dict[str, str]]  # 栅格文件路径映射 {"dem": "path/to/dem.tif", ...}
    boundary_shp_path: Optional[str]  # 行政区划边界路径
    grid_size: Optional[float]  # 渔网网格大小（米）
    generated_fishnet_path: Optional[str]  # 由GIS工具生成的渔网路径

    # ========== 空间分区 ==========
    zones: Optional[Dict[str, Dict]]  # 分区信息 (zone_0, zone_1, ...)
    zone_assignments: Optional[List[int]]  # 每个渔网的分区ID
    zone_weights: Optional[Dict[str, Dict]]  # 各分区的 AHP 权重（平均后）
    zoned_shp_path: Optional[str]  # 带分区标签的渔网路径

    # ========== 循环 AHP 采样控制 ==========
    current_zone_index: Optional[int]  # 当前处理的分区索引 (0-based)
    zone_sample_weights: Optional[Dict[str, List[Dict]]]  # 各分区的有效样本权重列表
    zone_sample_counts: Optional[Dict[str, int]]  # 各分区的有效样本计数
    target_samples_per_zone: int  # 每个分区的目标样本数 (默认 5)
    max_attempts_per_zone: int  # 最大尝试次数 (防止无限循环，默认 20)
    current_zone_attempts: Optional[int]  # 当前分区的已尝试次数

    # ========== 输出 ==========
    output_dir: str  # 输出目录
    json_output_path: Optional[str]  # JSON输出路径
    risk_map_path: Optional[str]  # 风险地图路径

    # ========== 流程控制 ==========
    current_step: str  # 当前步骤
    error_message: Optional[str]  # 错误信息
