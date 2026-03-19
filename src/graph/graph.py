# -*- coding: utf-8 -*-
"""
LangGraph 构建 - 分区AHP风险评估智能体
"""
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph.graph import StateGraph, END
from src.graph.state import RiskAssessmentState
from src.graph.nodes import (
    create_zones_node,
    zone_ahp_scoring_node,
    advance_to_next_zone_node,
    finalize_zone_weights_node,
    handle_sampling_error_node,
    generate_risk_map_node,
    generate_fishnet_from_rasters_node,  # 新增
    validate_fishnet_node  # 新增
)


def should_continue_ahp_sampling(state: RiskAssessmentState) -> str:
    """
    决定下一步路由的条件边函数

    Returns:
        "continue_sampling" - 继续当前分区的采样
        "next_zone" - 处理下一个分区
        "generate_map" - 所有分区完成，生成地图
        "error" - 达到最大尝试次数，报错
    """
    current_idx = state["current_zone_index"]
    zone_keys = list(state["zones"].keys())
    current_zone_key = zone_keys[current_idx]

    # 获取当前分区的有效样本数
    sample_count = state["zone_sample_counts"][current_zone_key]
    target_samples = state["target_samples_per_zone"]
    max_attempts = state["max_attempts_per_zone"]
    current_attempts = state.get("current_zone_attempts", 0)

    # 检查是否达到最大尝试次数（防止无限循环）
    if current_attempts >= max_attempts and sample_count < target_samples:
        print(f"❌ 分区 {current_zone_key} 达到最大尝试次数 ({max_attempts})，"
              f"但仍未收集到足够的有效样本 ({sample_count}/{target_samples})")
        return "error"

    # 情况 1: 当前分区样本数不足，继续采样
    if sample_count < target_samples:
        print(f"🔄 分区 {current_zone_key} 需要更多样本 ({sample_count}/{target_samples}) - 继续采样")
        return "continue_sampling"

    # 当前分区已完成采样
    print(f"✅ 分区 {current_zone_key} 已完成采样 ({sample_count} 个有效样本)")

    # 情况 2: 还有下一个分区需要处理
    if current_idx < len(zone_keys) - 1:
        next_zone_key = zone_keys[current_idx + 1]
        print(f"➡️ 准备处理下一个分区: {next_zone_key}")
        return "next_zone"

    # 情况 3: 所有分区都完成采样
    print(f"🎉 所有分区 ({len(zone_keys)} 个) 采样完成，准备生成风险地图")
    return "generate_map"


def should_generate_fishnet(state: RiskAssessmentState) -> str:
    """
    决定是否需要从栅格生成渔网

    Returns:
        "use_existing" - 使用现有渔网
        "generate_from_rasters" - 从栅格生成渔网
        "error" - 缺少必要数据
    """
    # 如果已有渔网且存在，直接使用
    if state.get("fishnet_path") and Path(state["fishnet_path"]).exists():
        print("📂 使用现有渔网，跳过生成步骤")
        return "use_existing"

    # 如果有栅格数据，生成渔网
    elif state.get("raster_data_paths"):
        print("🆕 检测到栅格数据，开始生成渔网")
        return "generate_from_rasters"

    else:
        error_msg = "缺少必要数据：需要渔网路径或栅格数据"
        print(f"❌ {error_msg}")
        state["error_message"] = error_msg
        return "error"


def create_risk_assessment_graph():
    """创建分区风险评估 LangGraph (支持从栅格生成渔网)"""

    workflow = StateGraph(RiskAssessmentState)

    # 添加节点
    workflow.add_node("should_generate_fishnet", lambda s: s)  # 决策节点
    workflow.add_node("generate_fishnet", generate_fishnet_from_rasters_node)
    workflow.add_node("validate_fishnet", validate_fishnet_node)
    workflow.add_node("create_zones", create_zones_node)
    workflow.add_node("zone_ahp_scoring", zone_ahp_scoring_node)
    workflow.add_node("advance_zone", advance_to_next_zone_node)
    workflow.add_node("finalize_weights", finalize_zone_weights_node)
    workflow.add_node("generate_risk_map", generate_risk_map_node)
    workflow.add_node("handle_error", handle_sampling_error_node)

    # 设置流程入口为决策节点
    workflow.set_entry_point("should_generate_fishnet")

    # 条件边：决定是否生成渔网
    workflow.add_conditional_edges(
        "should_generate_fishnet",
        should_generate_fishnet,
        {
            "use_existing": "create_zones",
            "generate_from_rasters": "generate_fishnet",
            "error": "handle_error"
        }
    )

    # 生成渔网 → 验证 → 分区
    workflow.add_edge("generate_fishnet", "validate_fishnet")
    workflow.add_edge("validate_fishnet", "create_zones")

    # 空间分区 → AHP 采样循环
    workflow.add_edge("create_zones", "zone_ahp_scoring")

    # AHP 采样的条件边
    workflow.add_conditional_edges(
        "zone_ahp_scoring",
        should_continue_ahp_sampling,
        {
            "continue_sampling": "zone_ahp_scoring",  # 继续当前分区采样
            "next_zone": "advance_zone",              # 切换到下一个分区
            "generate_map": "finalize_weights",       # 计算最终权重
            "error": "handle_error"                   # 处理错误
        }
    )

    # 切换分区后回到 AHP 采样
    workflow.add_edge("advance_zone", "zone_ahp_scoring")

    # 计算最终权重 → 生成地图
    workflow.add_edge("finalize_weights", "generate_risk_map")

    # 生成地图 → 结束
    workflow.add_edge("generate_risk_map", END)

    # 错误处理 → 结束
    workflow.add_edge("handle_error", END)

    return workflow.compile()


def run_risk_assessment(
    user_description: str,
    fishnet_path: str = None,
    raster_data_paths: dict = None,
    boundary_shp_path: str = None,
    grid_size: float = 1000,
    output_dir: str = "data/output",
    water_points_path: str = None
) -> dict:
    """
    运行分区风险评估流程

    Args:
        user_description: 用户场景描述
        fishnet_path: 渔网数据路径 (可选，与raster_data_paths二选一)
        raster_data_paths: 栅格文件路径映射 (可选，与fishnet_path二选一)
        boundary_shp_path: 行政区划边界路径 (可选，使用栅格范围时不需要)
        grid_size: 渔网网格大小（米），默认1000
        output_dir: 输出目录
        water_points_path: 历史积水点 CSV 路径 (可选)

    Returns:
        最终状态字典

    注意：
        - 如果提供fishnet_path，直接使用现有渔网
        - 如果提供raster_data_paths，自动生成渔网
        - 两者至少需要提供一个
    """
    """
    运行分区风险评估流程

    Args:
        user_description: 用户场景描述
        fishnet_path: 渔网数据路径 (可选，与raster_data_paths二选一)
        raster_data_paths: 栅格文件路径映射 (可选，与fishnet_path二选一)
        boundary_shp_path: 行政区划边界路径 (使用栅格数据时必需)
        grid_size: 渔网网格大小（米），默认1000
        output_dir: 输出目录
        water_points_path: 历史积水点 CSV 路径 (可选)

    Returns:
        最终状态字典
    """
    app = create_risk_assessment_graph()

    initial_state: RiskAssessmentState = {
        "messages": [],
        "user_description": user_description,
        "fishnet_path": fishnet_path,
        "water_points_path": water_points_path,
        # 新增：GIS数据输入
        "raster_data_paths": raster_data_paths,
        "boundary_shp_path": boundary_shp_path,
        "grid_size": grid_size,
        "generated_fishnet_path": None,
        # 空间分区
        "zones": None,
        "zone_assignments": None,
        "zone_weights": None,
        "zoned_shp_path": None,
        # 输出
        "json_output_path": None,
        "risk_map_path": None,
        # 流程控制
        "current_step": "",
        "error_message": None,
        # 循环 AHP 采样控制字段
        "current_zone_index": None,
        "zone_sample_weights": None,
        "zone_sample_counts": None,
        "target_samples_per_zone": 5,
        "max_attempts_per_zone": 20,
        "current_zone_attempts": None,
        "output_dir": output_dir
    }

    config = {"recursion_limit": 50}
    result = app.invoke(initial_state, config)
    return result
