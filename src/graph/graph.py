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
    generate_risk_map_node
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


def create_risk_assessment_graph():
    """创建分区风险评估 LangGraph (循环 AHP 版本)"""

    workflow = StateGraph(RiskAssessmentState)

    # 添加节点
    workflow.add_node("create_zones", create_zones_node)
    workflow.add_node("zone_ahp_scoring", zone_ahp_scoring_node)
    workflow.add_node("advance_zone", advance_to_next_zone_node)
    workflow.add_node("finalize_weights", finalize_zone_weights_node)
    workflow.add_node("generate_risk_map", generate_risk_map_node)
    workflow.add_node("handle_error", handle_sampling_error_node)

    # 设置流程
    workflow.set_entry_point("create_zones")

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
    fishnet_path: str,
    output_dir: str = "data/output",
    water_points_path: str = None
) -> dict:
    """
    运行分区风险评估流程

    Args:
        user_description: 用户场景描述
        fishnet_path: 渔网数据路径 (ArcMap 处理好的 7 因子渔网)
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
        "output_dir": output_dir,
        "zones": None,
        "zone_assignments": None,
        "zone_weights": None,
        "zoned_shp_path": None,
        "json_output_path": None,
        "risk_map_path": None,
        "current_step": "",
        "error_message": None,
        # 循环 AHP 采样控制字段
        "current_zone_index": None,
        "zone_sample_weights": None,
        "zone_sample_counts": None,
        "target_samples_per_zone": 5,
        "max_attempts_per_zone": 20,
        "current_zone_attempts": None
    }

    config = {"recursion_limit": 50}
    result = app.invoke(initial_state, config)
    return result
