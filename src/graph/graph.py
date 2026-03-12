# -*- coding: utf-8 -*-
"""
LangGraph 构建
"""
import sys
from pathlib import Path
from typing import Literal

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langgraph.graph import StateGraph, END
from src.graph.state import RiskAssessmentState
from src.graph.nodes import (
    llm_ahp_scoring_node,
    parse_json_node,
    consistency_check_node,
    average_weights_node,
    generate_risk_map_node
)


# 目标样本数量（测试模式5，正式模式20）
TARGET_SAMPLE_COUNT = 5


def _should_continue(state: RiskAssessmentState) -> Literal["average_weights", "llm_ahp_scoring"]:
    """
    条件边判断函数

    Returns:
        "average_weights": 样本已满TARGET_SAMPLE_COUNT个，或达到最大重试次数
        "llm_ahp_scoring": 需要继续收集样本或重试
    """
    # 如果样本已满，进入权重平均
    if state["sample_count"] >= TARGET_SAMPLE_COUNT:
        return "average_weights"

    # 如果一致性检验通过，继续收集样本
    if state["passed_consistency"]:
        return "llm_ahp_scoring"

    # 一致性检验失败
    # 如果重试次数超过最大值，强制进入权重平均（使用现有样本）
    if state.get("retry_count", 0) >= state.get("max_retries", 3):
        return "average_weights"

    # 否则重试
    return "llm_ahp_scoring"


def create_risk_assessment_graph():
    """创建风险评估 LangGraph"""

    workflow = StateGraph(RiskAssessmentState)

    # 添加节点
    workflow.add_node("llm_ahp_scoring", llm_ahp_scoring_node)
    workflow.add_node("parse_json", parse_json_node)
    workflow.add_node("consistency_check", consistency_check_node)
    workflow.add_node("average_weights", average_weights_node)
    workflow.add_node("generate_risk_map", generate_risk_map_node)

    # 设置入口 - 直接开始 AHP 打分
    workflow.set_entry_point("llm_ahp_scoring")
    workflow.add_edge("llm_ahp_scoring", "parse_json")
    workflow.add_edge("parse_json", "consistency_check")

    # 条件边: 一致性检验
    workflow.add_conditional_edges(
        "consistency_check",
        _should_continue,
        {
            "average_weights": "average_weights",
            "llm_ahp_scoring": "llm_ahp_scoring"
        }
    )

    workflow.add_edge("average_weights", "generate_risk_map")
    workflow.add_edge("generate_risk_map", END)

    return workflow.compile()


def run_risk_assessment(
    user_description: str,
    fishnet_path: str,
    output_dir: str = "data/output",
    water_points_path: str = None
) -> dict:
    """
    运行风险评估流程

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
        "llm_output": None,
        "ahp_json": None,
        "exposure_matrix": None,
        "vulnerability_matrix": None,
        "all_samples": [],
        "sample_count": 0,
        "consistency_result": None,
        "passed_consistency": False,
        "final_weights": None,
        "output_dir": output_dir,
        "json_output_path": None,
        "risk_map_path": None,
        "current_step": "",
        "error_message": None,
        "retry_count": 0,
        "max_retries": 3
    }

    # 增加递归限制以支持20次样本收集
    config = {"recursion_limit": 50}
    result = app.invoke(initial_state, config)
    return result