# -*- coding: utf-8 -*-
"""
LangGraph 节点函数
"""
import json
import logging
from langchain_core.messages import AIMessage
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.graph.state import RiskAssessmentState
from src.graph.tools.consistency_tool import check_consistency
from src.graph.tools.weight_tool import average_weights
from src.graph.tools.risk_map_tool import generate_risk_map
from src.chains.ahp_chain import run_ahp_scoring

logger = logging.getLogger(__name__)


def llm_ahp_scoring_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """LLM AHP 打分节点"""
    logger.info("=== 节点: llm_ahp_scoring ===")

    llm_output = run_ahp_scoring(state["user_description"])
    state["llm_output"] = llm_output

    state["messages"].append(AIMessage(content=f"🤖 LLM 打分完成"))

    return state


def parse_json_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """解析 JSON 节点"""
    logger.info("=== 节点: parse_json ===")

    llm_output = state["llm_output"]

    # 提取 JSON
    if "```json" in llm_output:
        json_start = llm_output.find("```json") + 7
        json_end = llm_output.find("```", json_start)
        json_str = llm_output[json_start:json_end].strip()
    else:
        json_str = llm_output.strip()

    # 解析
    ahp_json = json.loads(json_str)
    state["ahp_json"] = ahp_json
    state["exposure_matrix"] = ahp_json["exposure_ahp"]["matrix"]
    state["vulnerability_matrix"] = ahp_json["vulnerability_ahp"]["matrix"]

    state["messages"].append(AIMessage(content=f"📋 JSON 解析成功"))

    return state


def consistency_check_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """一致性检验节点"""
    logger.info("=== 节点: consistency_check ===")

    result = check_consistency.invoke({
        "exposure_matrix": state["exposure_matrix"],
        "vulnerability_matrix": state["vulnerability_matrix"]
    })

    state["consistency_result"] = result

    # 检查是否通过一致性检验 (CR < 0.1)
    passed = result["combined_cr"] < 0.1
    state["passed_consistency"] = passed

    if passed:
        # 使用新列表而不是原地修改
        new_sample = {
            "exposure_weights": result["exposure_weights"],
            "vulnerability_weights": result["vulnerability_weights"],
            "exposure_matrix": state["exposure_matrix"],
            "vulnerability_matrix": state["vulnerability_matrix"],
            "exposure_cr": result["exposure_cr"],
            "vulnerability_cr": result["vulnerability_cr"],
            "combined_cr": result["combined_cr"]
        }
        state["all_samples"] = state["all_samples"] + [new_sample]
        state["sample_count"] = len(state["all_samples"])
        # 重置重试计数
        state["retry_count"] = 0
    else:
        # 增加重试计数
        state["retry_count"] = state.get("retry_count", 0) + 1

    status = "✅ 通过" if passed else "❌ 未通过"
    state["messages"].append(AIMessage(
        content=f"🔍 一致性检验 {status}\n" +
                 f"  • 综合CR: {result['combined_cr']:.4f}\n" +
                 f"  • 样本数: {state['sample_count']}\n" +
                 f"  • 重试次数: {state.get('retry_count', 0)}"
    ))

    return state


def average_weights_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """平均权重节点"""
    logger.info("=== 节点: average_weights ===")

    result = average_weights.invoke({"all_samples": state["all_samples"]})

    exp_factors = ["地形高程", "不透水地表", "植被覆盖", "地形湿度指数"]
    vul_factors = ["人口密度", "道路密度"]

    final_weights = {}
    final_weights.update(dict(zip(exp_factors, result["exposure_weights"])))
    final_weights.update(dict(zip(vul_factors, result["vulnerability_weights"])))

    state["final_weights"] = final_weights

    state["messages"].append(AIMessage(
        content=f"📊 权重平均完成\n" +
                 f"  • 样本数: {result['sample_count']}"
    ))

    return state


def generate_risk_map_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """生成风险地图节点"""
    logger.info("=== 节点: generate_risk_map ===")

    output_path = f"{state['output_dir']}/risk_map.html"

    # 直接使用渔网路径（已包含所有7个因子）
    fishnet_to_use = state["fishnet_path"]

    # 准备生成参数
    gen_params = {
        "fishnet_path": fishnet_to_use,
        "output_html_path": output_path,
        "combined_weights": state["final_weights"]
    }

    # 如果提供了积水点数据，添加到参数中
    if state.get("water_points_path"):
        gen_params["water_points_path"] = state["water_points_path"]

    result = generate_risk_map.invoke(gen_params)

    state["risk_map_path"] = result

    # 保存 JSON 输出（只保存参与平均的样本）
    json_path = f"{state['output_dir']}/ahp_output.json"
    # 根据 TARGET_SAMPLE_COUNT 保存对应数量的样本
    from src.graph.graph import TARGET_SAMPLE_COUNT
    samples_to_save = state["all_samples"][:TARGET_SAMPLE_COUNT]
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "final_weights": state["final_weights"],
            "samples": samples_to_save,
            "sample_count": len(samples_to_save),
            "ahp_json": state["ahp_json"],
            "input_description": state["user_description"],
            "water_points": state.get("water_points_path")
        }, f, ensure_ascii=False, indent=2)

    state["json_output_path"] = json_path

    water_info = f"  • 积水点: {state['water_points_path']}" if state.get("water_points_path") else ""

    state["messages"].append(AIMessage(
        content=f"🎨 风险地图生成完成\n" +
                 f"  • 地图: {result}\n" +
                 f"  • JSON: {json_path}\n" +
                 water_info +
                 f"\n✅ 风险评估流程完成!"
    ))

    return state