# -*- coding: utf-8 -*-
"""
LangGraph 状态定义
"""
from typing import TypedDict, Annotated, List, Dict, Optional, Sequence, Callable
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage
import operator


def append_samples(left: List[Dict], right: List[Dict]) -> List[Dict]:
    """追加样本到列表"""
    if not left:
        return right
    if not right:
        return left
    return left + right


class RiskAssessmentState(TypedDict):
    """风险评估智能体的全局状态"""

    # 消息历史
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # ========== 输入 ==========
    user_description: str
    fishnet_path: str  # ArcMap 处理好的 7 因子渔网（包含雨量）
    water_points_path: Optional[str]  # 历史积水点数据（可选）

    # ========== AHP 打分 ==========
    llm_output: Optional[str]
    ahp_json: Optional[Dict]
    exposure_matrix: Optional[List[List[float]]]
    vulnerability_matrix: Optional[List[List[float]]]

    # ========== 样本收集 ==========
    all_samples: Annotated[List[Dict], append_samples]
    sample_count: int

    # ========== 一致性检验结果 ==========
    consistency_result: Optional[Dict]
    passed_consistency: bool

    # ========== 最终权重 ==========
    final_weights: Optional[Dict[str, float]]

    # ========== 输出 ==========
    output_dir: str
    json_output_path: Optional[str]
    risk_map_path: Optional[str]

    # ========== 流程控制 ==========
    current_step: str
    error_message: Optional[str]
    retry_count: int
    max_retries: int