# -*- coding: utf-8 -*-
"""
权重平均工具 - 对多次 AHP 打分的权重取平均
"""
from langchain_core.tools import tool
import numpy as np
from typing import List, Dict


@tool
def average_weights(
    all_samples: List[Dict]
) -> Dict:
    """
    对 AHP 打分的权重取平均 (测试模式)

    Args:
        all_samples: 样本列表，每个样本包含:
            {
                "exposure_weights": list,    # 孕灾环境权重 [4]
                "vulnerability_weights": list # 脆弱性权重 [2]
            }

    Returns:
        {
            "exposure_weights": list,    # 平均孕灾环境权重
            "vulnerability_weights": list, # 平均脆弱性权重
            "combined_weights": list,    # 组合权重 [6]
            "sample_count": int          # 实际使用的样本数
        }
    """
    if len(all_samples) == 0:
        raise ValueError(f"样本数量为空，至少需要 1 个样本")

    # 取前 TARGET_SAMPLE_COUNT 个样本
    from src.graph.graph import TARGET_SAMPLE_COUNT
    samples = all_samples[:TARGET_SAMPLE_COUNT]

    # 提取权重
    exp_weights_list = [np.array(s["exposure_weights"]) for s in samples]
    vul_weights_list = [np.array(s["vulnerability_weights"]) for s in samples]

    # 计算平均权重
    avg_exp_weights = np.array(exp_weights_list).mean(axis=0)
    avg_vul_weights = np.array(vul_weights_list).mean(axis=0)

    # 组合权重
    combined_weights = np.concatenate([avg_exp_weights, avg_vul_weights])

    return {
        "exposure_weights": avg_exp_weights.tolist(),
        "vulnerability_weights": avg_vul_weights.tolist(),
        "combined_weights": combined_weights.tolist(),
        "sample_count": len(samples)
    }