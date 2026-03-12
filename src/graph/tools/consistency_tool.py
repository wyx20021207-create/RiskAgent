# -*- coding: utf-8 -*-
"""
一致性检验工具 - 检查 AHP 矩阵的一致性比率 (CR)
"""
from langchain_core.tools import tool
import numpy as np
from typing import Dict, List

# 随机指数 (RI) - Saaty 1980
RANDOM_INDEX = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49
}


def _calculate_weights(matrix: np.ndarray) -> np.ndarray:
    """使用特征值法计算权重"""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues)
    principal_eigenvector = eigenvectors[:, max_idx].real
    return principal_eigenvector / principal_eigenvector.sum()


def _calculate_max_eigenvalue(matrix: np.ndarray, weights: np.ndarray) -> float:
    """计算最大特征值 λ_max"""
    n = len(matrix)
    weighted_sum = (matrix @ weights) / weights
    return weighted_sum.sum() / n


def _calculate_consistency_ratio(matrix: np.ndarray, lambda_max: float) -> float:
    """计算一致性比率 CR"""
    n = len(matrix)
    # 对于 n <= 2 的矩阵，不需要一致性检验（总是完全一致）
    if n <= 2:
        return 0.0

    ci = (lambda_max - n) / (n - 1)  # 一致性指标
    ri = RANDOM_INDEX.get(n, 1.49)     # 随机指数

    # 处理 NaN 或无效的 CI 值
    if not np.isfinite(ci):
        return 1.0  # 返回一个较大的值表示不一致

    if ri == 0:
        return 0.0

    cr = ci / ri  # 一致性比率

    # 确保返回有效值
    if not np.isfinite(cr):
        return 1.0

    return float(cr)


@tool
def check_consistency(
    exposure_matrix: List[List[float]],
    vulnerability_matrix: List[List[float]]
) -> Dict:
    """
    检查 AHP 矩阵的一致性比率 (CR)

    Args:
        exposure_matrix: 孕灾环境打分矩阵 (4x4)
        vulnerability_matrix: 脆弱性打分矩阵 (2x2)

    Returns:
        {
            "passed": bool,           # 是否通过检验 (CR < 0.1)
            "exposure_cr": float,     # 孕灾环境 CR
            "vulnerability_cr": float, # 脆弱性 CR
            "combined_cr": float,     # 综合一致性比率
            "exposure_weights": list, # 孕灾环境权重
            "vulnerability_weights": list # 脆弱性权重
        }
    """
    # 转换为 numpy 数组
    exp_mat = np.array(exposure_matrix)
    vul_mat = np.array(vulnerability_matrix)

    # 计算孕灾环境的一致性
    exp_weights = _calculate_weights(exp_mat)
    exp_lambda_max = _calculate_max_eigenvalue(exp_mat, exp_weights)
    exp_cr = _calculate_consistency_ratio(exp_mat, exp_lambda_max)

    # 计算脆弱性的一致性
    vul_weights = _calculate_weights(vul_mat)
    vul_lambda_max = _calculate_max_eigenvalue(vul_mat, vul_weights)
    vul_cr = _calculate_consistency_ratio(vul_mat, vul_lambda_max)

    # 综合一致性比率 (按矩阵大小加权)
    n_exp, n_vul = len(exp_mat), len(vul_mat)
    combined_cr = (exp_cr * n_exp + vul_cr * n_vul) / (n_exp + n_vul)

    passed = combined_cr < 0.1

    return {
        "passed": passed,
        "exposure_cr": float(exp_cr),
        "vulnerability_cr": float(vul_cr),
        "combined_cr": float(combined_cr),
        "exposure_weights": exp_weights.tolist(),
        "vulnerability_weights": vul_weights.tolist()
    }