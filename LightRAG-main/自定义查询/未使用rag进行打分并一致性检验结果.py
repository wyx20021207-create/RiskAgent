import json
import re
import numpy as np
import os
from typing import List, Dict, Tuple


# ================= AHP 计算函数 =================
def calculate_ahp(matrix_data: List[List[float]], factor_names: List[str]) -> Dict:
    """计算 AHP 权重和一致性指标"""
    matrix = np.array(matrix_data, dtype=float)
    n = matrix.shape[0]

    # 1. 权重计算（算术平均法）
    col_sum = matrix.sum(axis=0)
    norm_matrix = matrix / col_sum
    weights = norm_matrix.mean(axis=1)

    # 2. 一致性检验
    Aw = np.dot(matrix, weights)
    lambda_max = np.mean(Aw / weights)

    if n > 1:
        CI = (lambda_max - n) / (n - 1)
    else:
        CI = 0

    RI_dict = {1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}
    RI = RI_dict.get(n, 1.49)
    CR = 0 if n <= 2 else CI / RI

    return {
        "weights": weights,
        "lambda_max": lambda_max,
        "CI": CI,
        "RI": RI,
        "CR": CR,
        "factor_names": factor_names
    }


# ================= 文件解析函数 =================
def parse_output_file(file_path: str) -> Tuple[Dict, Dict]:
    """解析输出文件，提取暴露层和脆弱层的 AHP 数据"""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 提取 JSON
    match = re.search(r'\{.*\}', content, re.DOTALL)
    if not match:
        return None, None

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, None

    exposure = data.get("exposure_ahp")
    vulnerability = data.get("vulnerability_ahp")

    return exposure, vulnerability


# ================= 统计分析函数 =================
def analyze_weights_statistics(all_weights: List[np.ndarray], factor_names: List[str], layer_name: str):
    """分析多次运行结果的权重统计特性"""
    print(f"\n{'='*80}")
    print(f"{layer_name} - 权重统计分析（{len(all_weights)} 次运行）")
    print(f"{'='*80}")

    # 转换为 numpy array（行：运行次数，列：因子数量）
    weights_matrix = np.array(all_weights)
    n_factors = weights_matrix.shape[1]

    # 计算统计量
    mean_weights = weights_matrix.mean(axis=0)
    std_weights = weights_matrix.std(axis=0, ddof=1)  # 样本标准差
    cv_weights = (std_weights / mean_weights * 100)  # 变异系数（百分比）

    # 打印结果表格
    print(f"\n{'因子名称':<25} {'均值':>10} {'标准差':>10} {'变异系数(%)':>12} {'95%置信区间':>20}")
    print("-" * 80)

    for i, name in enumerate(factor_names):
        # 计算 95% 置信区间
        se = std_weights[i] / np.sqrt(len(all_weights))
        ci_lower = mean_weights[i] - 1.96 * se
        ci_upper = mean_weights[i] + 1.96 * se
        ci_str = f"[{ci_lower:.4f}, {ci_upper:.4f}]"

        print(f"{name:<25} {mean_weights[i]:>10.4f} {std_weights[i]:>10.4f} {cv_weights[i]:>12.2f}% {ci_str:>20}")

    # 整体一致性评估
    print("\n" + "-" * 80)
    avg_cv = cv_weights.mean()
    print(f"平均变异系数: {avg_cv:.2f}%")

    if avg_cv < 10:
        print("一致性评估: ✅ 优秀（变异系数 < 10%）")
    elif avg_cv < 20:
        print("一致性评估: ⚠️  良好（变异系数 10%-20%）")
    elif avg_cv < 30:
        print("一致性评估: ⚠️  一般（变异系数 20%-30%）")
    else:
        print("一致性评估: ❌ 较差（变异系数 ≥ 30%）")

    return {
        "mean": mean_weights,
        "std": std_weights,
        "cv": cv_weights,
        "avg_cv": avg_cv
    }


def analyze_consistency_ratio(all_cr: List[float], layer_name: str):
    """分析一致性比率（CR）的分布"""
    print(f"\n{'='*80}")
    print(f"{layer_name} - 一致性比率（CR）分析")
    print(f"{'='*80}")

    cr_array = np.array(all_cr)
    passed = (cr_array < 0.1).sum()
    total = len(cr_array)

    print(f"CR 均值: {cr_array.mean():.4f}")
    print(f"CR 标准差: {cr_array.std():.4f}")
    print(f"CR 范围: [{cr_array.min():.4f}, {cr_array.max():.4f}]")
    print(f"\n通过一致性检验（CR < 0.1）: {passed}/{total} ({passed/total*100:.1f}%)")

    if passed == total:
        print("✅ 所有运行都通过了一致性检验！")
    elif passed >= total * 0.8:
        print("⚠️  大部分运行通过了一致性检验")
    else:
        print("❌ 多次运行的一致性较差，建议重新评估")


# ================= 主函数 =================
def main():
    INPUT_DIR = "output_不使用rag"

    print("="*80)
    print("未使用 RAG - AHP 打分结果一致性检验")
    print("="*80)

    # 检查目录
    if not os.path.exists(INPUT_DIR):
        print(f"❌ 错误: 找不到目录 {INPUT_DIR}")
        print(f"请先运行: python 未使用rag进行打分.py")
        return

    # 读取所有输出文件
    files = sorted([f for f in os.listdir(INPUT_DIR) if f.startswith("output_") and f.endswith(".txt")])

    if not files:
        print(f"❌ 错误: {INPUT_DIR} 目录中没有找到输出文件")
        return

    print(f"找到 {len(files)} 个输出文件")

    # 解析所有文件
    exposure_results = []
    vulnerability_results = []
    exposure_cr_list = []
    vulnerability_cr_list = []

    for file in files:
        file_path = os.path.join(INPUT_DIR, file)
        exposure, vulnerability = parse_output_file(file_path)

        if exposure and "matrix" in exposure:
            result = calculate_ahp(exposure["matrix"], exposure["factors"])
            exposure_results.append(result["weights"])
            exposure_cr_list.append(result["CR"])

        if vulnerability and "matrix" in vulnerability:
            result = calculate_ahp(vulnerability["matrix"], vulnerability["factors"])
            vulnerability_results.append(result["weights"])
            vulnerability_cr_list.append(result["CR"])

    # 暴露层分析
    if exposure_results:
        analyze_weights_statistics(
            exposure_results,
            ["Elevation", "Impervious_Surface", "Vegetation", "TWI"],
            "暴露层 (Exposure)"
        )
        analyze_consistency_ratio(exposure_cr_list, "暴露层")

    # 脆弱层分析
    if vulnerability_results:
        analyze_weights_statistics(
            vulnerability_results,
            ["Population_Density", "Road_Density"],
            "脆弱层 (Vulnerability)"
        )
        analyze_consistency_ratio(vulnerability_cr_list, "脆弱层")

    # 总体结论
    print("\n" + "="*80)
    print("分析完成！")
    print("="*80)
    print("\n📊 结论摘要:")
    print("  - 变异系数（CV）反映了多次运行结果的离散程度")
    print("  - CV 越小，说明模型输出越稳定、一致性越好")
    print("  - CR < 0.1 表示判断矩阵通过一致性检验")
    print("\n💡 建议:")
    print("  - 如果 CV > 30%，说明模型输出不稳定，需要调整提示词或使用更强的模型")
    print("  - 对比使用 RAG 和不使用 RAG 的结果，可以评估知识库的影响")
    print("="*80)


if __name__ == "__main__":
    main()
