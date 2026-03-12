import json
import re
import numpy as np
import os


# ================= AHP 计算函数 =================
def calculate_ahp(matrix_data, factor_names, layer_name):
    print(f"\n{'=' * 60}")
    print(f"层级分析：{layer_name}")
    print(f"{'=' * 60}")

    matrix = np.array(matrix_data, dtype=float)
    n = matrix.shape[0]

    # ---------- 1. 权重计算（算术平均法） ----------
    col_sum = matrix.sum(axis=0)
    norm_matrix = matrix / col_sum
    weights = norm_matrix.mean(axis=1)

    # ---------- 2. 一致性检验 ----------
    Aw = np.dot(matrix, weights)
    lambda_max = np.mean(Aw / weights)

    if n > 1:
        CI = (lambda_max - n) / (n - 1)
    else:
        CI = 0

    RI_dict = {
        1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
        6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45
    }
    RI = RI_dict.get(n, 1.49)

    CR = 0 if n <= 2 else CI / RI

    # ---------- 3. 结果输出 ----------
    print(f"矩阵阶数 n          : {n}")
    print(f"最大特征值 λmax     : {lambda_max:.4f}")
    print(f"一致性指标 CI       : {CI:.4f}")
    print(f"随机一致性指标 RI   : {RI}")
    print(f"一致性比率 CR       : {CR:.4f}")

    if CR < 0.1:
        print("一致性检验结果      : ✅ 通过 (CR < 0.1)")
    else:
        print("一致性检验结果      : ❌ 未通过 (CR ≥ 0.1)")

    print("\n因子权重结果：")
    for name, w in zip(factor_names, weights):
        print(f"  - {name:<20}: {w:.4f}  ({w * 100:.2f}%)")

    return weights


# ================= 文件处理函数 =================
def process_file(file_path):
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在：{file_path}")
        return

    print(f"正在读取文件：{file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # ---------- 提取 JSON ----------
    match = re.search(r'\{.*\}', content, re.DOTALL)
    if not match:
        print("❌ 未能在文件中找到 JSON 数据")
        return

    json_str = match.group(0)

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"❌ JSON 解析失败：{e}")
        return

    # ---------- 暴露层 ----------
    if "exposure_ahp" in data:
        calculate_ahp(
            data["exposure_ahp"]["matrix"],
            data["exposure_ahp"]["factors"],
            "暴露层 (Exposure)"
        )
    else:
        print("⚠ 未找到 exposure_ahp")

    # ---------- 脆弱层 ----------
    if "vulnerability_ahp" in data:
        calculate_ahp(
            data["vulnerability_ahp"]["matrix"],
            data["vulnerability_ahp"]["factors"],
            "脆弱层 (Vulnerability)"
        )
    else:
        print("⚠ 未找到 vulnerability_ahp")


# ================= 主入口 =================
if __name__ == "__main__":
    target_file = "D:\Pycharm_WorkSpace\LightRAG-main\output_不使用rag\output_10.txt"  # ← 改成你的文件路径
    process_file(target_file)
