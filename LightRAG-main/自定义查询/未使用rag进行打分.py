import requests
import json
import os
import time

# 配置
LIGHTRAG_SERVER_URL = "http://localhost:9621/query"
SCENARIO_FILE = "scenario.txt"
OUTPUT_DIR = "output_不使用rag"
NUM_RUNS = 10  # 运行 10 次

# 灾害场景描述（固定的查询内容）
SCENARIO_QUERY = """
当前场景：2024年7月，长江流域遭遇百年一遇特大暴雨，水位持续上涨。某城市位于下游冲积平原，地形平坦，排涝设施老化。市区内不仅有高密度的老旧居民区，还有多条交通主干道。植被覆盖率较低，不透水地表比例约为75%。

请评估该区域的洪水风险权重，使用 AHP 方法对以下因子进行两两比较并给出判断矩阵：

【暴露性因子】
1. 地形高程 (Elevation)
2. 不透水地表 (Impervious_Surface)
3. 植被覆盖 (Vegetation)
4. 地形湿度指数 (TWI)

【脆弱性因子】
1. 人口密度 (Population_Density)
2. 道路密度 (Road_Density)

请严格按照以下 JSON 格式输出判断矩阵：
{
  "analysis_summary": "分析总结",
  "exposure_ahp": {
    "factors": ["Elevation", "Impervious_Surface", "Vegetation", "TWI"],
    "matrix": [[1, x, x, x], [x, 1, x, x], [x, x, 1, x], [x, x, x, 1]],
    "evidence_citation": "证据引用"
  },
  "vulnerability_ahp": {
    "factors": ["Population_Density", "Road_Density"],
    "matrix": [[1, x], [x, 1]],
    "evidence_citation": "证据引用"
  }
}
"""


def create_output_directory():
    """创建输出目录"""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"✅ 创建输出目录: {OUTPUT_DIR}")
    else:
        print(f"ℹ️ 输出目录已存在: {OUTPUT_DIR}")


def query_lightrag(scenario_text, run_number):
    """向 LightRAG 发送查询（使用 bypass 模式，不使用 RAG）"""
    payload = {
        "query": scenario_text,
        "mode": "bypass",  # ⚠️ 关键：使用 bypass 模式，跳过知识库检索
        "stream": False
    }

    print(f"\n{'='*60}")
    print(f"第 {run_number}/{NUM_RUNS} 次查询")
    print(f"{'='*60}")
    print("正在向 LightRAG 服务器发送请求（bypass 模式，不使用 RAG）...")

    try:
        response = requests.post(LIGHTRAG_SERVER_URL, json=payload, timeout=300)
        response.raise_for_status()

        data = response.json()
        llm_output = data.get("response", "")

        if not llm_output:
            print("⚠️ 响应中没有找到 'response' 字段")
            print("完整响应内容:", json.dumps(data, ensure_ascii=False, indent=2))
            return None

        # 保存结果
        output_file = os.path.join(OUTPUT_DIR, f"output_{run_number}.txt")
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(llm_output)

        print(f"✅ 成功！结果已保存至: {output_file}")

        # 打印预览
        print("\n报告预览:")
        print(llm_output[:300] + "..." if len(llm_output) > 300 else llm_output)

        return llm_output

    except requests.exceptions.ConnectionError:
        print(f"❌ 连接失败: 无法连接到 {LIGHTRAG_SERVER_URL}")
        print("请确保 LightRAG 服务器已启动：")
        print("  python custom_lightrag_server_new.py --prompt-file prompts/prompt_new.txt")
        return None
    except requests.exceptions.Timeout:
        print("❌ 请求超时")
        return None
    except Exception as e:
        print(f"❌ 发生错误: {e}")
        return None


def main():
    print("="*60)
    print("未使用 RAG 进行 AHP 打分 - 批量查询脚本")
    print("="*60)
    print(f"查询模式: bypass（跳过知识库，直接使用 LLM）")
    print(f"运行次数: {NUM_RUNS}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("="*60)

    # 创建输出目录
    create_output_directory()

    # 执行多次查询
    successful_runs = 0
    failed_runs = 0

    for i in range(1, NUM_RUNS + 1):
        result = query_lightrag(SCENARIO_QUERY, i)

        if result:
            successful_runs += 1
        else:
            failed_runs += 1

        # 如果不是最后一次，等待一段时间再继续
        if i < NUM_RUNS:
            print(f"\n⏳ 等待 2 秒后进行下一次查询...")
            time.sleep(2)

    # 总结
    print("\n" + "="*60)
    print("查询完成！")
    print("="*60)
    print(f"✅ 成功: {successful_runs}/{NUM_RUNS}")
    print(f"❌ 失败: {failed_runs}/{NUM_RUNS}")
    print(f"📁 结果保存在: {OUTPUT_DIR}/")
    print("\n下一步: 运行一致性检验脚本")
    print("  python 未使用rag进行打分并一致性检验结果.py")
    print("="*60)


if __name__ == "__main__":
    main()
