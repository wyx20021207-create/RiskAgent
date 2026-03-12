import requests
import json
import os
import sys

# 配置
LIGHTRAG_SERVER_URL = "http://localhost:9621/query"
SCENARIO_FILE = "scenario.txt"
OUTPUT_REPORT_FILE = "output_new/output_1.txt"


def process_scenario():
    # 1. 检查场景文件是否存在
    if not os.path.exists(SCENARIO_FILE):
        print(f"错误: 找不到文件 {SCENARIO_FILE}。请确保该文件在当前目录下。", flush=True)
        # 创建一个示例文件以便演示
        with open(SCENARIO_FILE, "w", encoding="utf-8") as f:
            f.write(
                "当前场景：2024年7月，长江流域遭遇百年一遇特大暴雨，水位持续上涨。某城市位于下游冲积平原，地形平坦，排涝设施老化。市区内不仅有高密度的老旧居民区，还有多条交通主干道。植被覆盖率较低，不透水地表比例约为75%。请评估该区域的洪水风险权重。")
        print(f"已创建一个示例 {SCENARIO_FILE}，请修改其内容后重新运行，或直接使用此示例。", flush=True)

    # 2. 读取场景描述
    try:
        with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
            scenario_content = f.read().strip()
        print(f"已读取场景文件，长度: {len(scenario_content)} 字符", flush=True)
    except Exception as e:
        print(f"读取场景文件失败: {e}", flush=True)
        return

    # 3. 构造请求 Payload
    # 注意：我们将场景描述直接作为 query 发送。
    # 这样 LightRAG 会用它去检索相关的知识（KG/Docs），
    # 并且由于我们修改了 System Prompt，这个内容也会出现在 {user_prompt} 位置
    payload = {
        "query": scenario_content,
        "mode": "bypass",  # 混合检索模式通常效果最好
        "stream": False  # 关闭流式，方便一次性获取
    }

    print("正在向 LightRAG 服务器发送请求...", flush=True)

    try:
        response = requests.post(LIGHTRAG_SERVER_URL, json=payload, timeout=300)  # 设置较长的超时，因为生成报告可能需要时间
        response.raise_for_status()

        # 4. 解析响应
        data = response.json()

        # LightRAG 的返回结构通常是 {"response": "..."}
        llm_output = data.get("response", "")

        if not llm_output:
            # 尝试查看是否有错误信息
            print("警告: 响应中没有找到 'response' 字段。", flush=True)
            print("完整响应内容:", json.dumps(data, ensure_ascii=False, indent=2), flush=True)
            return

        # 5. 保存结果到文件
        with open(OUTPUT_REPORT_FILE, "w", encoding="utf-8") as f:
            f.write(llm_output)

        print("=" * 40, flush=True)
        print(f"成功！完整报告已保存至: {OUTPUT_REPORT_FILE}", flush=True)
        print("=" * 40, flush=True)

        # 打印预览（前500字符）
        print("报告预览:\n")
        print(llm_output[:500] + "..." if len(llm_output) > 500 else llm_output)

    except requests.exceptions.ConnectionError:
        print(f"连接失败: 无法连接到 {LIGHTRAG_SERVER_URL}。", flush=True)
        print("请确保您已经运行了 'python custom_lightrag_server.py' 启动了服务。", flush=True)
    except requests.exceptions.Timeout:
        print("请求超时: 服务器生成报告花费了太长时间。", flush=True)
    except Exception as e:
        print(f"发生错误: {e}", flush=True)


if __name__ == "__main__":
    process_scenario()