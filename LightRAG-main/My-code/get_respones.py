import requests
import json
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BACKEND_BASE_URL = "http://localhost:9621"
INPUT_SCENARIO_FILE = "scenario.txt"
OUTPUT_RESPONSE_FILE = "response.json"


def read_query_from_file(input_filename: str) -> str:
    try:
        with open(input_filename, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except FileNotFoundError:
        logging.error(f"错误：输入文件 '{input_filename}' 未找到。")
        return None
    except Exception as e:
        logging.error(f"读取文件 '{input_filename}' 时发生错误: {e}")
        return None

def get_and_save_reply(user_query: str, output_filename: str):
    api_url = f"{BACKEND_BASE_URL}/query"

    # ==================== 核心修改：移除 'ids' 字段 ====================
    request_payload = {
        "query": user_query,
        "mode": "global",
        "only_need_context": False,
        "only_need_prompt": False,
        "response_type": "string",
        "enable_rerank": False,
        "top_k": 5,
        "chunk_top_k": 3,
        "max_entity_tokens": 2048,
        "max_relation_tokens": 2048,
        "max_total_tokens": 8192,
        "conversation_history": [],
        "history_turns": 0,
        # "ids": [], # <-- 已被移除
        "user_prompt": ""
    }
    # =====================================================================

    logging.info(f"正在向后端 '{api_url}' 发送请求...")

    try:
        response = requests.post(api_url, json=request_payload)
        response.raise_for_status()
        reply_data = response.json()

        try:
            with open(output_filename, 'w', encoding='utf-8') as f:
                json.dump(reply_data, f, indent=2, ensure_ascii=False)
            logging.info(f"完整的JSON回复已成功保存到文件: {output_filename}")
        except IOError as e:
            logging.error(f"写入文件 {output_filename} 失败: {e}")

    except requests.exceptions.RequestException as e:
        logging.error(f"请求失败: {e}")
    except json.JSONDecodeError:
        logging.error("解析JSON响应失败。")
        with open(output_filename, 'w', encoding='utf-8') as f:
            f.write(response.text)
        logging.info(f"原始响应文本已保存到: {output_filename}")


if __name__ == "__main__":
    logging.info(f"正在从文件 '{INPUT_SCENARIO_FILE}' 读取灾情描述...")
    query_text = read_query_from_file(INPUT_SCENARIO_FILE)

    if query_text:
        get_and_save_reply(query_text, OUTPUT_RESPONSE_FILE)
    else:
        logging.error("因无法读取输入文件，程序已终止。")