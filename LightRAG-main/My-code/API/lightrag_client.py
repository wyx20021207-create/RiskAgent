import requests
import json
import logging

# --- 配置区 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
LIGHTRAG_API_URL = "http://0.0.0.0:9621/query"


class LightRAGClient:
    """
    一个用于与 LightRAG 服务器进行交互并解析核心结果的客户端。
    """

    def __init__(self, api_url: str):
        self.api_url = api_url
        logging.info(f"客户端已初始化，目标API: {self.api_url}")

    def query_and_parse(self, user_query: str, mode: str = "global", params: dict = None) -> dict:
        """
        发送查询，并从服务器的响应中智能解析出核心的分析结果JSON。

        :param user_query: 用户的查询文本。
        :param mode: 查询模式。
        :param params: 额外的高级参数。
        :return: 解析出的核心分析结果字典，如果失败则返回None。
        """

        default_params = {
            "only_need_context": False,
            "only_need_prompt": False,
            "response_type": "string",
            "top_k": 5,
            "chunk_top_k": 3,
            "max_entity_tokens": 2048,
            "max_relation_tokens": 2048,
            "max_total_tokens": 8192,
            "conversation_history": [],
            "history_turns": 0,
            "user_prompt": "",
            "enable_rerank": False
        }

        if params:
            default_params.update(params)

        request_payload = {
            "query": user_query,
            "mode": mode,
            **default_params
        }

        logging.info(f"正在发送请求到 {self.api_url} (模式: {mode})")

        try:
            response = requests.post(self.api_url, json=request_payload, timeout=120)
            response.raise_for_status()

            # --- 核心修改：增加解析逻辑 ---
            full_response_data = response.json()
            logging.info("请求成功，正在解析核心响应内容...")

            # 1. 假设核心内容在 'response' 字段中，且它是一个字符串
            response_string = full_response_data.get("response")

            if not response_string or not isinstance(response_string, str):
                logging.error("服务器响应中未找到'response'字段或其不是字符串。")
                logging.debug(f"完整响应: {full_response_data}")
                return None

            # 2. 尝试将这个字符串解析为JSON
            #    LLM的输出有时可能不是完美的JSON，所以这里需要try-except
            try:
                # 智能查找JSON的开始和结束位置，以处理前后可能存在的非JSON文本
                json_start = response_string.find('{')
                json_end = response_string.rfind('}')
                if json_start != -1 and json_end != -1:
                    json_string = response_string[json_start: json_end + 1]
                    parsed_json = json.loads(json_string)
                    logging.info("成功从响应字符串中解析出核心JSON。")
                    return parsed_json
                else:
                    logging.error("在响应字符串中未能定位到JSON的开始'{'或结束'}'。")
                    return None
            except json.JSONDecodeError as json_err:
                logging.error(f"解析核心内容为JSON时失败: {json_err}")
                logging.error(f"无法解析的字符串内容: {response_string}")
                return None
            # --- 解析逻辑结束 ---

        except requests.exceptions.HTTPError as e:
            # ... (错误处理部分保持不变) ...
            logging.error(f"HTTP错误: {e.response.status_code} {e.response.reason}")
            logging.error(f"服务器返回的详细信息: {e.response.text}")
            return None
        except requests.exceptions.RequestException as e:
            logging.error(f"请求失败: {e}")
            return None


# --- 如何使用 ---
if __name__ == "__main__":

    # 1. 创建客户端实例
    client = LightRAGClient(api_url=LIGHTRAG_API_URL)

    # 2. 从文件加载灾情描述
    try:
        with open("input.txt", 'r', encoding='utf-8') as f:
            disaster_description = f.read().strip()
        logging.info("成功从 'input.txt' 文件中加载灾情描述。")
    except FileNotFoundError:
        logging.error("错误: 未找到 'input.txt' 文件。请先创建该文件并填入灾情描述。")
        exit()

    # 3. 调用新的 query_and_parse 方法
    parsed_result = client.query_and_parse(disaster_description)

    # 4. 处理并保存最终的、干净的JSON结果
    if parsed_result:
        output_filename = "output.json"
        print("\n" + "=" * 20 + " 最终解析结果 " + "=" * 20)

        # 打印美化后的干净JSON
        print(json.dumps(parsed_result, indent=2, ensure_ascii=False))

        # 将这个干净的JSON保存到文件
        with open(output_filename, "w", encoding="utf-8") as f:
            json.dump(parsed_result, f, indent=2, ensure_ascii=False)
        logging.info(f"解析后的核心结果已保存到 '{output_filename}' 文件中。")

        print("=" * 55 + "\n")
    else:
        logging.error("未能从API获取并解析出有效结果。")