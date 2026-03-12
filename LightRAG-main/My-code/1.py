import requests
import json


class LightRAGClient:
    def __init__(self, base_url="http://localhost:9621", api_key=None):
        self.base_url = base_url
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def query(self, question, mode="mix", top_k=50):
        """
        执行一次完整的查询，并一次性返回结果。
        """
        payload = {
            "query": question,
            "mode": mode,
            "top_k": top_k
        }
        try:
            response = requests.post(
                f"{self.base_url}/api/query",
                headers=self.headers,
                json=payload
            )
            # 确保请求成功
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"请求出错: {e}")
            return None

    def stream_query(self, question, mode="hybrid"):
        """
        执行流式查询，并逐块返回结果。
        """
        payload = {
            "query": question,
            "mode": mode
        }
        try:
            response = requests.post(
                f"{self.base_url}/api/query/stream",
                headers=self.headers,
                json=payload,
                stream=True
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if line:
                    # 解码字节流
                    decoded_line = line.decode('utf-8')
                    try:
                        data = json.loads(decoded_line)
                        # LightRAG的流式响应可能包含不同类型的事件
                        if "event" in data and data["event"] == "data":
                            yield data.get("data", "")
                    except json.JSONDecodeError:
                        print(f"无法解析的JSON行: {decoded_line}")

        except requests.exceptions.RequestException as e:
            print(f"流式请求出错: {e}")


# --- 使用示例 ---

# 0. 确保你的LightRAG服务正在 http://localhost:9621 运行

# 1. 创建客户端实例
client = LightRAGClient()

# 2. 执行普通查询
print("--- 开始执行普通查询 ---")
question = "LightRAG支持哪些存储后端？"
result = client.query(question)

# 3. 检查并打印查询结果
if result:
    # 先打印整个返回的JSON对象，以便了解其结构
    print("完整的查询结果:")
    print(json.dumps(result, indent=4, ensure_ascii=False))

    # 根据你看到的结构，调整下面的代码来提取需要的信息
    # 假设最终的答案在 result['answer']['response'] 中（这只是一个猜测！）
    # 请根据上面打印出的实际结果来修改这里的路径
    final_answer = result.get("answer", {}).get("response") # 使用 .get() 更安全
    if final_answer:
        print("\n提取到的最终答案:")
        print(final_answer)
    else:
        print("\n在返回结果中未直接找到 'answer.response'。请检查上面的完整结果。")
else:
    print("普通查询失败或未返回结果。")

print("\n--- 普通查询结束 ---\n")


# 4. 执行流式查询
print("--- 开始执行流式查询 ---")
stream_question = "请详细说明LightRAG的架构设计"
full_stream_response = []
for chunk in client.stream_query(stream_question):
    print(chunk, end="", flush=True)
    full_stream_response.append(chunk)

# 在流式输出结束后加一个换行符
print()
print("\n--- 流式查询结束 ---")