import os
import json
import httpx  # 使用 httpx 来处理流式响应
import requests  # 使用 requests 来处理简单的 POST 请求
from dotenv import load_dotenv
from typing import Optional

# 加载 .env 文件中的环境变量
load_dotenv()

# 从环境变量中读取配置
API_BASE_URL = os.getenv("API_BASE_URL")
API_KEY = os.getenv("API_KEY")

# 检查配置是否完整
if not API_BASE_URL:
    print("错误：请在 .env 文件中设置 API_BASE_URL")
    exit(1)
if not API_KEY:
    print("警告：API_KEY 未在 .env 文件中设置。如果服务器需要认证，请求将会失败。")


def query_api_normal(query: str, mode: str = "mix") -> Optional[str]:
    """
    调用 /query 接口，获取一次性的完整响应。

    Args:
        query (str): 你要提出的问题。
        mode (str): 查询模式，例如 'mix', 'naive', 'local' 等。

    Returns:
        Optional[str]: 服务器返回的回答内容，如果出错则返回 None。
    """
    endpoint = f"{API_BASE_URL}/query"

    headers = {
        "Content-Type": "application/json",
    }
    # 如果 API_KEY 存在，则添加到请求头中
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"  # 假设服务器使用 Bearer token 认证

    payload = {
        "query": query,
        "mode": mode,
        # 在这里可以添加更多 QueryRequest 中的参数，例如：
        # "top_k": 5,
        # "response_type": "Bullet Points"
    }

    try:
        print("\n[正在发送请求到 /query ...]")
        response = requests.post(endpoint, headers=headers, json=payload)

        # 检查 HTTP 状态码
        response.raise_for_status()

        response_data = response.json()
        return response_data.get("response")

    except requests.exceptions.RequestException as e:
        print(f"\n--- 请求出错 ---")
        print(f"错误类型: {type(e).__name__}")
        if e.response is not None:
            print(f"状态码: {e.response.status_code}")
            try:
                # 尝试打印服务器返回的详细错误信息
                error_detail = e.response.json().get('detail', e.response.text)
                print(f"详细信息: {error_detail}")
            except json.JSONDecodeError:
                print(f"服务器原始响应: {e.response.text}")
        else:
            print(f"详细信息: {e}")
        return None


async def query_api_stream(query: str, mode: str = "mix"):
    """
    调用 /query/stream 接口，并以流式方式在终端打印响应。

    Args:
        query (str): 你要提出的问题。
        mode (str): 查询模式。
    """
    endpoint = f"{API_BASE_URL}/query/stream"

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/x-ndjson",  # 告诉服务器我们期望接收流式 JSON
    }
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    payload = {
        "query": query,
        "mode": mode,
    }

    try:
        print("\n[正在发送请求到 /query/stream ...]")
        # 使用 httpx.AsyncClient 来处理异步流式请求
        async with httpx.AsyncClient(timeout=None) as client:  # timeout=None 防止长响应超时
            async with client.stream("POST", endpoint, headers=headers, json=payload) as response:

                # 检查初始 HTTP 状态码
                response.raise_for_status()

                print("\n--- 流式回答 ---")
                # 逐行读取流式响应 (NDJSON 格式)
                async for line in response.aiter_lines():
                    if line:
                        try:
                            # 解析每一行作为一个独立的 JSON 对象
                            chunk_data = json.loads(line)
                            if "response" in chunk_data:
                                # 打印 chunk 内容，end="" 防止换行，flush=True 确保立即显示
                                print(chunk_data["response"], end="", flush=True)
                            elif "error" in chunk_data:
                                print(f"\n[流式传输中发生错误]: {chunk_data['error']}")
                        except json.JSONDecodeError:
                            print(f"\n[无法解析的流数据]: {line}")
                print("\n--- 流式传输结束 ---")

    except httpx.HTTPStatusError as e:
        print(f"\n--- 请求出错 ---")
        print(f"状态码: {e.response.status_code}")
        try:
            error_detail = e.response.json().get('detail', e.response.text)
            print(f"详细信息: {error_detail}")
        except json.JSONDecodeError:
            print(f"服务器原始响应: {e.response.text}")
    except httpx.RequestError as e:
        print(f"\n--- 请求出错 ---")
        print(f"错误类型: {type(e).__name__}")
        print(f"详细信息: {e}")


def main():
    """主函数，提供一个交互式的命令行界面。"""
    print("--- LightRAG API 客户端 ---")
    print("输入 'exit' 或 'quit' 退出程序。")

    while True:
        question = input("\n请输入你的问题: ")
        if question.lower() in ["exit", "quit"]:
            break

        # 让用户选择模式
        print("请选择响应模式:")
        print("1. 普通模式 (一次性返回完整答案)")
        print("2. 流式模式 (逐字显示答案，类似 ChatGPT)")
        choice = input("请输入选项 (1/2): ")

        if choice == '1':
            answer = query_api_normal(question)
            if answer:
                print("\n--- 回答 ---")
                print(answer)
        elif choice == '2':
            import asyncio
            # 因为 query_api_stream 是异步函数，需要用 asyncio.run 来执行
            asyncio.run(query_api_stream(question))
        else:
            print("无效的选项，请重新输入。")


if __name__ == "__main__":
    main()