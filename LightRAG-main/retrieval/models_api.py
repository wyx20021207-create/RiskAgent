# your_project/models_api.py

import requests
import json
import random

# --- 请在此处配置您的API信息 ---
SILICON_FLOW_API_BASE = "https://api.siliconflow.cn/v1"  # 例如: "https://api.siliconflow.cn/v1"
API_KEY = "sk-dtblaoabbjzxplnzhrezozcdqnegwlhgbkjpqfirtpocpprb"


def get_embedding(text: str) -> list[float]:
    """
    使用硅基流动平台的bge-m3模型获取文本的嵌入向量。

    Args:
        text (str): 需要嵌入的文本。

    Returns:
        list[float]: 文本的向量表示。
    """
    print(f"INFO: [REAL_API] Generating embedding for: '{text[:30]}...'")
    headers = {"Authorization": f"Bearer {API_KEY}"}
    payload = {"model": "BAAI/bge-m3", "input": text}
    try:
        response = requests.post(f"{SILICON_FLOW_API_BASE}/embeddings", json=payload, headers=headers)
        response.raise_for_status()
        return response.json()['data'][0]['embedding']
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Error calling embedding API: {e}")
        return []


def get_llm_analysis(prompt: str) -> str:
    """
    使用硅基流动平台的Qwen3-8B模型获取专家分析。

    Args:
        prompt (str): 发送给LLM的完整Prompt。

    Returns:
        str: LLM返回的原始JSON字符串。
    """
    print("INFO: [REAL_API] Calling Qwen3-8B for expert analysis...")
    headers = {"Authorization": f"Bearer {API_KEY}"}
    payload = {
        "model": "Qwen/Qwen3-8B",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "response_format": {"type": "json_object"}
    }
    try:
        response = requests.post(f"{SILICON_FLOW_API_BASE}/chat/completions", json=payload, headers=headers)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Error calling LLM API: {e}")
        return '{"error": "API call failed", "details": "' + str(e) + '"}'