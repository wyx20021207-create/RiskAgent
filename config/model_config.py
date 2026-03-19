# -*- coding: utf-8 -*-
"""
模型配置 - 硅基流动平台 deepseek-v3
"""
import os
from langchain_openai import ChatOpenAI
from typing import Optional

# 硅基流动 API 配置
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
SILICONFLOW_MODEL = "deepseek-ai/DeepSeek-V3"


def get_llm(temperature: float = 0, api_key: Optional[str] = None) -> ChatOpenAI:
    """
    获取硅基流动 deepseek-v3 模型

    Args:
        temperature: 温度参数
        api_key: API 密钥 (可选，默认从环境变量读取)

    Returns:
        ChatOpenAI 实例
    """
    if api_key is None:
        api_key = os.getenv("SILICONFLOW_API_KEY")

    if not api_key:
        raise ValueError(
            "请设置环境变量 SILICONFLOW_API_KEY 或传入 api_key 参数\n"
            "获取 API Key: https://cloud.siliconflow.cn/"
        )

    return ChatOpenAI(
        base_url=SILICONFLOW_BASE_URL,
        model=SILICONFLOW_MODEL,
        api_key=api_key,
        temperature=temperature,
        timeout=120,  # 120秒超时
        request_timeout=120  # 请求超时
    )