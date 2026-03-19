# -*- coding: utf-8 -*-
"""
LLM AHP 打分链 - 使用硅基流动 deepseek-v3 + LightRAG 知识增强
"""
import sys
import logging
from pathlib import Path
from langchain_core.output_parsers import StrOutputParser

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.model_config import get_llm
from src.prompts.ahp_prompt import create_ahp_prompt

logger = logging.getLogger(__name__)


def create_ahp_chain():
    """创建 AHP 打分链"""
    llm = get_llm(temperature=0)
    prompt = create_ahp_prompt()
    return prompt | llm | StrOutputParser()


def run_ahp_scoring(user_description: str, use_rag: bool = True) -> str:
    """
    运行 AHP 打分 (带 RAG 知识增强)

    Args:
        user_description: 用户暴雨场景描述
        use_rag: 是否使用 RAG 检索 (默认 True)

    Returns:
        LLM 输出的 JSON 文本
    """
    # RAG 检索所有6个因子的相关知识作为补充
    rag_context = ""
    if use_rag:
        try:
            from src.rag.query_tool import query_rag_all_factors

            logger.info("正在从知识库检索6个因子的相关知识...")
            rag_context = query_rag_all_factors.invoke({
                "user_description": user_description,
                "mode": "hybrid"
            })
            logger.info(f"知识库检索完成，获得 {len(rag_context)} 字符补充上下文")
        except Exception as e:
            logger.warning(f"RAG 检索失败，继续使用原始描述: {e}")
            rag_context = ""

    # 调用 LLM 进行 AHP 打分（场景描述 + 知识库补充）
    logger.info("准备调用 LLM 进行 AHP 打分...")
    chain = create_ahp_chain()
    logger.info(f"AHP 链已创建，开始调用 LLM (user_description: {len(user_description)} 字符, rag_context: {len(rag_context)} 字符)")
    result = chain.invoke({
        "user_description": user_description,
        "rag_context": rag_context
    })
    logger.info(f"LLM 调用完成，获得结果: {len(result)} 字符")
    return result