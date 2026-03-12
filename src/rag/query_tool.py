# -*- coding: utf-8 -*-
"""
RAG 查询工具 - LangChain Tool 格式
"""
from langchain_core.tools import tool
import logging

logger = logging.getLogger(__name__)

# 6个评估因子的查询关键词
FACTOR_KEYWORDS = {
    "地形地貌": "高程 坡度 洼地 DEM 地势低洼 汇水区 地形起伏",
    "不透水地表": "不透水率 地表硬化 径流系数 建筑密度 水泥路面",
    "植被覆盖": "NDVI 植被覆盖度 绿地率 冠层截留 土壤入渗",
    "TWI": "地形湿度指数 TWI 汇流累积量 土壤饱和 潜在积水区",
    "人口密度": "人口分布 受灾人口 居住区 脆弱性 暴露度",
    "道路密度": "路网密度 下穿立交 交通瘫痪 道路积水 行洪通道"
}


@tool
def query_rag_knowledge(query: str, mode: str = "hybrid") -> str:
    """
    从城市内涝知识库检索相关内容（单次查询）

    Args:
        query: 查询文本，描述需要检索的城市内涝相关信息
        mode: 查询模式
            - "hybrid": 结合局部图谱和全局语义 (推荐)
            - "local": 基于知识图谱的局部实体关系
            - "global": 基于全局语义相似性
            - "naive": 纯向量检索

    Returns:
        检索到的相关知识内容

    Examples:
        >>> result = query_rag_knowledge.invoke({
        ...     "query": "北京721暴雨内涝成因分析",
        ...     "mode": "hybrid"
        ... })
    """
    from .lightrag_config import query_rag_sync

    logger.info(f"RAG 查询: query={query[:50]}..., mode={mode}")

    try:
        result = query_rag_sync(query, mode=mode)
        logger.info(f"RAG 查询成功，返回 {len(result)} 字符")
        return result
    except Exception as e:
        logger.error(f"RAG 查询失败: {e}")
        return f"检索失败: {str(e)}"


@tool
def query_rag_all_factors(user_description: str, mode: str = "hybrid") -> str:
    """
    查询所有6个评估因子的相关知识

    固定查询地形地貌、不透水地表、植被覆盖、TWI、人口密度、道路密度六个因子类别的知识，
    将结果合并作为完整的补充上下文提供给 LLM。

    Args:
        user_description: 用户场景描述（用于日志记录）
        mode: 查询模式
            - "hybrid": 结合局部图谱和全局语义 (推荐)
            - "naive": 纯向量检索（更快但精度较低）

    Returns:
        合并后的所有因子检索结果，按因子类别分组

    Examples:
        >>> result = query_rag_all_factors.invoke({
        ...     "user_description": "郑州市遭遇特大暴雨，地势低洼地区积水严重",
        ...     "mode": "hybrid"
        ... })
    """
    from .lightrag_config import query_rag_sync

    logger.info(f"开始查询所有6个因子的相关知识...")

    all_results = []
    for factor_name, keywords in FACTOR_KEYWORDS.items():
        try:
            result = query_rag_sync(keywords, mode=mode)
            all_results.append(f"## {factor_name}\n{result}")
            logger.info(f"  ✓ {factor_name}: {len(result)} 字符")
        except Exception as e:
            error_msg = f"查询失败: {str(e)}"
            all_results.append(f"## {factor_name}\n{error_msg}")
            logger.warning(f"  ✗ {factor_name}: {error_msg}")

    combined = "\n\n".join(all_results)
    logger.info(f"所有因子查询完成，总计 {len(combined)} 字符")
    return combined

