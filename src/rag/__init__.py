# -*- coding: utf-8 -*-
"""
RAG 模块 - 基于 LightRAG 的知识检索
"""
from .lightrag_config import get_rag_instance
from .query_tool import query_rag_knowledge

__all__ = ["get_rag_instance", "query_rag_knowledge"]
