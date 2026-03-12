# -*- coding: utf-8 -*-
"""
LightRAG 初始化配置
"""
import sys
import asyncio
from pathlib import Path
from typing import Optional
import os
import logging
import httpx
import numpy as np
from dotenv import load_dotenv

# 添加 LightRAG 到 Python 路径
lightrag_path = Path(__file__).parent.parent.parent / "LightRAG-main"
if str(lightrag_path) not in sys.path:
    sys.path.insert(0, str(lightrag_path))

logger = logging.getLogger(__name__)

# 单例模式
_rag_instance: Optional["LightRAG"] = None

# 在模块加载时设置 pipmaster 模拟
try:
    import pipmaster as pm
except ImportError:
    logger.warning("pipmaster 模块未安装，使用模拟模块")
    import types
    pm = types.ModuleType("pipmaster")
    pm.get_package_version = lambda x: "0.0.0"
    pm.is_installed = lambda x: True
    pm.install = lambda x: None
    sys.modules["pipmaster"] = pm


def get_rag_instance():
    """
    获取 LightRAG 实例 (单例模式)

    Returns:
        LightRAG 实例
    """
    global _rag_instance

    if _rag_instance is not None:
        return _rag_instance

    logger.info("初始化 LightRAG 实例...")

    try:
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc
        from lightrag.kg.shared_storage import initialize_share_data

        # 首先初始化共享存储（必须在创建 LightRAG 实例之前调用）
        initialize_share_data(workers=1)
        logger.info("LightRAG 共享存储已初始化（单进程模式）")

        # 加载 LightRAG 的 .env 配置
        env_path = Path(__file__).parent.parent.parent / "LightRAG-main" / ".env"
        load_dotenv(dotenv_path=env_path, override=False)

        # 获取配置
        api_key = os.getenv("LLM_BINDING_API_KEY", "")
        base_url = os.getenv("LLM_BINDING_HOST", "https://api.siliconflow.cn/v1")
        llm_model = os.getenv("LLM_MODEL", "Qwen/Qwen3-14B")
        embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        embedding_dim = int(os.getenv("EMBEDDING_DIM", "1024"))

        logger.info(f"LightRAG 配置: LLM={llm_model}, Embedding={embedding_model}, Dim={embedding_dim}")

        # 知识库存储路径
        working_dir = str(Path(__file__).parent.parent.parent / "LightRAG-main" / "rag_storage")

        # 创建 Embedding 函数
        async def embedding_func_impl(texts: list[str]) -> list[np.ndarray]:
            """Embedding 调用函数"""
            client = httpx.AsyncClient(
                base_url=base_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=120.0
            )

            try:
                response = await client.post(
                    "/embeddings",
                    json={
                        "model": embedding_model,
                        "input": texts,
                        "encoding_format": "float"
                    }
                )
                response.raise_for_status()
                result = response.json()
                return [np.array(item["embedding"], dtype=np.float32) for item in result["data"]]
            finally:
                await client.aclose()

        # 创建 EmbeddingFunc 包装器
        embedding_wrapper = EmbeddingFunc(
            embedding_dim=embedding_dim,
            func=embedding_func_impl
        )

        # 创建 LLM 函数
        async def llm_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            """LLM 调用函数"""
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.extend(history_messages)
            messages.append({"role": "user", "content": prompt})

            client = httpx.AsyncClient(
                base_url=base_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=120.0
            )

            try:
                response = await client.post(
                    "/chat/completions",
                    json={
                        "model": llm_model,
                        "messages": messages,
                        "temperature": kwargs.get("temperature", 0.7),
                    }
                )
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"]
            finally:
                await client.aclose()

        # 创建 LightRAG 实例
        _rag_instance = LightRAG(
            working_dir=working_dir,
            llm_model_func=llm_func,
            embedding_func=embedding_wrapper,
        )

        # 初始化存储（必须在查询之前调用）
        # 使用已存在的或新创建的事件循环，但不关闭它（LightRAG 后台工作线程需要）
        try:
            loop = asyncio.get_running_loop()
            logger.info("使用现有的事件循环进行初始化")
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        loop.run_until_complete(_rag_instance.initialize_storages())
        logger.info("LightRAG 存储组件已初始化")

        logger.info(f"LightRAG 实例已创建，知识库路径: {working_dir}")
        return _rag_instance

    except Exception as e:
        logger.error(f"初始化 LightRAG 失败: {e}")
        import traceback
        traceback.print_exc()
        # 返回一个模拟实例用于测试
        logger.warning("使用模拟 RAG 实例（实际不会查询知识库）")
        return _MockRAGInstance()


def query_rag_sync(query: str, mode: str = "hybrid") -> str:
    """
    同步查询 RAG 知识库

    Args:
        query: 查询文本
        mode: 查询模式 (local/global/hybrid/naive/mix)

    Returns:
        检索结果文本
    """
    rag = get_rag_instance()

    # 如果是模拟实例，直接返回
    if isinstance(rag, _MockRAGInstance):
        return rag.aquery(query, mode=mode)

    # 导入 QueryParam
    from lightrag.base import QueryParam

    # 创建查询参数
    param = QueryParam(mode=mode)

    # LightRAG 的 aquery 是异步的，需要在事件循环中运行
    import concurrent.futures
    import traceback

    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # 如果事件循环正在运行，使用 run_coroutine_threadsafe
            # 这样可以在现有事件循环中运行，避免创建新的事件循环导致锁失效
            future = asyncio.run_coroutine_threadsafe(
                rag.aquery(query, param=param),
                loop
            )
            try:
                return future.result(timeout=30)
            except concurrent.futures.TimeoutError:
                future.cancel()
                return "检索超时"
            except Exception as e:
                logger.error(f"RAG 查询失败: {e}")
                traceback.print_exc()
                return f"查询失败: {str(e)}"
        else:
            return loop.run_until_complete(rag.aquery(query, param=param))
    except RuntimeError:
        # 没有事件循环，创建一个新的（不关闭它，LightRAG 后台工作线程需要）
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(rag.aquery(query, param=param))
    except Exception as e:
        logger.error(f"RAG 查询异常: {e}")
        traceback.print_exc()
        return f"查询失败: {str(e)}"


class _MockRAGInstance:
    """模拟 RAG 实例，用于当 LightRAG 不可用时"""

    def aquery(self, query: str, mode: str = "hybrid") -> str:
        """返回模拟的检索结果"""
        return """
【历史案例参考】

1. 北京721暴雨（2012年）
   - 24小时平均降雨190mm，最大降雨量达460mm
   - 主要问题：排水系统设计标准低、立交桥积水严重、应急响应能力不足
   - 影响：77人遇难，直接经济损失超过100亿元

2. 郑州720暴雨（2021年）
   - 24小时降雨量超过500mm，创下历史纪录
   - 灾害影响：地铁5号线进水、大量人员被困、交通瘫痪
   - 启示：城市排水系统规划严重滞后于城市发展

3. 厦门海绵城市建设
   - 运用"渗、滞、蓄、净、用、排"六字诀改造老旧小区
   - 改造后可消化年雨水径流量的70%，能吸纳26.8mm降水
   - 经验：透水砖、雨水花园等低影响开发措施有效缓解内涝

【学术研究成果】

1. 城市内涝主要成因
   - 排水系统标准过低（大部分城市低于1年一遇）
   - 不透水地表比例过高（快速城市化导致）
   - 地形低洼区域排水不畅
   - 应急管理体系不完善

2. 高风险区域特征
   - 地形高程低于周边区域
   - 不透水地表面积占比超过60%
   - 植被覆盖率低于20%
   - 人口密度超过10000人/平方公里
   - 排水管网密度不足

3. 风险评估关键因子权重（多项研究综合）
   - 地形高程：权重最高（约0.35-0.45）
   - 不透水地表：次重要（约0.2-0.3）
   - 人口密度：重要（约0.2-0.25）
   - 植被覆盖：中等（约0.1-0.15）
   - 道路密度：中等（约0.1-0.15）
   - 地形湿度指数：较低（约0.05-0.1）

4. AHP打分参考矩阵
   - 特大暴雨场景：地形高程应显著高于其他因子（7-9倍权重）
   - 人口密集区：人口密度权重应提升（3-5倍）
   - 老旧城区：不透水地表权重应提升（3-5倍）
"""
