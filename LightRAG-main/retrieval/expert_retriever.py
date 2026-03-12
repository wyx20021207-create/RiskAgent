# your_project/retrieval/expert_retriever.py

import os
import json
import numpy as np
import base64
import struct
import zlib
from typing import List, Dict, Any

# 假设 models_api.py 在同级目录下或Python路径中
from models_api import get_embedding, get_llm_analysis


def decode_vector_string(vector_str: str, expected_dim: int) -> List[float]:
    """
    将经过压缩(zlib)和Base64编码的、使用半精度浮点数(float16)存储的向量字符串
    解码为标准的浮点数(float32)列表。
    """
    try:
        compressed_bytes = base64.b64decode(vector_str)
        decoded_bytes = zlib.decompress(compressed_bytes)
        expected_bytes = expected_dim * 2
        if len(decoded_bytes) != expected_bytes:
            return []
        format_string = f'<{expected_dim}e'
        unpacked_halfs = struct.unpack(format_string, decoded_bytes)
        return [float(h) for h in unpacked_halfs]
    except (base64.binascii.Error, struct.error, zlib.error, TypeError):
        return []


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """计算两个numpy向量之间的余弦相似度。"""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return np.dot(vec_a, vec_b) / (norm_a * norm_b)


class UrbanWaterloggingExpertRetriever:
    """
    一个自包含的、专注于城市内涝领域的专家检索分析器。
    它直接从文件中加载数据，执行混合检索，并管理对话历史。
    """

    def __init__(self, storage_path: str):
        print("--- Initializing Expert Retriever ---")
        self.storage_path = storage_path
        self._load_data()
        self._build_indexes()
        # 初始化一个空列表来存储对话历史
        self.conversation_history: List[Dict[str, str]] = []
        print("--- Retriever Initialized Successfully ---\n")

    def _load_json(self, filename: str) -> Any:
        file_path = os.path.join(self.storage_path, filename)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            print(f"ERROR: Could not load or parse {file_path}: {e}")
            if "vdb" in filename: return {"data": []}
            return {}

    def _load_data(self):
        print("INFO: Loading data from files...")
        entities_data_map = self._load_json("kv_store_full_entities.json")
        relations_data_map = self._load_json("kv_store_full_relations.json")

        self.all_entities_list = []
        if isinstance(entities_data_map, dict):
            for data in entities_data_map.values():
                if isinstance(data, dict) and "entity_names" in data:
                    for entity_name in data["entity_names"]:
                        self.all_entities_list.append({"name": entity_name})

        self.all_relations_list = []
        if isinstance(relations_data_map, dict):
            for data in relations_data_map.values():
                if isinstance(data, dict) and "relation_pairs" in data:
                    for pair in data["relation_pairs"]:
                        if isinstance(pair, list) and len(pair) == 2:
                            self.all_relations_list.append(
                                {"source": pair[0], "target": pair[1], "description": "相关"})

        self.text_chunk_map = self._load_json("kv_store_text_chunks.json")

        vdb_data_obj = self._load_json("vdb_chunks.json")
        self.embedding_dim = vdb_data_obj.get("embedding_dim")
        self.vdb_chunks_list = vdb_data_obj.get("data", [])

        if not all([self.all_entities_list, self.all_relations_list, self.text_chunk_map, self.vdb_chunks_list]):
            raise FileNotFoundError("One or more required data files are missing, empty, or have an unexpected format.")

        print(
            f"INFO: Loaded {len(self.all_entities_list)} total entities, {len(self.all_relations_list)} total relations, {len(self.text_chunk_map)} text chunks.")

    def _build_indexes(self):
        print("INFO: Building internal indexes...")

        self.graph_index = {}
        for rel in self.all_relations_list:
            source, target = rel.get("source"), rel.get("target")
            if source and target:
                if source not in self.graph_index: self.graph_index[source] = []
                if target not in self.graph_index: self.graph_index[target] = []
                self.graph_index[source].append(rel)
                self.graph_index[target].append(rel)

        self.entity_names_set = {entity['name'] for entity in self.all_entities_list}

        if self.vdb_chunks_list and self.embedding_dim:
            print(f"INFO: Expected vector dimension: {self.embedding_dim}")
            valid_embeddings = []
            valid_chunk_ids = []

            for chunk in self.vdb_chunks_list:
                if isinstance(chunk, dict) and 'vector' in chunk and '__id__' in chunk:
                    vector_str = chunk['vector']
                    if vector_str and isinstance(vector_str, str):
                        decoded_vector = decode_vector_string(vector_str, self.embedding_dim)
                        if decoded_vector:
                            valid_embeddings.append(decoded_vector)
                            valid_chunk_ids.append(chunk['__id__'])

            if valid_embeddings:
                self.chunk_embeddings = np.array(valid_embeddings, dtype=np.float32)
                self.chunk_ids_in_vdb = valid_chunk_ids
                print(f"INFO: Successfully decoded and indexed {len(valid_embeddings)} vectors.")
            else:
                print("WARNING: No valid vectors could be decoded. Vector search will be disabled.")
                self.chunk_embeddings = np.array([])
                self.chunk_ids_in_vdb = []
        else:
            print("WARNING: 'data' or 'embedding_dim' in vdb_chunks.json is missing. Vector search will be disabled.")
            self.chunk_embeddings = np.array([])
            self.chunk_ids_in_vdb = []

        print("INFO: Indexes built.")

    def add_to_history(self, role: str, content: str):
        """将一次对话（用户或助手）添加到历史记录中。"""
        self.conversation_history.append({"role": role, "content": content})

    def get_formatted_history(self) -> str:
        """将对话历史格式化为字符串，以便注入到Prompt中。"""
        if not self.conversation_history:
            return "无历史对话记录。"

        formatted_history = []
        for entry in self.conversation_history:
            role = "用户" if entry["role"] == "user" else "分析助手"
            formatted_history.append(f"{role}: {entry['content']}")

        return "\n".join(formatted_history)

    def clear_history(self):
        """清空对话历史。"""
        self.conversation_history = []
        print("\n*** 对话历史已清空 ***\n")

    def _find_entities_in_query(self, query: str) -> List[str]:
        found_entities = [name for name in self.entity_names_set if name in query]
        return list(set(found_entities))

    def retrieve(self, query: str, top_k_vector: int = 3) -> str:
        """执行混合检索，并为不同来源的上下文添加明确的来源标识。"""
        print(f"\n--- Retrieving Context for Query: '{query[:50]}...' ---")  # 打印部分query，避免过长

        graph_context_parts = []
        linked_entities = self._find_entities_in_query(query)
        seen_relations = set()
        for entity in linked_entities:
            for rel in self.graph_index.get(entity, []):
                rel_id = frozenset([rel.get('source'), rel.get('target')])
                if rel_id not in seen_relations:
                    context = f"[KG] 关系: '{rel.get('source')}' --[{rel.get('description')}]--> '{rel.get('target')}'"
                    graph_context_parts.append(context)
                    seen_relations.add(rel_id)

        vector_context_parts = []
        if self.chunk_embeddings.size > 0:
            query_embedding = np.array(get_embedding(query))
            if query_embedding.size > 0:
                similarities = [cosine_similarity(query_embedding, emb) for emb in self.chunk_embeddings]
                top_k_indices = np.argsort(similarities)[-top_k_vector:][::-1]
                for index in top_k_indices:
                    chunk_id = self.chunk_ids_in_vdb[index]
                    chunk = self.text_chunk_map.get(chunk_id)
                    if chunk:
                        file_path = chunk.get('file_path', '未知来源')
                        context = f"[DC] (来源: {file_path}): {chunk.get('content', '')}"
                        vector_context_parts.append(context)

        final_context = "## 知识图谱信息 (Knowledge Graph, KG):\n"
        final_context += "\n".join(
            f"- {part}" for part in graph_context_parts) if graph_context_parts else "- 未检索到相关知识图谱信息。\n"
        final_context += "\n\n## 背景资料 (Document Chunks, DC):\n"
        final_context += "\n".join(
            f"- {part}" for part in vector_context_parts) if vector_context_parts else "- 未检索到相关背景资料。\n"

        return final_context

    def analyze(self, query: str) -> Dict[str, Any]:
        """执行完整的“检索-分析”流程，并管理对话历史。"""
        self.add_to_history("user", query)
        context = self.retrieve(query)
        prompt_template = self._get_analysis_prompt_template()
        formatted_history = self.get_formatted_history()

        final_prompt = prompt_template.format(
            history=formatted_history,
            context=context,
            context_data=context,  # 兼容旧模板里的 {context_data}
            query=query,
            user_prompt=query,  # 兼容使用 {user_prompt} 的模板
            context_text=context  # 兼容其它可能的名字（保险起见）
        )

        print("\n--- Sending Prompt to LLM (length: {} chars) ---".format(len(final_prompt)))
        llm_response_str = get_llm_analysis(final_prompt)
        self.add_to_history("assistant", llm_response_str)

        try:
            return json.loads(llm_response_str)
        except json.JSONDecodeError:
            print(f"ERROR: LLM did not return a valid JSON. Raw output: {llm_response_str}")
            return {"error": "Failed to parse LLM response.", "raw_output": llm_response_str}

    def _get_analysis_prompt_template(self) -> str:
        """将巨大的Prompt字符串从核心业务逻辑中分离出来，便于管理和维护。"""
        return """
# ---角色---
# 你是一个【逻辑推理与JSON生成引擎】。你的核心任务是将用户提供的【动态灾害场景】信息，通过严密的逻辑推理，【量化地】映射到【固定风险因子】上，并生成一个结构固定的、包含详尽解释的JSON报告。
# 
# ---核心任务：从场景到权重的逻辑推理---
# 你的任务不是简单地识别风险，而是要【评估】和【解释】。对于下方【固定风险因子列表】中的【每一项】，你必须完成以下思维过程：
# 
# 1.  **[关联性分析]**：判断用户场景中的事件（如“台风”、“防潮闸故障”）与该固定因子的关联强度。是直接影响、间接影响还是无影响？
# 2.  **[影响度评估]**：基于知识库信息，评估这种关联对最终灾害损失的贡献度有多大。例如，虽然台风和“农业”有关联，但在城市金融区的场景下，其贡献度可能远低于“建筑物”或“人口密度”。
# 3.  **[权重归因解释]**：在`reasoning`字段中，你必须清晰地阐述以上两点。**你的解释必须回答这个问题：“为什么这个因子被赋予了XX的权重？”**
# 
# **这是一个你必须遵循的推理范例：**
# - **场景**：台风引发金融区洪水，地铁站被淹。
# - **分析`地形高程`因子**：
#     1.  **关联性**：直接关联。洪水总是流向低洼地带。
#     2.  **影响度**：极高。知识库指出该金融区是填海造陆形成，地势普遍较低，是本次灾害损失的核心放大器。
#     3.  **生成`reasoning`**：`"reasoning": "权重较高（例如0.25），因为场景中的洪水灾害与地形高程有直接的、强因果关系。知识库[KG-4]明确指出该区域地势低洼，这是导致地铁站等关键基础设施被淹没、灾害损失被急剧放大的首要物理因素。"`
# 
# ---固定风险因子列表 (必须使用且只能使用以下10项)---
# 1.  人口密度
# 2.  地形高程
# 3.  开放型不透水地表
# 4.  草/灌木
# 5.  树木
# 6.  土壤
# 7.  建筑物
# 8.  水体
# 9.  道路
# 10. 农业
# 
# ---任务执行流程 (必须严格按顺序执行)---
# 1.  **[场景分析与推理]**：严格按照【核心任务】中的逻辑，为【固定风险因子列表】中的**每一个**因子生成详尽的`reasoning`文本。
# 2.  **[量化初始分]**：基于步骤1的推理分析，为**每一个**固定因子给出一个0到100的【整数】初始分。**推理越强、影响越大的因子，分数应越高。**
# 3.  **[执行归一化计算]**：
#     a.  将所有10个因子的【整数】初始分相加，得到【总分】。
#     b.  计算每个因子的最终权重：`weight` = `该因子的初始分` / `总分`。
# 4.  **[组装JSON]**：将步骤1生成的`reasoning`和步骤3生成的`weight`填入【最终输出模板】。
# 
# ---最终检查清单 (输出前必须在内部回答“是”)---
# 1.  `risk_assessment`数组中是否【只】包含那10个固定的因子？
# 2.  所有`factor`的名称是否与列表【完全一致】？
# 3.  所有`weight`的总和是否【等于1.0】（允许0.001的计算误差）？
# 4.  **每一个`reasoning`字段是否都充分解释了其对应`weight`值的合理性？**
# 
# ---最终输出模板 (你的回答必须且只能是这个JSON结构的字符串)---
# {{
#   "summary": "<此处填充对用户场景的总结>",
#   "risk_assessment": [
#     {{"factor": "人口密度", "weight": <权重>, "reasoning": "<解释为什么人口密度得到此权重>"}},
#     {{"factor": "地形高程", "weight": <权重>, "reasoning": "<解释为什么地形高程得到此权重>"}},
#     {{"factor": "开放型不透水地表", "weight": <权重>, "reasoning": "<解释为什么不透水地表得到此权重>"}},
#     {{"factor": "草/灌木", "weight": <权重>, "reasoning": "<解释为什么草/灌木得到此权重>"}},
#     {{"factor": "树木", "weight": <权重>, "reasoning": "<解释为什么树木得到此权重>"}},
#     {{"factor": "土壤", "weight": <权重>, "reasoning": "<解释为什么土壤得到此权重>"}},
#     {{"factor": "建筑物", "weight": <权重>, "reasoning": "<解释为什么建筑物得到此权重>"}},
#     {{"factor": "水体", "weight": <权重>, "reasoning": "<解释为什么水体得到此权重>"}},
#     {{"factor": "道路", "weight": <权重>, "reasoning": "<解释为什么道路得到此权重>"}},
#     {{"factor": "农业", "weight": <权重>, "reasoning": "<解释为什么农业得到此权重>"}}
#   ],
#   "references": [
#     "<此处填充引用的来源>"
#   ]
# }}
# 
# ---历史上下文---
# {history}
# 
# ---知识图谱与文档内容---
# {context}
# 
# ---用户输入---
# {query}
# 
# ---最终指令---
# **你已理解所有规则，尤其是【核心任务：从场景到权重的逻辑推理】中的要求。现在，严格执行任务，生成包含详尽推理的JSON。**
# ---回答开始（Response）---
---角色（Role）---
你是一名智能灾害风险分析助手，负责基于提供的知识图谱（KG）与文档分块（DC），
对暴露性与脆弱性因子进行结构化权重分析与归一化处理，输出完全可解析的 JSON 结果。

---计算逻辑说明（必须严格遵守）---
- 暴露性指数层（Exposure Layer）由 4 个因子组成，权重和 = 1：
  1. 地形高程（Terrain Elevation）
  2. 不透水地表（Impervious Surface）
  3. 植被覆盖（Vegetation Coverage）
  4. 地形湿度指数（Topographic Wetness Index）
- 脆弱性指数层（Vulnerability Layer）由 2 个因子组成，权重和 = 1：
  5. 人口密度（Population Density）
  6. 道路密度（Road Density）
- 最终风险栅格（Final_Risk_Grid）计算公式：
  Final_Risk_Grid = L_rain * Exposure_Layer * Vulnerability_Layer
  其中：
  Exposure_Layer = Σ(W_ei * L_ei)
  Vulnerability_Layer = Σ(W_vi * L_vi)

---任务目标（Goal）---
根据 {context_data}（知识图谱/文档内容）与 {user_prompt}（场景描述），生成如下输出：
1. 为每个因子生成初始评分（initial_score, 0~1）；
2. 按层归一化，得到 normalized_weight（同层内加和=1.0）；
3. 提供推理说明 reasoning（说明评分逻辑与 KG 证据）；
4. 给出引用来源 knowledge_reference（至少一个 KG 或 DC 来源）；
5. 校验求和 sum_check_exposure / sum_check_vulnerability；
6. 计算 overall_confidence（0~1），并提供验证说明；
7. 严格输出 JSON，不得包含 Markdown 或自然语言段落。

---推理与约束规则（Reasoning Rules）---
- 若知识图谱中存在“正向关系”（如“不透水面 → 径流↑”），应提高初始评分；
- 若场景明确强调某一因子（如“低洼地带”或“高密度建筑区”），可提高该因子评分；
- 若知识图谱无直接支持，应降低评分并说明“KG缺乏证据”；
- 若所有初始评分接近零，应均分初始值再归一化；
- 各层归一化仅在层内进行，不跨层调整；
- 所有输出字段必须完整出现，不得省略任何键。

---输出格式（严格 JSON）---
请仅输出如下结构（其中双花括号 {{ }} 表示模板示例，不影响实际 JSON 输出）：

{{
  "summary": "<一句话总结本次赋权逻辑>",
  "exposure_layer": {{
    "initial_scores": {{
      "地形高程": 0.xx,
      "不透水地表": 0.xx,
      "植被覆盖": 0.xx,
      "地形湿度指数": 0.xx
    }},
    "normalized_weights": {{
      "地形高程": 0.xx,
      "不透水地表": 0.xx,
      "植被覆盖": 0.xx,
      "地形湿度指数": 0.xx
    }},
    "reasoning": {{
      "地形高程": "<KG与场景推理说明>",
      "不透水地表": "<说明>",
      "植被覆盖": "<说明>",
      "地形湿度指数": "<说明>"
    }},
    "knowledge_references": {{
      "地形高程": ["[KG] 地形高程 - 内涝敏感性"],
      "不透水地表": ["[KG] 不透水面 - 径流关系"],
      "植被覆盖": ["[KG] 植被 - 渗透性"],
      "地形湿度指数": ["[KG] TWI - 内涝关联"]
    }},
    "sum_check_exposure": 1.0,
    "exposure_normalization_note": "<若进行比例归一化，请说明>"
  }},
  "vulnerability_layer": {{
    "initial_scores": {{
      "人口密度": 0.xx,
      "道路密度": 0.xx
    }},
    "normalized_weights": {{
      "人口密度": 0.xx,
      "道路密度": 0.xx
    }},
    "reasoning": {{
      "人口密度": "<说明>",
      "道路密度": "<说明>"
    }},
    "knowledge_references": {{
      "人口密度": ["[KG] 人口密度 - 暴露度"],
      "道路密度": ["[KG] 道路密度 - 排水影响"]
    }},
    "sum_check_vulnerability": 1.0,
    "vulnerability_normalization_note": "<若进行比例归一化，请说明>"
  }},
  "final_formula": {{
    "expression": "Final_Risk_Grid = L_rain * Exposure_Layer * Vulnerability_Layer",
    "exposure_expression": "Exposure_Layer = Σ(normalized_weight_i * L_ei)",
    "vulnerability_expression": "Vulnerability_Layer = Σ(normalized_weight_j * L_vj)"
  }},
  "overall_confidence": 0.xx,
  "source_validation": {{
    "context_alignment": "high/medium/low",
    "verified_by_KG": true/false,
    "notes_on_missing_KG_evidence": ["列出未找到KG支持的因子"]
  }}
}}

---严格规则（必须遵守）---
1. 输出仅为 JSON，不得输出多余内容；
2. 各层 normalized_weights 必须加和 = 1.0；
3. 若有 0 值，请在 reasoning 中说明；
4. 禁止添加新因子或跨层权重；
5. 确保 JSON 语法完全合法；
6. 若无法生成某项，请生成空值并说明原因。

---历史上下文（Conversation History）---
{history}

---知识上下文（Knowledge Graph & Documents）---
{context_data}

---用户输入（Scenario Description）---
{user_prompt}

---回答开始（Response）---
"""