# main.py

import os
import asyncio
import json
from dotenv import load_dotenv
from neo4j import GraphDatabase, exceptions

# --- 1. 配置与导入 ---
from prompt_config import PROMPTS
from lightrag.llm.openai import gpt_4o_mini_complete

load_dotenv()


# --- 2. 数据接口层 ---
class Neo4jKnowledgeRetriever:
    """封装与 Neo4j 的所有交互。"""

    def __init__(self, uri, user, password):
        self._driver = None
        try:
            self._driver = GraphDatabase.driver(uri, auth=(user, password))
            self._driver.verify_connectivity()
            print("INFO: Successfully connected to Neo4j database.")
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Neo4j: {e}")

    def close(self):
        if self._driver:
            self._driver.close()
            print("INFO: Neo4j connection closed.")

    def fetch_knowledge(self, factors: list[str], features: list[str] = None) -> str:
        """根据地理因子和可选的灾情特征，检索知识。"""
        if not self._driver:
            return "Knowledge Graph is not available."

        knowledge_statements = []
        with self._driver.session() as session:
            # 2a. 检索与灾情特征相关的上下文知识 (可选)
            if features:
                # 此查询需要您根据图谱模型设计，目的是找到与特征相关的知识
                feature_query = """
                UNWIND $features AS feature
                MATCH (n) WHERE n.name CONTAINS feature
                MATCH (n)-[r]-(c)
                RETURN n.name AS Source, type(r) AS Relation, c.name AS Target LIMIT 1
                """
                result = session.run(feature_query, features=features)
                for record in result:
                    knowledge_statements.append(
                        f"- Scenario Context: '{record['Source']}' is related to '{record['Target']}' via '{record['Relation']}'.")

            # 2b. 检索每个因子的基础原理知识
            factor_query = """
            MATCH (f:Factor {name: $factor_name})-[r]->(c)
            RETURN f.name AS factor, type(r) AS relation, c.name AS concept LIMIT 2
            """
            for factor in factors:
                result = session.run(factor_query, factor_name=factor)
                for record in result:
                    knowledge_statements.append(
                        f"- Factor Principle: '{record['factor']}' has a '{record['relation']}' relationship with '{record['concept']}'.")

        return "\n".join(knowledge_statements) if knowledge_statements else "No relevant knowledge found."


# --- 3. 应用控制层 ---
class UrbanFloodAnalyzer:
    """编排整个分析流程的核心控制器。"""

    def __init__(self, retriever: Neo4jKnowledgeRetriever):
        self.retriever = retriever
        self.llm_component = gpt_4o_mini_complete

    async def _extract_features(self, disaster_description: str) -> list[str]:
        """步骤 A: 从灾情描述中提取关键特征。"""
        print("Step 1: Extracting features from description...")
        prompt = PROMPTS["extract_disaster_features"].format(disaster_description=disaster_description)
        try:
            response_text = await self.llm_component(prompt=prompt)
            features_data = json.loads(response_text)
            features = features_data.get("features", [])
            print(f"Step 1: Done. Extracted Features: {features}")
            return features
        except Exception as e:
            print(f"ERROR in Step 1 (Feature Extraction): {e}")
            return []

    async def generate_dynamic_weights(self, disaster_description: str, factors: list[str]) -> dict | None:
        """执行完整的动态权重生成工作流。"""
        print("\n--- [START] Dynamic Weight Generation Workflow ---")

        # 步骤 A: 提取灾情特征
        scenario_features = await self._extract_features(disaster_description)

        # 步骤 B: 检索相关知识
        print("\nStep 2: Retrieving knowledge relevant to the scenario...")
        knowledge_context = self.retriever.fetch_knowledge(factors, scenario_features)
        print("Step 2: Done.")

        # 步骤 C: 生成动态权重
        print("\nStep 3: Generating dynamic weights based on scenario...")
        prompt = PROMPTS["generate_dynamic_weights"].format(
            scenario_features=", ".join(scenario_features),
            knowledge=knowledge_context,
            factors_list=", ".join(factors)
        )
        try:
            response_text = await self.llm_component(prompt=prompt)
            weights = json.loads(response_text)

            # 步骤 D: 验证结果
            if not isinstance(weights, dict):
                raise ValueError("LLM did not return a valid JSON object.")
            total_weight = sum(weights.values())
            if not (0.99 < total_weight < 1.01):
                print(f"WARN: Weights sum to {total_weight}. Normalizing...")
                weights = {k: v / total_weight for k, v in weights.items()}

            print("Step 3: Done.")
            print("--- [SUCCESS] Dynamic Weight Generation Workflow ---")
            return weights
        except Exception as e:
            print(f"ERROR in Step 3 (Weight Generation): {e}")
            return None


# --- 4. 应用程序入口 ---
async def main():
    """主函数，负责配置和启动应用。"""
    try:
        # 4a. 初始化组件
        retriever = Neo4jKnowledgeRetriever(
            uri=os.getenv("NEO4J_URI"),
            user=os.getenv("NEO4J_USER"),
            password=os.getenv("NEO4J_PASSWORD")
        )
        analyzer = UrbanFloodAnalyzer(retriever)

        # 4b. 接收用户输入
        user_disaster_description = input("请输入当前的灾情描述: ")
        if not user_disaster_description:
            print("输入为空，程序退出。")
            return

        # 4c. 定义需要分析的风险因子
        gis_factors = ["DEM", "坡度", "道路路网密度", "人口密度", "不透水地表比例", "排水管网密度"]

        # 4d. 执行主工作流
        dynamic_weights = await analyzer.generate_dynamic_weights(
            disaster_description=user_disaster_description,
            factors=gis_factors
        )

        # 4e. 展示并说明下一步
        if dynamic_weights:
            print("\n================== DYNAMIC WEIGHTS FOR THIS SCENARIO ==================")
            print(json.dumps(dynamic_weights, indent=2, ensure_ascii=False))
            print("=======================================================================")
            print("\n下一步：请将此权重字典应用于您的GIS加权叠加分析。")

    except (ConnectionError, ValueError) as e:
        print(f"FATAL: Application failed to start or run. Error: {e}")
    finally:
        if 'retriever' in locals() and retriever:
            retriever.close()


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("FATAL: OPENAI_API_KEY environment variable is not set. Please create a .env file.")
    else:
        asyncio.run(main())