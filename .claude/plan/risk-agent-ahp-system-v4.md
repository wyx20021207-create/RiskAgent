# 实施计划：Risk Agent AHP 风险评估系统 (LangChain + LangGraph) v4

## 确认事项

1. **AHP打分**：调用模型对确定因子进行打分，输出两个权重矩阵（孕灾环境+脆弱性）
2. **一致性检验**：封装成工具，在节点中调用工具获取检验结果
3. **判断逻辑**：按计划检查样本根≥20
4. **取平均**：封装成工具，对20次权重取平均
5. **风险图生成**：采用 `风险图生成-调整2.py` 的逻辑
6. **模型**：硅基流动平台 deepseek-v3，key 在环境变量中

---

## LangGraph 工作流

```mermaid
flowchart TD
    Start([开始]) --> Input[process_input]
    Input --> AHP[llm_ahp_scoring]
    AHP --> Parse[parse_json]
    Parse --> Check{consistency_check<br/>调用工具}
    Check -->|CR<0.1| Decision{√样本数≥20?}
    Check -->|CR≥0.1| AHP
    Decision -->|是| Average[average_weights<br/>调用工具]
    Decision -->|否| AHP
    Average --> RiskMap[generate_risk_map]
    RiskMap --> End([结束])

    style Start fill:#f3e5f5,stroke:#9C27B0
    style End fill:#f3e5f5,stroke:#9C27B0
    style Input fill:#e8f4fc,stroke:#2196F3
    style AHP fill:#fff9c4,stroke:#F57C00
    style Parse fill:#e8f4fc,stroke:#2196F3
    style Check fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style Decision fill:#fff8e1,stroke:#FFA000
    style Average fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style RiskMap fill:#e8f4fc,stroke:#2196F3
```

---

## 架构概览

```
risk-agent/
├── src/
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py              # LangGraph 状态定义
│   │   ├── nodes.py              # 节点函数
│   │   ├── edges.py              # 条件边函数
│   │   ├── graph.py              # LangGraph 构建
│   │   └── tools/
│   │       ├── __init__.py
│   │       ├── consistency_tool.py    # 一致性检验工具 ⭐
│   │       ├── weight_tool.py         # 权重平均工具 ⭐
│   │       └── risk_map_tool.py       # 风险图生成工具 ⭐
│   ├── models/
│   │   ├── __init__.py
│   │   └── ahp_output.py         # AHP 输出模型
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── ahp_prompt.py         # AHP 打分提示词
│   ├── chains/
│   │   ├── __init__.py
│   │   └── ahp_chain.py          # LLM 调用链 (deepseek-v3)
│   └── main.py                   # CLI 入口
├── config/
│   └── model_config.py           # 模型配置 (硅基流动)
├── tests/
├── data/
└── requirements.txt
```

---

## 1. 模型配置 (硅基流动 deepseek-v3)

**文件**: `config/model_config.py`

```python
"""
模型配置 - 硅基流动平台 deepseek-v3
"""
import os
from langchain_openai import ChatOpenAI

# 硅基流动 API 配置
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
SILICONFLOW_MODEL = "deepseek-ai/DeepSeek-V3"


def get_llm(temperature: float = 0):
    """
    获取硅基流动 deepseek-v3 模型

    环境变量: SILICONFLOW_API_KEY
    """
    api_key = os.getenv("SILICONFLOW_API_KEY")
    if not api_key:
        raise ValueError("请设置环境变量 SILICONFLOW_API_KEY")

    return ChatOpenAI(
        base_url=SILICONFLOW_BASE_URL,
        model=SILICONFLOW_MODEL,
        api_key=api_key,
        temperature=temperature
    )
```

---

## 2. 一致性检验工具 ⭐

**文件**: `src/graph/tools/consistency_tool.py`

```python
"""
一致性检验工具 - 检查 AHP 矩阵的一致性比率 (CR)
"""
from langchain_core.tools import tool
import numpy as np
from typing import Tuple, Dict


# 随机指数 (RI) - Saaty 1980
RANDOM_INDEX = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49
}


def _calculate_weights(matrix: np.ndarray) -> np.ndarray:
    """使用特征值法计算权重"""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues)
    principal_eigenvector = eigenvectors[:, max_idx].real
    return principal_eigenvector / principal_eigenvector.sum()


def _calculate_max_eigenvalue(matrix: np.ndarray, weights: np.ndarray) -> float:
    """计算最大特征值 λ_max"""
    n = len(matrix)
    weighted_sum = (matrix @ weights) / weights
    return weighted_sum.sum() / n


def _calculate_consistency_ratio(matrix: np.ndarray, lambda_max: float) -> float:
    """计算一致性比率 CR"""
    n = len(matrix)
    ci = (lambda_max - n) / (n - 1)  # 一致性指标
    ri = RANDOM_INDEX.get(n, 1.49)     # 随机指数
    return ci / ri                      # 一致性比率


@tool
def check_consistency(
    exposure_matrix: list[list[float]],
    vulnerability_matrix: list[list[float]]
) -> dict:
    """
    检查 AHP 矩阵的一致性比率 (CR)

    Args:
        exposure_matrix: 孕灾环境打分矩阵 (4x4)
        vulnerability_matrix: 脆弱性打分矩阵 (2x2)

    Returns:
        {
            "passed": bool,           # 是否通过检验 (CR < 0.1)
            "exposure_cr": float,     # 孕灾环境 CR
            "vulnerability_cr": float, # 脆弱性 CR
            "combined_cr": float,     # 综合一致性比率
            "exposure_weights": list, # 孕灾环境权重
            "vulnerability_weights": list # 脆弱性权重
        }
    """
    # 转换为 numpy 数组
    exp_mat = np.array(exposure_matrix)
    vul_mat = np.array(vulnerability_matrix)

    # 计算孕灾环境的一致性
    exp_weights = _calculate_weights(exp_mat)
    exp_lambda_max = _calculate_max_eigenvalue(exp_mat, exp_weights)
    exp_cr = _calculate_consistency_ratio(exp_mat, exp_lambda_max)

    # 计算脆弱性的一致性
    vul_weights = _calculate_weights(vul_mat)
    vul_lambda_max = _calculate_max_eigenvalue(vul_mat, vul_weights)
    vul_cr = _calculate_consistency_ratio(vul_mat, vul_lambda_max)

    # 综合一致性比率 (按矩阵大小加权)
    n_exp, n_vul = len(exp_mat), len(vul_mat)
    combined_cr = (exp_cr * n_exp + vul_cr * n_vul) / (n_exp + n_vul)

    passed = combined_cr < 0.1

    return {
        "passed": passed,
        "exposure_cr": float(exp_cr),
        "vulnerability_cr": float(vul_cr),
        "combined_cr": float(combined_cr),
        "exposure_weights": exp_weights.tolist(),
        "vulnerability_weights": vul_weights.tolist()
    }
```

---

## 3. 权重平均工具 ⭐

**文件**: `src/graph/tools/weight_tool.py`

```python
"""
权重平均工具 - 对多次 AHP 打分的权重取平均
"""
from langchain_core.tools import tool
import numpy as np
from typing import List, Dict


@tool
def average_weights(
    all_samples: list[dict]
) -> dict:
    """
    对 20 次 AHP 打分的权重取平均

    Args:
        all_samples: 样本列表，每个样本包含:
            {
                "exposure_weights": list,    # 孕灾环境权重 [4]
                "vulnerability_weights": list # 脆弱性权重 [2]
            }

    Returns:
        {
            "exposure_weights": list,    # 平均孕灾环境权重
            "vulnerability_weights": list, # 平均脆弱性权重
            "combined_weights": list,    # 组合权重 [6]
            "sample_count": int          # 实际使用的样本数
        }
    """
    if len(all_samples) < 20:
        raise ValueError(f"样本数量不足: {len(all_samples)}, 需要 20 个")

    # 取前 20 个样本
    samples = all_samples[:20]

    # 提取权重
    exp_weights_list = [np.array(s["exposure_weights"]) for s in samples]
    vul_weights_list = [np.array(s["vulnerability_weights"]) for s in samples]

    # 计算平均权重
    avg_exp_weights = np.array(exp_weights_list).mean(axis=0)
    avg_vul_weights = np.array(vul_weights_list).mean(axis=0)

    # 组合权重
    combined_weights = np.concatenate([avg_exp_weights, avg_vul_weights])

    return {
        "exposure_weights": avg_exp_weights.tolist(),
        "vulnerability_weights": avg_vul_weights.tolist(),
        "combined_weights": combined_weights.tolist(),
        "sample_count": len(samples)
    }


@tool
def normalize_weights(weights: list[float]) -> list[float]:
    """
    归一化权重 (确保和为 1)

    Args:
        weights: 原始权重列表

    Returns:
        归一化后的权重列表
    """
    w = np.array(weights)
    return (w / w.sum()).tolist()
```

---

## 4. 风险图生成工具 ⭐

**文件**: `src/graph/tools/risk_map_tool.py`

```python
"""
风险图生成工具 - 参考 风险图生成-调整2.py 的逻辑
"""
from langchain_core.tools import tool
import geopandas as gpd
import pandas as pd
import numpy as np
import folium
import mapclassify as mc
from typing import Dict, Optional
from pathlib import Path


# 因子映射配置
FACTOR_MAPPING = {
    '雨量': '雨量',
    '地形高程': '地形',
    '不透水地表': '不透水',
    '植被覆盖': '植被',
    '地形湿度指数': '湿度',
    '人口密度': '人口',
    '道路密度': '道路'
}

# 负向因子 (值越大风险越低)
NEGATIVE_FACTORS = ['地形高程', '植被覆盖']

# 需要对数变换的因子
LOG_TRANSFORM_FIELDS = ['人口密度', '雨量', '道路密度']


def _normalize_series(series, is_negative=False, use_log=False):
    """归一化序列"""
    s = pd.to_numeric(series, errors='coerce').fillna(0)
    if use_log:
        s = np.log1p(s.clip(lower=0))
    min_v, max_v = s.min(), s.max()
    if max_v == min_v:
        return pd.Series(0, index=s.index)
    return (max_v - s) / (max_v - min_v) if is_negative else (s - min_v) / (max_v - min_v)


@tool
def generate_risk_map(
    fishnet_path: str,
    district_boundary_path: str,
    output_html_path: str,
    combined_weights: dict,  # {"地形高程": 0.3, "不透水地表": 0.2, ...}
    layer_weights: dict = None  # {"Hazard": 0.3333, "Exposure": 0.3333, "Vulnerability": 0.3333}
) -> str:
    """
    生成风险评估地图 (参考 风险图生成-调整2.py)

    Args:
        fishnet_path: 渔网 shapefile 路径
        district_boundary_path: 行政区划边界 shapefile 路径
        output_html_path: 输出 HTML 文件路径
        combined_weights: 各因子的最终权重
        layer_weights: 层级权重 (可选)

    Returns:
        生成的 HTML 文件路径
    """
    # 默认层级权重
    if layer_weights is None:
        layer_weights = {"Hazard": 0.3333, "Exposure": 0.3333, "Vulnerability": 0.3333}

    print("🚀 正在加载并处理数据...")

    # 1. 加载行政区划边界
    districts = gpd.read_file(district_boundary_path)

    # 自动识别区名列名
    name_col = None
    for col in ['NAME', 'name', 'Name', '地区', 'QU_NAME', 'NAME_3']:
        if col in districts.columns:
            name_col = col
            break
    if not name_col:
        name_col = districts.columns[0]

    # 2. 加载渔网数据
    gdf_raw = gpd.read_file(fishnet_path)

    # 3. 空间裁剪 - 仅保留与郑州行政区相交的格网
    gdf_raw = gdf_raw.to_crs(districts.crs)
    gdf = gpd.overlay(gdf_raw, districts[[name_col, 'geometry']], how='intersection')

    # 4. 归一化各因子
    norm_df = pd.DataFrame(index=gdf.index)
    for logic_name, col_name in FACTOR_MAPPING.items():
        if col_name in gdf.columns:
            norm_df[logic_name] = _normalize_series(
                gdf[col_name],
                logic_name in NEGATIVE_FACTORS,
                logic_name in LOG_TRANSFORM_FIELDS
            )

    # 5. 计算风险得分
    # 孕灾环境因子
    exposure_factors = ['地形高程', '不透水地表', '植被覆盖', '地形湿度指数']
    exposure_score = sum(norm_df[f] * combined_weights.get(f, 0) for f in exposure_factors)

    # 脆弱性因子
    vulnerability_factors = ['人口密度', '道路密度']
    vulnerability_score = sum(norm_df[f] * combined_weights.get(f, 0) for f in vulnerability_factors)

    # 综合风险得分
    gdf['RiskScore'] = (
        layer_weights['Hazard'] * norm_df['雨量'] +
        layer_weights['Exposure'] * exposure_score +
        layer_weights['Vulnerability'] * vulnerability_score
    )

    # 归一化到 [0, 1]
    gdf['RiskScore'] = (gdf['RiskScore'] - gdf['RiskScore'].min()) / (gdf['RiskScore'].max() - gdf['RiskScore'].min())

    # 6. 准备可视化
    gdf_web = gdf.to_crs(epsg=4326)
    districts_web = districts.to_crs(epsg=4326)

    # Natural Breaks 分类
    classifier = mc.NaturalBreaks(gdf_web['RiskScore'], k=5)
    bins = [0] + classifier.bins.tolist()
    colors = ['#0000FF', '#40BFFF', '#BFFF7F', '#FFBF00', '#FF0000']
    labels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']

    # 7. 创建 Folium 地图
    m = folium.Map(
        location=[gdf_web.unary_union.centroid.y, gdf_web.unary_union.centroid.x],
        zoom_start=11,
        tiles='CartoDB Positron',
        control_scale=True
    )

    # 绘制渔网格网
    def get_color(score):
        for i in range(len(bins) - 1):
            if bins[i] <= score <= bins[i + 1]:
                return colors[i]
        return colors[-1]

    folium.GeoJson(
        gdf_web,
        style_function=lambda x: {
            'fillColor': get_color(x['properties']['RiskScore']),
            'color': 'none',
            'fillOpacity': 0.75
        }
    ).add_to(m)

    # 绘制行政区划边界 (黑色)
    folium.GeoJson(
        districts_web,
        style_function=lambda x: {'fillColor': 'none', 'color': 'black', 'weight': 2}
    ).add_to(m)

    # 标注行政区名称
    for _, row in districts_web.iterrows():
        folium.map.Marker(
            [row.geometry.centroid.y, row.geometry.centroid.x],
            icon=folium.DivIcon(
                html=f'<div style="font-size:8pt; font-weight:bold; color:black; '
                     f'text-shadow:1px 1px white;">{row[name_col]}</div>'
            )
        ).add_to(m)

    # 添加图例和指南针
    legend_html = f'''
    <div style="position: fixed; bottom: 50px; right: 50px; width: 120px; z-index:9999;
                background: white; padding: 10px; border: 2px solid grey; font-family: serif;">
        <b>Risk Level</b><br>
        {"".join([f'<i style="background:{colors[i]};width:18px;height:14px;float:left;
                     margin-right:8px;margin-top:3px;"></i>{labels[i]}<br>'
                  for i in range(4, -1, -1)])}
    </div>
    <div style="position: fixed; top: 30px; right: 30px; z-index:9999; text-align:center;">
        <b style="font-size: 20px;">N</b><br>
        <div style="width: 0; height: 0; border-left: 10px solid transparent;
                  border-right: 10px solid transparent; border-bottom: 30px solid black;"></div>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))

    # 8. 保存
    Path(output_html_path).parent.mkdir(parents=True, exist_ok=True)
    m.save(output_html_path)

    print(f"✅ 完成！结果已保存至: {output_html_path}")
    return output_html_path
```

---

## 5. AHP 打分提示词 (简化)

**文件**: `src/prompts/ahp_prompt.py`

```python
"""
AHP 打分提示词模板
"""
from langchain_core.prompts import ChatPromptTemplate

AHP_SYSTEM_PROMPT = """你是一个专业的风险评估专家，精通层次分析法 (AHP)。

你的任务是根据用户提供的暴雨场景描述，对城市内涝风险评估的各个因子进行成对比较打分。

## 评估因子

### 孕灾环境因子 (4个)
1. **Elevation (地形高程)**: 地势高低对水流方向和积水形成的影响
2. **Impervious_Surface (不透水地表)**: 城市化程度对径流和排水系统的影响
3. **Vegetation (植被覆盖)**: 植被对雨水的吸收和缓冲作用
4. **TWI (地形湿度指数)**: 地形与水分关系对内涝风险的控制作用

### 脆弱性因子 (2个)
1. **Population_Density (人口密度)**: 灾害暴露人口数量和潜在损失
2. **Road_Density (道路密度)**: 基础设施脆弱程度和交通瘫痪风险

## Saaty 1-9 标度法

| 标度 | 含义 |
|------|------|
| 1 | 两个因素同等重要 |
| 3 | 前者比后者稍微重要 |
| 5 | 前者比后者明显重要 |
| 7 | 前者比后者强烈重要 |
| 9 | 前者比后者极端重要 |
| 2,4,6,8 | 上述相邻判断的中间值 |
| 倒数 | 后者比前者的重要程度 |

## 输出格式

请严格按照以下 JSON 格式输出：

```json
{
    "analysis_summary": "基于场景描述的分析摘要...",
    "exposure_ahp": {
        "factors": ["Elevation", "Impervious_Surface", "Vegetation", "TWI"],
        "matrix": [
            [1, 7, 3, 5],
            [0.14, 1, 0.33, 0.5],
            [0.33, 3, 1, 2],
            [0.2, 2, 0.5, 1]
        ]
    },
    "vulnerability_ahp": {
        "factors": ["Population_Density", "Road_Density"],
        "matrix": [
            [1, 5],
            [0.2, 1]
        ]
    }
}
```

## 注意事项

1. 矩阵对角线必须为 1
2. 矩阵必须满足互反性质: a[i][j] = 1 / a[j][i]
3. 所有值必须为正数
4. 打分应基于用户提供的具体场景描述
"""


AHP_HUMAN_TEMPLATE = """请根据以下暴雨场景描述，进行 AHP 成对比较打分：

## 场景描述
{user_description}

请输出完整的 JSON 格式打分结果。
"""


def create_ahp_prompt() -> ChatPromptTemplate:
    """创建 AHP 打分提示词模板"""
    return ChatPromptTemplate.from_messages([
        ("system", AHP_SYSTEM_PROMPT),
        ("human", AHP_HUMAN_TEMPLATE),
    ])
```

---

## 6. LLM 调用链 (硅基流动 deepseek-v3)

**文件**: `src/chains/ahp_chain.py`

```python
"""
LLM AHP 打分链 - 使用硅基流动 deepseek-v3
"""
from config.model_config import get_llm
from src.prompts.ahp_prompt import create_ahp_prompt


def create_ahp_chain():
    """
    创建 AHP 打分链 (使用硅基流动 deepseek-v3)
    """
    # 获取 LLM
    llm = get_llm(temperature=0)

    # 创建提示词
    prompt = create_ahp_prompt()

    # 创建链
    chain = prompt | llm

    return chain


async def run_ahp_scoring(user_description: str) -> str:
    """
    运行 AHP 打分，返回 JSON 文本

    Args:
        user_description: 用户暴雨场景描述

    Returns:
        LLM 输出的 JSON 文本
    """
    chain = create_ahp_chain()
    result = await chain.ainvoke({"user_description": user_description})
    return result.content
```

---

## 7. LangGraph 状态定义

**文件**: `src/graph/state.py`

```python
from typing import TypedDict, Annotated, List, Dict, Optional, Sequence
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


class RiskAssessmentState(TypedDict):
    """风险评估智能体的全局状态"""

    # 消息历史
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # ========== 输入 ==========
    user_description: str                   # 用户暴雨场景描述
    fishnet_path: str                       # 渔网数据路径
    district_boundary_path: str             # 行政区划边界路径

    # ========== AHP 打分 ==========
    llm_output: Optional[str]               # LLM 原始输出
    ahp_json: Optional[Dict]                # 解析后的 JSON
    exposure_matrix: Optional[List[List[float]]]  # 孕灾环境矩阵
    vulnerability_matrix: Optional[List[List[float]]] # 脆弱性矩阵

    # ========== 样本收集 ==========
    all_samples: List[Dict]                 # 所有通过的样本
    sample_count: int                       # 有效样本数量

    # ========== 一致性检验结果 ==========
    consistency_result: Optional[Dict]      # 一致性检验结果
    passed_consistency: bool                # 是否通过

    # ========== 最终权重 ==========
    final_weights: Optional[Dict]           # 最终权重 {"因子名": 权重值}

    # ========== 输出 ==========
    output_dir: str                         # 输出目录
    json_output_path: Optional[str]         # JSON 输出路径
    risk_map_path: Optional[str]            # 风险地图路径

    # ========== 流程控制 ==========
    current_step: str
    error_message: Optional[str]
    retry_count: int
    max_retries: int = 3
```

---

## 8. 节点函数 (简化版)

**文件**: `src/graph/nodes.py`

```python
from langchain_core.messages import AIMessage
import json
import logging

from .state import RiskAssessmentState
from .tools.consistency_tool import check_consistency
from .tools.weight_tool import average_weights
from .tools.risk_map_tool import generate_risk_map
from ..chains.ahp_chain import run_ahp_scoring

logger = logging.getLogger(__name__)


# ========== 节点: LLM AHP 打分 ==========

async def llm_ahp_scoring_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """LLM AHP 打分节点"""
    logger.info("=== 节点: llm_ahp_scoring ===")

    # 调用 LLM
    llm_output = await run_ahp_scoring(state["user_description"])
    state["llm_output"] = llm_output

    state["messages"].append(AIMessage(content=f"🤖 LLM 打分完成"))

    return state


# ========== 节点: 解析 JSON ==========

def parse_json_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """解析 JSON 节点"""
    logger.info("=== 节点: parse_json ===")

    llm_output = state["llm_output"]

    # 提取 JSON
    if "```json" in llm_output:
        json_start = llm_output.find("```json") + 7
        json_end = llm_output.find("```", json_start)
        json_str = llm_output[json_start:json_end].strip()
    else:
        json_str = llm_output.strip()

    # 解析
    ahp_json = json.loads(json_str)
    state["ahp_json"] = ahp_json
    state["exposure_matrix"] = ahp_json["exposure_ahp"]["matrix"]
    state["vulnerability_matrix"] = ahp_json["vulnerability_ahp"]["matrix"]

    state["messages"].append(AIMessage(content=f"📋 JSON 解析成功"))

    return state


# ========== 节点: 一致性检验 (调用工具) ==========

def consistency_check_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """一致性检验节点 - 调用工具"""
    logger.info("=== 节点: consistency_check ===")

    # 调用一致性检验工具
    result = check_consistency.invoke({
        "exposure_matrix": state["exposure_matrix"],
        "vulnerability_matrix": state["vulnerability_matrix"]
    })

    state["consistency_result"] = result
    state["passed_consistency"] = result["passed"]

    # 如果通过，保存样本
    if result["passed"]:
        state["all_samples"].append({
            "exposure_weights": result["exposure_weights"],
            "vulnerability_weights": result["vulnerability_weights"]
        })
        state["sample_count"] = len(state["all_samples"])

    status = "✅ 通过" if result["passed"] else "❌ 未通过"
    state["messages"].append(AIMessage(
        content=f"🔍 一致性检验 {status}\n" +
                 f"  • 综合CR: {result['combined_cr']:.4f}\n" +
                 f"  • 样本数: {state['sample_count']}"
    ))

    return state


# ========== 节点: 计算平均权重 (调用工具) ==========

def average_weights_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """平均权重节点 - 调用工具"""
    logger.info("=== 节点: average_weights ===")

    # 调用权重平均工具
    result = average_weights.invoke({"all_samples": state["all_samples"]})

    # 构建最终权重字典
    exp_factors = ["地形高程", "不透水地表", "植被覆盖", "地形湿度指数"]
    vul_factors = ["人口密度", "道路密度"]

    final_weights = {}
    final_weights.update(dict(zip(exp_factors, result["exposure_weights"])))
    final_weights.update(dict(zip(vul_factors, result["vulnerability_weights"])))

    state["final_weights"] = final_weights

    state["messages"].append(AIMessage(
        content=f"📊 权重平均完成\n" +
                 f"  • 样本数: {result['sample_count']}\n" +
                 f"  • 最终权重: {final_weights}"
    ))

    return state


# ========== 节点: 生成风险地图 (调用工具) ==========

def generate_risk_map_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """生成风险地图节点 - 调用工具"""
    logger.info("=== 节点: generate_risk_map ===")

    # 调用风险图生成工具
    output_path = f"{state['output_dir']}/risk_map.html"

    result = generate_risk_map.invoke({
        "fishnet_path": state["fishnet_path"],
        "district_boundary_path": state["district_boundary_path"],
        "output_html_path": output_path,
        "combined_weights": state["final_weights"]
    })

    state["risk_map_path"] = result

    # 保存 JSON 输出
    json_path = f"{state['output_dir']}/ahp_output.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "final_weights": state["final_weights"],
            "samples": state["all_samples"],
            "ahp_json": state["ahp_json"]
        }, f, ensure_ascii=False, indent=2)

    state["json_output_path"] = json_path

    state["messages"].append(AIMessage(
        content=f"🎨 风险地图生成完成\n" +
                 f"  • 地图: {result}\n" +
                 f"  • JSON: {json_path}\n" +
                 f"\n✅ 风险评估流程完成!"
    ))

    return state
```

---

## 9. LangGraph 构建

**文件**: `src/graph/graph.py`

```python
from langgraph.graph import StateGraph, END

from .state import RiskAssessmentState
from .nodes import (
    llm_ahp_scoring_node,
    parse_json_node,
    consistency_check_node,
    average_weights_node,
    generate_risk_map_node
)


def create_risk_assessment_graph():
    """创建风险评估 LangGraph"""

    workflow = StateGraph(RiskAssessmentState)

    # 添加节点
    workflow.add_node("llm_ahp_scoring", llm_ahp_scoring_node)
    workflow.add_node("parse_json", parse_json_node)
    workflow.add_node("consistency_check", consistency_check_node)
    workflow.add_node("average_weights", average_weights_node)
    workflow.add_node("generate_risk_map", generate_risk_map_node)

    # 设置入口
    workflow.set_entry_point("llm_ahp_scoring")

    # 添加边
    workflow.add_edge("llm_ahp_scoring", "parse_json")
    workflow.add_edge("parse_json", "consistency_check")

    # 条件边: 一致性检验
    def check_consistency_condition(state: RiskAssessmentState) -> str:
        if state["passed_consistency"]:
            if state["sample_count"] >= 20:
                return "average_weights"
            else:
                return "llm_ahp_scoring"
        else:
            if state["retry_count"] < state["max_retries"]:
                state["retry_count"] += 1
                return "llm_ahp_scoring"
            else:
                # 达到最大重试次数，继续
                return "llm_ahp_scoring"

    workflow.add_conditional_edges(
        "consistency_check",
        check_consistency_condition,
        {
            "average_weights": "average_weights",
            "llm_ahp_scoring": "llm_ahp_scoring"
        }
    )

    workflow.add_edge("average_weights", "generate_risk_map")
    workflow.add_edge("generate_risk_map", END)

    return workflow.compile()


def run_risk_assessment(
    user_description: str,
    fishnet_path: str,
    district_boundary_path: str,
    output_dir: str = "data/output"
) -> dict:
    """运行风险评估流程"""
    app = create_risk_assessment_graph()

    initial_state: RiskAssessmentState = {
        "messages": [],
        "user_description": user_description,
        "fishnet_path": fishnet_path,
        "district_boundary_path": district_boundary_path,
        "llm_output": None,
        "ahp_json": None,
        "exposure_matrix": None,
        "vulnerability_matrix": None,
        "all_samples": [],
        "sample_count": 0,
        "consistency_result": None,
        "passed_consistency": False,
        "final_weights": None,
        "output_dir": output_dir,
        "json_output_path": None,
        "risk_map_path": None,
        "current_step": "",
        "error_message": None,
        "retry_count": 0,
        "max_retries": 3
    }

    result = app.invoke(initial_state)
    return result
```

---

## 10. CLI 入口

**文件**: `src/main.py`

```python
import typer
from rich.console import Console
from src.graph.graph import run_risk_assessment

app = typer.Typer()
console = Console()


@app.command()
def run(
    description: str = typer.Option(..., "--description", "-d", help="暴雨场景描述"),
    fishnet: str = typer.Option(..., "--fishnet", "-f", help="渔网数据路径"),
    boundary: str = typer.Option(..., "--boundary", "-b", help="行政区划边界路径"),
    output: str = typer.Option("data/output", "--output", "-o", help="输出目录")
):
    """运行风险评估"""
    console.print("[bold blue]🚀 启动风险评估智能体...[/bold blue]")

    result = run_risk_assessment(
        user_description=description,
        fishnet_path=fishnet,
        district_boundary_path=boundary,
        output_dir=output
    )

    for msg in result.get("messages", []):
        console.print(msg.content)

    console.print(f"\n[bold green]✅ 完成! 结果保存在: {output}[/bold green]")


if __name__ == "__main__":
    app()
```

---

## 环境变量配置

**文件**: `.env`

```bash
# 硅基流动 API Key
SILICONFLOW_API_KEY=your_api_key_here
```

---

## 依赖包

**文件**: `requirements.txt`

```
# LangChain 生态
langchain>=0.1.0
langchain-core>=0.1.0
langchain-openai>=0.0.5
langgraph>=0.0.20

# 科学计算
numpy>=1.24.0
pandas>=2.0.0

# 地理空间
geopandas>=0.13.0
rasterio>=1.3.0

# 可视化
folium>=0.14.0
mapclassify>=2.5.0

# CLI
typer>=0.9.0
rich>=13.0.0

# 数据验证
pydantic>=2.0.0

# 环境变量
python-dotenv>=1.0.0
```

---

## 使用示例

```bash
# 设置环境变量
export SILICONFLOW_API_KEY=your_key

# 运行风险评估
python -m src.main run \
  --description "郑州市遭遇特大暴雨，24小时降雨量超过500mm，主城区严重内涝，多地积水超过1米..." \
  --fishnet "data/input/zhengzhou_fishnet.shp" \
  --boundary "data/input/zhengzhou_boundary.shp" \
  --output "data/output"
```

---

## 关键文件总结

| 文件 | 描述 | 状态 |
|------|------|------|
| `config/model_config.py` | 硅基流动模型配置 | ⭐ 新增 |
| `src/graph/tools/consistency_tool.py` | 一致性检验工具 | ⭐ 新增 |
| `src/graph/tools/weight_tool.py` | 权重平均工具 | ⭐ 新增 |
| `src/graph/tools/risk_map_tool.py` | 风险图生成工具 | ⭐ 新增 |
| `src/prompts/ahp_prompt.py` | AHP 打分提示词 | 简化 |
| `src/chains/ahp_chain.py` | LLM 调用链 | 简化 |
| `src/graph/state.py` | 状态定义 | 简化 |
| `src/graph/nodes.py` | 节点函数 | 工具调用 |
| `src/graph/graph.py` | LangGraph 构建 | 简化 |
| `src/main.py` | CLI 入口 | - |

---

**计划已更新，确认这6点后可以开始执行。是否继续？**
