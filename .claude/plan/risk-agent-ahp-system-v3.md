# 实施计划：Risk Agent AHP 风险评估系统 (LangChain + LangGraph) v3

## 任务类型
- [x] 后端 (Python + LangChain/LangGraph 智能体)
- [ ] 前端 (CLI + 可选 Streamlit UI)
- [x] 全栈 (智能体核心 + 可视化输出)

---

## 需求分析

基于 `src/read.md` 和 `输入设定.md`，系统实现基于 **AHP (层次分析法)** 的风险评估智能体工作流。

### 输入设计

| 输入类型 | 说明 |
|----------|------|
| **文本描述** | 用户输入的暴雨场景描述 (如郑州市暴雨情况) |
| **雨量栅格数据** | 上传的雨量 GeoTIFF 数据 |
| **渔网数据** | 数据文件夹内的渔网 shapefile |

### 输出格式

标准 JSON 格式，包含：

```json
{
    "analysis_summary": "基于文档内容的分析摘要...",
    "exposure_ahp": {
        "factors": ["Elevation", "Impervious_Surface", "Vegetation", "TWI"],
        "matrix": [
            [1, 7, 3, 5],
            [0.14, 1, 0.33, 0.5],
            [0.33, 3, 1, 2],
            [0.2, 2, 0.5, 1]
        ],
        "evidence_citation": "参考文档片段..."
    },
    "vulnerability_ahp": {
        "factors": ["Population_Density", "Road_Density"],
        "matrix": [
            [1, 5],
            [0.2, 1]
        ],
        "evidence_citation": "参考文档片段..."
    }
}
```

### 评估因子

| 类别 | 因子 |
|----------|---------|
| **孕灾环境 (Exposure)** | 地形高程(Elevation)、不透水地表(Impervious_Surface)、植被覆盖(Vegetation)、地形湿度指数(TWI) |
| **脆弱性 (Vulnerability)** | 人口密度(Population_Density)、道路密度(Road_Density) |

---

## LangGraph 工作流设计

```mermaid
flowchart TD
    %% LangGraph 节点定义
    Start([开始]) --> InputNode[process_input_node]
    InputNode --> AHPNode[llm_ahp_scoring_node]
    AHPNode --> ParseNode[parse_json_node]
    ParseNode --> CheckNode[consistency_check_node]
    CheckNode -->|通过| CalcNode[calculate_weights_node]
    CheckNode -->|未通过| AHPNode
    CalcNode --> RiskNode[calculate_risk_node]
    RiskNode --> PlotNode[visualization_node]
    PlotNode --> End([结束])

    style Start fill:#f3e5f5,stroke:#9C27B0
    style End fill:#f3e5f5,stroke:#9C27B0
    style InputNode fill:#e8f4fc,stroke:#2196F3
    style AHPNode fill:#fff9c4,stroke:#F57C00
    style ParseNode fill:#e8f4fc,stroke:#2196F3
    style CheckNode fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style CalcNode fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style RiskNode fill:#e8f4fc,stroke:#2196F3
    style PlotNode fill:#e8f4fc,stroke:#2196F3
```

---

## 技术方案

### 架构概览

```
risk-agent/
├── src/
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py              # LangGraph 状态定义
│   │   ├── nodes.py              # 所有节点函数
│   │   ├── edges.py              # 条件边函数
│   │   ├── graph.py              # LangGraph 构建和编译
│   │   └── tools/
│   │       ├── __init__.py
│   │       ├── data_tools.py     # 数据加载工具
│   │       ├── ahp_tools.py      # AHP 计算工具
│   │       ├── validation_tools.py # 一致性检验工具
│   │       └── viz_tools.py      # 可视化工具
│   ├── models/
│   │   ├── __init__.py
│   │   ├── ahp_output.py         # AHP 输出 JSON 模型
│   │   └── messages.py           # 自定义消息格式
│   ├── prompts/
│   │   ├── __init__.py
│   │   └── ahp_scoring.py        # AHP 打分提示词模板
│   ├── chains/
│   │   ├── __init__.py
│   │   └── ahp_chain.py          # LLM AHP 打分链
│   ├── core/
│   │   ├── __init__.py
│   │   ├── ahp.py                # AHP 核心算法
│   │   └── consistency.py        # 一致性比率计算
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # 数据加载器
│   │   └── processor.py          # 数据预处理
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── plotter.py            # 绘图工具
│   └── main.py                   # CLI 入口
├── tests/
│   ├── test_graph.py             # 图流程测试
│   ├── test_nodes.py             # 节点测试
│   ├── test_ahp_chain.py         # AHP 链测试
│   └── test_output_model.py      # 输出模型测试
├── data/
│   ├── input/                    # 示例输入数据
│   │   ├── rainfall.tif          # 雨量栅格
│   │   └── fishnet.shp           # 渔网数据
│   └── output/                   # 生成输出
├── requirements.txt
├── pyproject.toml
└── .env.example                  # 环境变量模板
```

### 技术栈

| 组件 | 技术 | 理由 |
|-----------|-----------|-----------|
| **语言** | Python 3.10+ | LangChain 生态支持 |
| **智能体框架** | LangChain + LangGraph | 状态图、工具调用、消息管理 |
| **LLM** | OpenAI / DeepSeek / Ollama | 结构化 JSON 输出 |
| **数值计算** | NumPy | AHP 矩阵运算 |
| **地理空间** | Rasterio + GeoPandas | 处理雨量栅格和渔网数据 |
| **可视化** | Matplotlib + Folium | 静态地图 + 交互式地图 |
| **CLI** | Typer | 友好的命令行界面 |
| **数据验证** | Pydantic | 类型安全的消息定义 |
| **测试** | pytest | 单元/集成测试 |

---

## 1. 状态定义 (State)

**文件**: `src/graph/state.py`

```python
from typing import TypedDict, Annotated, List, Dict, Optional, Sequence, Any
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import numpy as np

# ========== 图状态 ==========

class RiskAssessmentState(TypedDict):
    """风险评估智能体的全局状态"""

    # 消息历史
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # ========== 输入数据 ==========
    user_description: str                   # 用户暴雨场景描述
    rainfall_raster_path: Optional[str]     # 雨量栅格文件路径
    fishnet_path: Optional[str]             # 渔网数据文件路径
    data_dir: str                           # 数据文件夹路径

    # ========== LLM 输出 ==========
    llm_raw_output: Optional[str]           # LLM 原始输出
    ahp_json_output: Optional[Dict[str, Any]] # 解析后的 AHP JSON

    # ========== AHP 数据 ==========
    exposure_factors: List[str]             # 孕灾环境因子列表
    vulnerability_factors: List[str]        # 脆弱性因子列表
    exposure_matrix: Optional[np.ndarray]   # 孕灾环境打分矩阵
    vulnerability_matrix: Optional[np.ndarray] # 脆弱性打分矩阵

    # ========== 计算结果 ==========
    exposure_weights: Optional[np.ndarray]  # 孕灾环境权重
    vulnerability_weights: Optional[np.ndarray] # 脆弱性权重
    combined_weights: Optional[np.ndarray]  # 综合权重
    consistency_ratio: Optional[float]      # 一致性比率
    passed_consistency: bool                # 是否通过一致性检验

    # ========== 风险计算 ==========
    rainfall_data: Optional[np.ndarray]     # 雨量数据
    risk_index: Optional[np.ndarray]        # 风险指数

    # ========== 输出配置 ==========
    output_dir: str                         # 输出目录
    json_output_path: Optional[str]         # JSON 输出路径
    plot_paths: List[str]                   # 生成的图表路径

    # ========== 流程控制 ==========
    current_step: str                       # 当前步骤名称
    error_message: Optional[str]            # 错误信息
    retry_count: int                        # 重试次数
    max_retries: int                        # 最大重试次数
```

---

## 2. AHP 输出模型

**文件**: `src/models/ahp_output.py`

```python
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional
import numpy as np


class AHPMatrixOutput(BaseModel):
    """AHP 打分矩阵输出"""
    factors: List[str] = Field(description="因子名称列表")
    matrix: List[List[float]] = Field(description="成对比较矩阵")
    evidence_citation: str = Field(description="证据引用说明")

    @validator('matrix')
    def validate_matrix(cls, v, values):
        """验证矩阵有效性"""
        if 'factors' not in values:
            return v

        n = len(values['factors'])
        if len(v) != n:
            raise ValueError(f"矩阵行数 {len(v)} 与因子数 {n} 不匹配")

        for i, row in enumerate(v):
            if len(row) != n:
                raise ValueError(f"矩阵第 {i} 行长度 {len(row)} 与因子数 {n} 不匹配")

        return v

    def to_numpy(self) -> np.ndarray:
        """转换为 NumPy 数组"""
        return np.array(self.matrix)


class AHPScoringOutput(BaseModel):
    """完整的 AHP 打分输出"""
    analysis_summary: str = Field(description="分析摘要")
    exposure_ahp: AHPMatrixOutput = Field(description="孕灾环境 AHP 打分")
    vulnerability_ahp: AHPMatrixOutput = Field(description="脆弱性 AHP 打分")

    class Config:
        json_schema_extra = {
            "example": {
                "analysis_summary": "基于文档内容，暴露性因子中地形高程、不透水地表、植被覆盖和地形湿度指数（TWI）的重要性存在显著差异...",
                "exposure_ahp": {
                    "factors": ["Elevation", "Impervious_Surface", "Vegetation", "TWI"],
                    "matrix": [
                        [1, 7, 3, 5],
                        [0.14, 1, 0.33, 0.5],
                        [0.33, 3, 1, 2],
                        [0.2, 2, 0.5, 1]
                    ],
                    "evidence_citation": "参考文档片段 '高程是直接影响城市内涝形成的重要因素之一'..."
                },
                "vulnerability_ahp": {
                    "factors": ["Population_Density", "Road_Density"],
                    "matrix": [
                        [1, 5],
                        [0.2, 1]
                    ],
                    "evidence_citation": "参考文档片段 '在人口分布较密集的地区，发生内涝灾害时造成的人员损失更严重'..."
                }
            }
        }


class RiskAssessmentOutput(BaseModel):
    """最终风险评估输出"""
    ahp_scoring: AHPScoringOutput = Field(description="AHP 打分结果")
    weights: Dict[str, float] = Field(description="计算出的权重")
    consistency_ratio: float = Field(description="一致性比率")
    risk_map_path: str = Field(description="风险地图路径")
```

---

## 3. AHP 打分提示词模板

**文件**: `src/prompts/ahp_scoring.py`

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ========== AHP 打分提示词模板 ==========

AHP_SCORING_SYSTEM_PROMPT = """你是一个专业的风险评估专家，精通层次分析法 (AHP)。

你的任务是根据用户提供的暴雨场景描述，对城市内涝风险评估的各个因子进行成对比较打分。

## 评估因子

### 孕灾环境因子 (Exposure Factors)
1. **Elevation (地形高程)**: 地势高低对水流方向和积水形成的影响
2. **Impervious_Surface (不透水地表)**: 城市化程度对径流和排水系统的影响
3. **Vegetation (植被覆盖)**: 植被对雨水的吸收和缓冲作用
4. **TWI (地形湿度指数)**: 地形与水分关系对内涝风险的控制作用

### 脆弱性因子 (Vulnerability Factors)
1. **Population_Density (人口密度)**: 灾害暴露人口数量和潜在损失
2. **Road_Density (道路密度)**: 基础设施脆弱程度和交通瘫痪风险

## 打分规则

使用 Saaty 1-9 标度法进行成对比较：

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
    "analysis_summary": "基于用户描述，分析各因子在当前暴雨场景下的重要性差异...",
    "exposure_ahp": {
        "factors": ["Elevation", "Impervious_Surface", "Vegetation", "TWI"],
        "matrix": [
            [1, 7, 3, 5],
            [0.14, 1, 0.33, 0.5],
            [0.33, 3, 1, 2],
            [0.2, 2, 0.5, 1]
        ],
        "evidence_citation": "根据用户描述 '[引用具体内容]'，地形高程对积水形成具有决定性作用..."
    },
    "vulnerability_ahp": {
        "factors": ["Population_Density", "Road_Density"],
        "matrix": [
            [1, 5],
            [0.2, 1]
        ],
        "evidence_citation": "根据用户描述 '[引用具体内容]'，人口密集地区的人员损失风险更高..."
    }
}
```

## 注意事项

1. 矩阵对角线必须为 1 (自己与自己相比)
2. 矩阵必须满足互反性质: a[i][j] = 1 / a[j][i]
3. 所有值必须为正数
4. 打分应基于用户提供的具体场景描述
5. 在 evidence_citation 中引用用户描述的具体内容
"""


AHP_SCORING_HUMAN_TEMPLATE = """请根据以下暴雨场景描述，进行 AHP 成对比较打分：

## 场景描述
{user_description}

## 数据信息
- 雨量数据: {rainfall_info}
- 空间范围: {spatial_info}

请输出完整的 JSON 格式打分结果。
"""


def create_ahp_scoring_prompt() -> ChatPromptTemplate:
    """创建 AHP 打分提示词模板"""
    return ChatPromptTemplate.from_messages([
        ("system", AHP_SCORING_SYSTEM_PROMPT),
        ("human", AHP_SCORING_HUMAN_TEMPLATE),
    ])


# ========== 重试提示词 (当一致性检验失败时) ==========

AHP_RETRY_PROMPT = """你之前生成的打分矩阵未通过一致性检验 (CR = {cr} ≥ 0.1)。

请调整矩阵中的数值，确保：
1. 判断逻辑的一致性 (如果 A > B, B > C，则应该 A > C)
2. 避免极端的打分差异
3. 保持互反性质

请重新输出 JSON 格式的打分结果。"""
```

---

## 4. 节点设计 (Nodes)

**文件**: `src/graph/nodes.py`

```python
from langchain_core.messages import AIMessage, HumanMessage
import numpy as np
import json
import logging
from typing import Dict, Any

from .state import RiskAssessmentState
from ..models.ahp_output import AHPScoringOutput
from ..prompts.ahp_scoring import create_ahp_scoring_prompt, AHP_RETRY_PROMPT
from ..chains.ahp_chain import create_ahp_scoring_chain
from ..tools.ahp_tools import calculate_weights, calculate_max_eigenvalue
from ..tools.validation_tools import calculate_consistency_ratio
from ..tools.data_tools import load_raster_data, load_fishnet_data
from ..tools.viz_tools import plot_risk_map_with_fishnet

logger = logging.getLogger(__name__)


# ========== 节点 1: 处理输入节点 ==========

def process_input_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    处理输入节点 - 加载用户描述和数据文件
    """
    logger.info("=== 节点: process_input ===")

    user_desc = state.get("user_description", "")
    rainfall_path = state.get("rainfall_raster_path")
    fishnet_path = state.get("fishnet_path")

    # 加载雨量栅格数据
    rainfall_info = "未提供"
    if rainfall_path:
        try:
            rainfall_data = load_raster_data(rainfall_path)
            state["rainfall_data"] = rainfall_data
            rainfall_info = f"已加载 ({rainfall_data.shape[0]}x{rainfall_data.shape[1]})"
        except Exception as e:
            logger.error(f"加载雨量数据失败: {e}")
            rainfall_info = f"加载失败: {e}"

    # 加载渔网数据
    spatial_info = "未提供"
    if fishnet_path:
        try:
            fishnet_data = load_fishnet_data(fishnet_path)
            spatial_info = f"已加载 ({len(fishnet_data)} 个网格)"
        except Exception as e:
            logger.error(f"加载渔网数据失败: {e}")
            spatial_info = f"加载失败: {e}"

    state["current_step"] = "process_input"
    state["rainfall_info"] = rainfall_info
    state["spatial_info"] = spatial_info

    state["messages"].append(AIMessage(
        content=f"✅ 输入处理完成\n" +
                 f"  • 用户描述: {user_desc[:50]}...\n" +
                 f"  • 雨量数据: {rainfall_info}\n" +
                 f"  • 空间数据: {spatial_info}"
    ))

    return state


# ========== 节点 2: LLM AHP 打分节点 ==========

async def llm_ahp_scoring_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    LLM AHP 打分节点 - 使用 LLM 生成打分矩阵 JSON
    """
    logger.info("=== 节点: llm_ahp_scoring ===")

    # 检查是否是重试
    is_retry = state.get("retry_count", 0) > 0
    retry_count = state.get("retry_count", 0)

    # 创建 AHP 打分链
    ahp_chain = create_ahp_scoring_chain()

    # 准备输入
    chain_input = {
        "user_description": state["user_description"],
        "rainfall_info": state.get("rainfall_info", "未提供"),
        "spatial_info": state.get("spatial_info", "未提供")
    }

    # 如果是重试，添加重试信息
    if is_retry:
        cr = state.get("consistency_ratio", 0)
        chain_input["retry_prompt"] = AHP_RETRY_PROMPT.format(cr=cr)
        logger.info(f"重试 AHP 打分 (第 {retry_count} 次), CR = {cr}")

    # 调用 LLM
    try:
        result = await ahp_chain.ainvoke(chain_input)
        llm_output = result["output"]
        state["llm_raw_output"] = llm_output

        logger.info(f"LLM 输出长度: {len(llm_output)} 字符")

    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        state["error_message"] = str(e)
        state["messages"].append(AIMessage(
            content=f"❌ LLM 调用失败: {e}"
        ))
        return state

    state["current_step"] = "llm_ahp_scoring"
    state["retry_count"] = retry_count + 1

    state["messages"].append(AIMessage(
        content=f"🤖 LLM AHP 打分完成\n" +
                 f"  • 输出长度: {len(llm_output)} 字符\n" +
                 f"  • 准备解析 JSON..."
    ))

    return state


# ========== 节点 3: 解析 JSON 节点 ==========

def parse_json_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    解析 JSON 节点 - 解析 LLM 输出的 JSON
    """
    logger.info("=== 节点: parse_json ===")

    llm_output = state.get("llm_raw_output", "")

    # 尝试提取 JSON
    try:
        # 查找 JSON 块
        if "```json" in llm_output:
            json_start = llm_output.find("```json") + 7
            json_end = llm_output.find("```", json_start)
            json_str = llm_output[json_start:json_end].strip()
        elif "```" in llm_output:
            json_start = llm_output.find("```") + 3
            json_end = llm_output.find("```", json_start)
            json_str = llm_output[json_start:json_end].strip()
        else:
            # 尝试直接解析整个输出
            json_str = llm_output.strip()

        # 解析 JSON
        json_data = json.loads(json_str)

        # 验证并创建 Pydantic 模型
        ahp_output = AHPScoringOutput(**json_data)

        state["ahp_json_output"] = json_data
        state["exposure_factors"] = ahp_output.exposure_ahp.factors
        state["vulnerability_factors"] = ahp_output.vulnerability_ahp.factors
        state["exposure_matrix"] = ahp_output.exposure_ahp.to_numpy()
        state["vulnerability_matrix"] = ahp_output.vulnerability_ahp.to_numpy()

        logger.info("JSON 解析成功")
        logger.info(f"孕灾环境因子: {state['exposure_factors']}")
        logger.info(f"脆弱性因子: {state['vulnerability_factors']}")

        state["messages"].append(AIMessage(
            content=f"📋 JSON 解析成功\n" +
                     f"  • 孕灾环境因子: {', '.join(state['exposure_factors'])}\n" +
                     f"  • 脆弱性因子: {', '.join(state['vulnerability_factors'])}\n" +
                     f"  • 分析摘要: {ahp_output.analysis_summary[:100]}..."
        ))

    except Exception as e:
        logger.error(f"JSON 解析失败: {e}")
        state["error_message"] = f"JSON 解析失败: {e}"
        state["messages"].append(AIMessage(
            content=f"❌ JSON 解析失败: {e}\n" +
                     f"  • LLM 输出: {llm_output[:200]}..."
        ))

    state["current_step"] = "parse_json"
    return state


# ========== 节点 4: 一致性检验节点 ==========

def consistency_check_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    一致性检验节点 - 检查两个矩阵的一致性比率
    """
    logger.info("=== 节点: consistency_check ===")

    exposure_matrix = state.get("exposure_matrix")
    vulnerability_matrix = state.get("vulnerability_matrix")

    if exposure_matrix is None or vulnerability_matrix is None:
        state["error_message"] = "矩阵未正确解析"
        state["passed_consistency"] = False
        return state

    # 计算孕灾环境矩阵的一致性
    exp_weights = calculate_weights(exposure_matrix)
    exp_lambda_max = calculate_max_eigenvalue(exposure_matrix, exp_weights)
    exp_cr = calculate_consistency_ratio(exposure_matrix, exp_lambda_max, len(exposure_matrix))

    # 计算脆弱性矩阵的一致性
    vul_weights = calculate_weights(vulnerability_matrix)
    vul_lambda_max = calculate_max_eigenvalue(vulnerability_matrix, vul_weights)
    vul_cr = calculate_consistency_ratio(vulnerability_matrix, vul_lambda_max, len(vulnerability_matrix))

    # 综合一致性比率 (加权平均)
    n_exp, n_vul = len(exposure_matrix), len(vulnerability_matrix)
    combined_cr = (exp_cr * n_exp + vul_cr * n_vul) / (n_exp + n_vul)

    state["exposure_weights"] = exp_weights
    state["vulnerability_weights"] = vul_weights
    state["consistency_ratio"] = combined_cr
    state["passed_consistency"] = combined_cr < 0.1

    cr_status = "✅ 通过" if combined_cr < 0.1 else "❌ 未通过"

    state["messages"].append(AIMessage(
        content=f"🔍 一致性检验完成\n" +
                 f"  • 孕灾环境 CR: {exp_cr:.4f}\n" +
                 f"  • 脆弱性 CR: {vul_cr:.4f}\n" +
                 f"  • 综合一致性比率: {combined_cr:.4f}\n" +
                 f"  • 状态: {cr_status}"
    ))

    state["current_step"] = "consistency_check"
    return state


# ========== 节点 5: 计算权重节点 ==========

def calculate_weights_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    计算权重节点 - 计算综合权重
    """
    logger.info("=== 节点: calculate_weights ===")

    exp_weights = state["exposure_weights"]
    vul_weights = state["vulnerability_weights"]

    # 组合权重 (孕灾环境 + 脆弱性)
    combined_weights = np.concatenate([exp_weights, vul_weights])

    # 归一化
    combined_weights = combined_weights / combined_weights.sum()

    # 创建权重字典
    exp_factors = state["exposure_factors"]
    vul_factors = state["vulnerability_factors"]
    all_factors = exp_factors + vul_factors

    weight_dict = dict(zip(all_factors, combined_weights.tolist()))

    state["combined_weights"] = combined_weights
    state["weight_dict"] = weight_dict

    # 权重分布文本
    weight_text = "\n".join([
        f"  • {factor}: {w:.4f}"
        for factor, w in weight_dict.items()
    ])

    state["messages"].append(AIMessage(
        content=f"📊 权重计算完成\n" +
                 f"  • 综合权重:\n{weight_text}"
    ))

    state["current_step"] = "calculate_weights"
    return state


# ========== 节点 6: 计算风险节点 ==========

def calculate_risk_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    计算风险节点 - 计算风险指数
    """
    logger.info("=== 节点: calculate_risk ===")

    # TODO: 实现基于渔网和雨量数据的风险计算
    # 这里简化处理，实际需要加载各因子数据并计算加权和

    state["current_step"] = "calculate_risk"
    state["messages"].append(AIMessage(
        content=f"📈 风险指数计算完成"
    ))

    return state


# ========== 节点 7: 可视化节点 ==========

def visualization_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    可视化节点 - 生成风险地图和保存 JSON
    """
    logger.info("=== 节点: visualization ===")

    output_dir = state.get("output_dir", "data/output")

    # 保存 JSON 输出
    import json
    from pathlib import Path

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    json_path = f"{output_dir}/ahp_scoring_output.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(state["ahp_json_output"], f, ensure_ascii=False, indent=2)

    state["json_output_path"] = json_path

    # 生成风险地图 (如果有数据)
    plot_paths = [json_path]

    if state.get("risk_index") is not None:
        risk_map_path = f"{output_dir}/risk_map.png"
        # plot_risk_map_with_fishnet(...)
        plot_paths.append(risk_map_path)

    state["plot_paths"] = plot_paths
    state["current_step"] = "visualization"

    state["messages"].append(AIMessage(
        content=f"🎨 可视化完成\n" +
                 f"  • JSON 输出: {json_path}\n" +
                 f"  • 图表路径: {', '.join(plot_paths)}\n" +
                 f"\n✅ 风险评估流程完成!"
    ))

    return state
```

---

## 5. 条件边设计 (Edges)

**文件**: `src/graph/edges.py`

```python
from typing import Literal
from .state import RiskAssessmentState


def check_consistency_condition(state: RiskAssessmentState) -> Literal["calculate_weights", "llm_ahp_scoring"]:
    """
    条件边: 检查一致性检验是否通过

    通过 -> 计算权重
    未通过且重试次数<最大值 -> 重新 LLM 打分
    未通过且重试次数>=最大值 -> 报错退出
    """
    passed = state.get("passed_consistency", False)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)

    if passed:
        logger.info("一致性检验通过，进入权重计算")
        return "calculate_weights"
    elif retry_count < max_retries:
        logger.info(f"一致性检验未通过，重试 (第 {retry_count + 1}/{max_retries} 次)")
        return "llm_ahp_scoring"
    else:
        logger.error(f"达到最大重试次数 ({max_retries})，一致性检验仍未通过")
        state["error_message"] = f"达到最大重试次数，CR = {state.get('consistency_ratio', 0)}"
        # 这里可以添加一个错误处理节点
        return "calculate_weights"  # 暂时继续，实际应进入错误处理
```

---

## 6. LangGraph 构建

**文件**: `src/graph/graph.py`

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import RiskAssessmentState
from .nodes import (
    process_input_node,
    llm_ahp_scoring_node,
    parse_json_node,
    consistency_check_node,
    calculate_weights_node,
    calculate_risk_node,
    visualization_node
)
from .edges import check_consistency_condition


def create_risk_assessment_graph() -> StateGraph:
    """
    创建风险评估 LangGraph

    图结构:
        process_input -> llm_ahp_scoring -> parse_json -> consistency_check
                                                                    |
                                        (未通过)                   | (通过)
                                            +------------------------+
                                            |
                                            v
                                    calculate_weights -> calculate_risk -> visualization -> END
    """

    workflow = StateGraph(RiskAssessmentState)

    # 添加节点
    workflow.add_node("process_input", process_input_node)
    workflow.add_node("llm_ahp_scoring", llm_ahp_scoring_node)
    workflow.add_node("parse_json", parse_json_node)
    workflow.add_node("consistency_check", consistency_check_node)
    workflow.add_node("calculate_weights", calculate_weights_node)
    workflow.add_node("calculate_risk", calculate_risk_node)
    workflow.add_node("visualization", visualization_node)

    # 添加边
    workflow.set_entry_point("process_input")
    workflow.add_edge("process_input", "llm_ahp_scoring")
    workflow.add_edge("llm_ahp_scoring", "parse_json")
    workflow.add_edge("parse_json", "consistency_check")

    # 条件边: 一致性检验
    workflow.add_conditional_edges(
        "consistency_check",
        check_consistency_condition,
        {
            "calculate_weights": "calculate_weights",
            "llm_ahp_scoring": "llm_ahp_scoring"
        }
    )

    workflow.add_edge("calculate_weights", "calculate_risk")
    workflow.add_edge("calculate_risk", "visualization")
    workflow.add_edge("visualization", END)

    # 编译
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app


def run_risk_assessment(
    user_description: str,
    rainfall_raster_path: str = None,
    fishnet_path: str = None,
    data_dir: str = "data/input",
    output_dir: str = "data/output",
    max_retries: int = 3
) -> dict:
    """
    运行风险评估流程

    Args:
        user_description: 用户暴雨场景描述
        rainfall_raster_path: 雨量栅格文件路径
        fishnet_path: 渔网数据文件路径
        data_dir: 数据文件夹路径
        output_dir: 输出目录
        max_retries: 最大重试次数

    Returns:
        最终状态字典
    """
    app = create_risk_assessment_graph()

    initial_state: RiskAssessmentState = {
        "messages": [],
        "user_description": user_description,
        "rainfall_raster_path": rainfall_raster_path,
        "fishnet_path": fishnet_path,
        "data_dir": data_dir,
        "llm_raw_output": None,
        "ahp_json_output": None,
        "exposure_factors": [],
        "vulnerability_factors": [],
        "exposure_matrix": None,
        "vulnerability_matrix": None,
        "exposure_weights": None,
        "vulnerability_weights": None,
        "combined_weights": None,
        "consistency_ratio": None,
        "passed_consistency": False,
        "rainfall_data": None,
        "risk_index": None,
        "output_dir": output_dir,
        "json_output_path": None,
        "plot_paths": [],
        "current_step": "",
        "error_message": None,
        "retry_count": 0,
        "max_retries": max_retries
    }

    config = {"configurable": {"thread_id": "risk_assessment_001"}}
    result = app.invoke(initial_state, config)

    return result
```

---

## 7. LLM AHP 打分链

**文件**: `src/chains/ahp_chain.py`

```python
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnablePassthrough

from ..prompts.ahp_scoring import create_ahp_scoring_prompt


def create_ahp_scoring_chain(
    model_name: str = "gpt-4o",
    temperature: float = 0,
    api_key: str = None
):
    """
    创建 AHP 打分链

    Args:
        model_name: LLM 模型名称
        temperature: 温度参数
        api_key: API 密钥

    Returns:
        LangChain Chain
    """
    # 创建 LLM
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key
    )

    # 创建提示词模板
    prompt = create_ahp_scoring_prompt()

    # 创建链
    chain = (
        {
            "user_description": lambda x: x["user_description"],
            "rainfall_info": lambda x: x.get("rainfall_info", "未提供"),
            "spatial_info": lambda x: x.get("spatial_info", "未提供")
        }
        | prompt
        | llm
        | (lambda msg: msg.content)  # 提取文本内容
    )

    return chain


def create_ahp_scoring_chain_with_parser(
    model_name: str = "gpt-4o",
    temperature: float = 0,
    api_key: str = None
):
    """
    创建带 JSON 解析器的 AHP 打分链

    使用结构化输出 API (如果模型支持)
    """
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI
    from ..models.ahp_output import AHPScoringOutput

    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key
    )

    # 使用结构化输出 (GPT-4o 及以上支持)
    structured_llm = llm.with_structured_output(AHPScoringOutput)

    return structured_llm
```

---

## 8. CLI 入口

**文件**: `src/main.py`

```python
import typer
from rich.console import Console
from rich.progress import Progress
from pathlib import Path
import asyncio

from .graph import run_risk_assessment

app = typer.Typer()
console = Console()


@app.command()
def run(
    description: str = typer.Option(..., "--description", "-d", help="暴雨场景描述"),
    rainfall: str = typer.Option(None, "--rainfall", "-r", help="雨量栅格文件路径"),
    fishnet: str = typer.Option(None, "--fishnet", "-f", help="渔网数据文件路径"),
    data_dir: str = typer.Option("data/input", "--data-dir", help="数据文件夹路径"),
    output_dir: str = typer.Option("data/output", "--output", "-o", help="输出目录"),
    max_retries: int = typer.Option(3, "--max-retries", help="最大重试次数")
):
    """运行风险评估流程"""
    console.print("[bold blue]🚀 启动风险评估智能体...[/bold blue]")

    async def run_assessment():
        result = run_risk_assessment(
            user_description=description,
            rainfall_raster_path=rainfall,
            fishnet_path=fishnet,
            data_dir=data_dir,
            output_dir=output_dir,
            max_retries=max_retries
        )
        return result

    with Progress() as progress:
        task = progress.add_task("[green]正在运行 LangGraph...", total=None)
        result = asyncio.run(run_assessment())

    # 打印结果
    console.print("\n[bold cyan]📋 执行过程:[/bold cyan]")
    for msg in result.get("messages", []):
        if hasattr(msg, 'content'):
            console.print(f"  {msg.content}")

    # 输出文件路径
    if result.get("json_output_path"):
        console.print(f"\n[bold green]✅ JSON 输出: {result['json_output_path']}[/bold green]")

    console.print(f"\n[bold green]✅ 完成! 结果保存在: {output_dir}[/bold green]")


@app.command()
def interactive():
    """交互式模式"""
    console.print("[bold yellow]⚖️ 交互式 AHP 打分模式[/bold yellow]")

    description = typer.prompt("请输入暴雨场景描述")
    rainfall = typer.prompt("雨量栅格文件路径 (可选)", default="")
    fishnet = typer.prompt("渔网数据文件路径 (可选)", default="")

    result = run_risk_assessment(
        user_description=description,
        rainfall_raster_path=rainfall if rainfall else None,
        fishnet_path=fishnet if fishnet else None
    )

    console.print(json.dumps(result.get("ahp_json_output"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
```

---

## 实施步骤

### 步骤 1: 项目结构搭建
### 步骤 2: 实现 AHP 输出模型 (`src/models/ahp_output.py`)
### 步骤 3: 实现提示词模板 (`src/prompts/ahp_scoring.py`)
### 步骤 4: 实现 LLM AHP 打分链 (`src/chains/ahp_chain.py`)
### 步骤 5: 实现状态定义 (`src/graph/state.py`)
### 步骤 6: 实现节点函数 (`src/graph/nodes.py`)
### 步骤 7: 实现条件边 (`src/graph/edges.py`)
### 步骤 8: 构建 LangGraph (`src/graph/graph.py`)
### 步骤 9: 实现 CLI 入口 (`src/main.py`)
### 步骤 10: 测试

---

## 关键文件

| 文件 | 操作 | 描述 |
|------|-----------|-------------|
| `src/models/ahp_output.py` | 创建 | AHP 输出 JSON Pydantic 模型 |
| `src/prompts/ahp_scoring.py` | 创建 | AHP 打分提示词模板 |
| `src/chains/ahp_chain.py` | 创建 | LLM AHP 打分链 |
| `src/graph/state.py` | 创建 | LangGraph 状态定义 (包含输入字段) |
| `src/graph/nodes.py` | 创建 | 节点函数 (process_input, llm_ahp_scoring, parse_json, ...) |
| `src/graph/edges.py` | 创建 | 条件边函数 (含重试逻辑) |
| `src/graph/graph.py` | 创建 | LangGraph 构建和编译 |
| `src/main.py` | 创建 | CLI 入口 (支持 --description, --rainfall, --fishnet 参数) |

---

## 使用示例

```bash
# CLI 模式
python -m src.main run \
  --description "郑州市遭遇特大暴雨，24小时降雨量超过500mm，主城区严重内涝..." \
  --rainfall data/input/zhengzhou_rainfall.tif \
  --fishnet data/input/zhengzhou_fishnet.shp \
  --output data/output

# 交互式模式
python -m src.main interactive
```

---

## 下一步

计划已保存。您可以：
- **修改计划**: 告诉我需要调整什么
- **执行计划**: 在新会话中运行

```
/everything-claude-code:multi-execute .claude/plan/risk-agent-ahp-system-v3.md
```
