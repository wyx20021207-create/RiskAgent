# 实施计划：Risk Agent AHP 风险评估系统 (LangChain + LangGraph)

## 任务类型
- [x] 后端 (Python + LangChain/LangGraph 智能体)
- [ ] 前端 (CLI + 可选 Streamlit UI)
- [x] 全栈 (智能体核心 + 可视化输出)

---

## 需求分析

基于 `src/read.md`，系统实现基于 **AHP (层次分析法)** 的风险评估智能体工作流：

### 输入因子
| 类别 | 因子 |
|----------|---------|
| **孕灾环境** | 地形高程、不透水地表、植被覆盖、地形湿度指数 (TWI) |
| **脆弱性** | 人口密度、道路密度 |

### LangGraph 工作流设计

```mermaid
flowchart TD
    %% LangGraph 节点定义
    Start([开始]) --> InputNode[data_input_node]
    InputNode --> AHPNode[ahp_scoring_node]
    AHPNode --> CheckNode[consistency_check_node]
    CheckNode -->|通过| DecisionNode{sample_size_decision}
    CheckNode -->|未通过| AHPNode
    DecisionNode -->|样本数≥20| WeightNode[calculate_weights_node]
    DecisionNode -->|样本数<20| AHPNode
    WeightNode --> PlotNode[visualization_node]
    PlotNode --> End([结束])

    style Start fill:#f3e5f5,stroke:#9C27B0
    style End fill:#f3e5f5,stroke:#9C27B0
    style InputNode fill:#e8f4fc,stroke:#2196F3
    style AHPNode fill:#e8f4fc,stroke:#2196F3
    style CheckNode fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style DecisionNode fill:#fff8e1,stroke:#FFA000
    style WeightNode fill:#fff,stroke:#333,stroke-dasharray: 5 5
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
│   │   ├── factors.py            # 因子数据模型
│   │   └── messages.py           # 自定义消息格式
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
│   ├── agents/
│   │   ├── __init__.py
│   │   └── risk_agent.py         # LangChain Agent 定义
│   ├── chains/
│   │   ├── __init__.py
│   │   └── ahp_chain.py          # AHP 打分链
│   └── main.py                   # CLI 入口
├── tests/
│   ├── test_graph.py             # 图流程测试
│   ├── test_nodes.py             # 节点测试
│   ├── test_tools.py             # 工具测试
│   └── test_ahp.py               # AHP 算法测试
├── data/
│   ├── input/                    # 示例输入数据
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
| **数值计算** | NumPy | AHP 矩阵运算 |
| **数据分析** | Pandas | 数据处理 |
| **地理空间** | Rasterio + GeoPandas | 处理 DEM/NDVI 数据 |
| **可视化** | Matplotlib + Folium | 静态地图 + 交互式地图 |
| **CLI** | Typer | 友好的命令行界面 |
| **消息格式** | Pydantic | 类型安全的消息定义 |
| **测试** | pytest | 单元/集成测试 |
| **LLM** | OpenAI/本地模型 | AHP 交互式打分 (可选) |

---

## LangGraph 设计详解

### 1. 状态定义 (State)

**文件**: `src/graph/state.py`

```python
from typing import TypedDict, Annotated, List, Dict, Optional, Sequence
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import numpy as np

# ========== 图状态 ==========

class RiskAssessmentState(TypedDict):
    """风险评估智能体的全局状态"""

    # 消息历史 (用于 LLM 交互)
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # 输入数据
    factors: List[Dict]           # 评估因子列表
    factor_names: List[str]       # 因子名称

    # AHP 打分数据
    score_matrix: Optional[np.ndarray]      # 当前打分矩阵
    all_matrices: List[np.ndarray]          # 所有收集的矩阵
    sample_count: int                       # 有效样本数量

    # 计算结果
    weights: Optional[np.ndarray]           # 计算出的权重
    consistency_ratio: Optional[float]      # 一致性比率
    passed_consistency: bool                # 是否通过一致性检验

    # 最终结果
    final_weights: Optional[np.ndarray]     # 最终权重 (20个样本平均)
    risk_index: Optional[np.ndarray]        # 风险指数

    # 输出配置
    output_dir: str                         # 输出目录
    plot_paths: List[str]                   # 生成的图表路径

    # 流程控制
    current_step: str                       # 当前步骤名称
    error_message: Optional[str]            # 错误信息
    should_continue: bool                   # 是否继续流程

# ========== 节点输出状态 ==========

class AHPScoringOutput(TypedDict):
    """AHP 打分节点输出"""
    score_matrix: np.ndarray
    consistency_ratio: float
    passed: bool

class ConsistencyCheckOutput(TypedDict):
    """一致性检验节点输出"""
    passed: bool
    consistency_ratio: float
    should_retry: bool

class WeightCalculationOutput(TypedDict):
    """权重计算节点输出"""
    final_weights: np.ndarray
    sample_count: int
```

---

### 2. 节点设计 (Nodes)

**文件**: `src/graph/nodes.py`

```python
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph
import numpy as np
from typing import Dict, Any
import logging

from .state import RiskAssessmentState, AHPScoringOutput, ConsistencyCheckOutput, WeightCalculationOutput
from ..tools.data_tools import load_factor_data, validate_factor_data
from ..tools.ahp_tools import calculate_weights, calculate_max_eigenvalue
from ..tools.validation_tools import calculate_consistency_ratio, validate_consistency
from ..tools.viz_tools import plot_risk_map, plot_weight_distribution

logger = logging.getLogger(__name__)


# ========== 节点 1: 数据输入节点 ==========

def data_input_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    数据输入节点 - 加载和验证因子数据
    """
    logger.info("=== 节点: data_input ===")

    factor_names = [
        "地形高程", "不透水地表", "植被覆盖",
        "地形湿度指数", "人口密度", "道路密度"
    ]

    factors = []
    for name in factor_names:
        factor_data = load_factor_data(name)
        factors.append({
            "name": name,
            "data": factor_data,
            "normalized": False
        })

    # 验证数据
    validate_factor_data(factors)

    # 更新状态
    state["factors"] = factors
    state["factor_names"] = factor_names
    state["sample_count"] = 0
    state["all_matrices"] = []
    state["current_step"] = "data_input"
    state["should_continue"] = True

    # 添加消息
    state["messages"].append(AIMessage(
        content=f"✅ 数据加载完成。已加载 {len(factors)} 个评估因子:\n" +
                 "\n".join([f"  • {f['name']}" for f in factors])
    ))

    return state


# ========== 节点 2: AHP 打分节点 ==========

def ahp_scoring_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    AHP 打分节点 - 成对比较矩阵打分
    """
    logger.info("=== 节点: ahp_scoring ===")

    n = len(state["factor_names"])

    # 方法 1: 从配置文件加载预定义矩阵
    # 方法 2: 交互式打分 (使用 LLM 或用户输入)
    # 方法 3: 从已有样本中随机选择一个

    # 这里使用预定义矩阵示例
    if state["sample_count"] == 0:
        # 第一个样本 - 专家打分示例
        matrix = np.array([
            [1,     2,     3,     4,     5,     6],
            [1/2,   1,     2,     3,     4,     5],
            [1/3,   1/2,   1,     2,     3,     4],
            [1/4,   1/3,   1/2,   1,     2,     3],
            [1/5,   1/4,   1/3,   1/2,   1,     2],
            [1/6,   1/5,   1/4,   1/3,   1/2,   1],
        ])
    else:
        # 后续样本 - 基于第一个样本的轻微变化
        base_matrix = state["all_matrices"][0]
        noise = np.random.normal(0, 0.1, (n, n))
        matrix = base_matrix * (1 + noise)
        # 确保对角线为1
        np.fill_diagonal(matrix, 1)

    # 计算权重和一致性比率
    weights = calculate_weights(matrix)
    lambda_max = calculate_max_eigenvalue(matrix, weights)
    cr = calculate_consistency_ratio(matrix, lambda_max, n)

    state["score_matrix"] = matrix
    state["weights"] = weights
    state["consistency_ratio"] = cr
    state["current_step"] = "ahp_scoring"

    # 添加消息
    state["messages"].append(AIMessage(
        content=f"⚖️ AHP 打分完成\n" +
                 f"  • 一致性比率 (CR): {cr:.4f}\n" +
                 f"  • 状态: {'✅ 通过' if cr < 0.1 else '❌ 未通过'}\n" +
                 f"  • 当前样本数: {state['sample_count']}"
    ))

    return state


# ========== 节点 3: 一致性检验节点 ==========

def consistency_check_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    一致性检验节点 - 验证 CR < 0.1
    """
    logger.info("=== 节点: consistency_check ===")

    cr = state["consistency_ratio"]
    passed = cr < 0.1

    state["passed_consistency"] = passed
    state["current_step"] = "consistency_check"

    if passed:
        # 保存通过的样本
        state["all_matrices"].append(state["score_matrix"])
        state["sample_count"] += 1

        state["messages"].append(AIMessage(
            content=f"✅ 一致性检验通过 (CR = {cr:.4f} < 0.1)\n" +
                     f"  • 已收集样本数: {state['sample_count']}"
        ))
    else:
        state["messages"].append(AIMessage(
            content=f"❌ 一致性检验未通过 (CR = {cr:.4f} ≥ 0.1)\n" +
                     f"  • 请重新打分"
        ))

    return state


# ========== 节点 4: 样本量决策节点 (条件边) ==========

def check_sample_size_condition(state: RiskAssessmentState) -> str:
    """
    条件边函数 - 检查样本数是否 ≥ 20

    返回: "calculate_weights" 或 "ahp_scoring"
    """
    import math

    sample_count = state["sample_count"]

    if math.sqrt(sample_count) >= 20:
        return "calculate_weights"
    else:
        return "ahp_scoring"


# ========== 节点 5: 权重计算节点 ==========

def calculate_weights_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    权重计算节点 - 计算前20个有效样本的平均权重
    """
    logger.info("=== 节点: calculate_weights ===")

    import math

    if math.sqrt(state["sample_count"]) < 20:
        raise ValueError(f"样本数量不足: {state['sample_count']}, 需要 ≥ 20")

    # 取前20个样本
    matrices = state["all_matrices"][:20]

    # 计算每个矩阵的权重
    all_weights = []
    for matrix in matrices:
        weights = calculate_weights(matrix)
        all_weights.append(weights)

    # 计算平均权重
    final_weights = np.array(all_weights).mean(axis=0)

    state["final_weights"] = final_weights
    state["current_step"] = "calculate_weights"

    # 权重分布
    weight_text = "\n".join([
        f"  • {name}: {w:.4f}"
        for name, w in zip(state["factor_names"], final_weights)
    ])

    state["messages"].append(AIMessage(
        content=f"📈 权重计算完成\n" +
                 f"  • 样本数: {len(matrices)}\n" +
                 f"  • 平均权重:\n{weight_text}"
    ))

    return state


# ========== 节点 6: 可视化节点 ==========

def visualization_node(state: RiskAssessmentState) -> RiskAssessmentState:
    """
    可视化节点 - 生成风险评估地图和权重分布图
    """
    logger.info("=== 节点: visualization ===")

    output_dir = state.get("output_dir", "data/output")

    # 计算风险指数
    weights = state["final_weights"]
    factors = state["factors"]

    # 归一化因子数据
    normalized_factors = []
    for factor in factors:
        data = factor["data"]
        normalized = (data - data.min()) / (data.max() - data.min())
        normalized_factors.append(normalized)

    # 计算加权和
    risk_index = sum(w * f for w, f in zip(weights, normalized_factors))
    state["risk_index"] = risk_index

    # 生成图表
    plot_paths = []

    # 风险地图
    risk_map_path = f"{output_dir}/risk_map.png"
    plot_risk_map(risk_index, risk_map_path)
    plot_paths.append(risk_map_path)

    # 权重分布图
    weight_dist_path = f"{output_dir}/weight_distribution.png"
    weight_dict = dict(zip(state["factor_names"], weights))
    plot_weight_distribution(weight_dict, weight_dist_path)
    plot_paths.append(weight_dist_path)

    state["plot_paths"] = plot_paths
    state["current_step"] = "visualization"
    state["should_continue"] = False

    state["messages"].append(AIMessage(
        content=f"🎨 可视化完成\n" +
                 f"  • 风险地图: {risk_map_path}\n" +
                 f"  • 权重分布: {weight_dist_path}\n" +
                 f"\n✅ 风险评估流程完成!"
    ))

    return state
```

---

### 3. 条件边设计 (Edges)

**文件**: `src/graph/edges.py`

```python
from typing import Literal
from .state import RiskAssessmentState


def check_consistency_condition(state: RiskAssessmentState) -> Literal["check_sample_size", "ahp_scoring"]:
    """
    条件边 1: 检查一致性检验是否通过

    通过 -> 进入样本量检查
    未通过 -> 返回 AHP 打分
    """
    if state["passed_consistency"]:
        return "check_sample_size"
    else:
        return "ahp_scoring"


def check_sample_size_condition(state: RiskAssessmentState) -> Literal["calculate_weights", "ahp_scoring"]:
    """
    条件边 2: 检查样本根是否 ≥ 20

    通过 -> 计算最终权重
    未通过 -> 继续收集样本
    """
    import math

    if math.sqrt(state["sample_count"]) >= 20:
        return "calculate_weights"
    else:
        return "ahp_scoring"
```

---

### 4. LangGraph 构建

**文件**: `src/graph/graph.py`

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage

from .state import RiskAssessmentState
from .nodes import (
    data_input_node,
    ahp_scoring_node,
    consistency_check_node,
    calculate_weights_node,
    visualization_node
)
from .edges import check_consistency_condition, check_sample_size_condition


def create_risk_assessment_graph() -> StateGraph:
    """
    创建风险评估 LangGraph

    图结构:
        data_input -> ahp_scoring -> consistency_check
                                                |
                                    (未通过)   | (通过)
                                        +-------+-------+
                                        |               |
                                    ahp_scoring   check_sample_size
                                                    |
                                         (不足)    |      (充足)
                                            +------+------+
                                            |             |
                                        ahp_scoring   calculate_weights
                                                          |
                                                    visualization -> END
    """

    # 创建状态图
    workflow = StateGraph(RiskAssessmentState)

    # 添加节点
    workflow.add_node("data_input", data_input_node)
    workflow.add_node("ahp_scoring", ahp_scoring_node)
    workflow.add_node("consistency_check", consistency_check_node)
    workflow.add_node("check_sample_size", lambda state: state)  # 纯路由节点
    workflow.add_node("calculate_weights", calculate_weights_node)
    workflow.add_node("visualization", visualization_node)

    # 添加边
    workflow.set_entry_point("data_input")
    workflow.add_edge("data_input", "ahp_scoring")
    workflow.add_edge("ahp_scoring", "consistency_check")

    # 条件边 1: 一致性检验
    workflow.add_conditional_edges(
        "consistency_check",
        check_consistency_condition,
        {
            "check_sample_size": "check_sample_size",
            "ahp_scoring": "ahp_scoring"
        }
    )

    # 条件边 2: 样本量检查
    workflow.add_conditional_edges(
        "check_sample_size",
        check_sample_size_condition,
        {
            "calculate_weights": "calculate_weights",
            "ahp_scoring": "ahp_scoring"
        }
    )

    workflow.add_edge("calculate_weights", "visualization")
    workflow.add_edge("visualization", END)

    # 编译图 (带内存保存器，支持中断和恢复)
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app


def run_risk_assessment(
    factor_data_dir: str = "data/input",
    output_dir: str = "data/output",
    config: dict = None
) -> dict:
    """
    运行风险评估流程

    Args:
        factor_data_dir: 因子数据目录
        output_dir: 输出目录
        config: 线程配置 (用于 checkpointer)

    Returns:
        最终状态字典
    """
    app = create_risk_assessment_graph()

    # 初始状态
    initial_state: RiskAssessmentState = {
        "messages": [HumanMessage(content="开始风险评估流程")],
        "factors": [],
        "factor_names": [],
        "score_matrix": None,
        "all_matrices": [],
        "sample_count": 0,
        "weights": None,
        "consistency_ratio": None,
        "passed_consistency": False,
        "final_weights": None,
        "risk_index": None,
        "output_dir": output_dir,
        "plot_paths": [],
        "current_step": "",
        "error_message": None,
        "should_continue": True
    }

    # 运行图
    config = config or {"configurable": {"thread_id": "risk_assessment_001"}}
    result = app.invoke(initial_state, config)

    return result


def visualize_graph(output_path: str = "data/output/graph.png"):
    """
    可视化 LangGraph 结构 (调试用)
    """
    from IPython.display import Image, display
    app = create_risk_assessment_graph()

    try:
        # 获取图的 PNG
        png_data = app.get_graph().draw_mermaid_png()

        # 保存到文件
        with open(output_path, "wb") as f:
            f.write(png_data)

        print(f"✅ 图结构已保存到: {output_path}")
    except Exception as e:
        print(f"⚠️ 无法生成图可视化: {e}")
        print("请确保已安装: pip install pygraphviz")
```

---

## 5. 消息格式设计

**文件**: `src/models/messages.py`

```python
from langchain_core.messages import BaseMessage
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
import numpy as np


# ========== 自定义消息类型 ==========

class AHPScoringMessage(BaseMessage):
    """AHP 打分消息 - 携带打分矩阵"""
    type: str = "ahp_scoring"

    score_matrix: np.ndarray = Field(description="成对比较矩阵")
    factor_names: List[str] = Field(description="因子名称列表")


class ConsistencyCheckMessage(BaseMessage):
    """一致性检验消息 - 携带检验结果"""
    type: str = "consistency_check"

    consistency_ratio: float = Field(description="一致性比率 CR")
    passed: bool = Field(description="是否通过检验")
    threshold: float = Field(default=0.1, description="CR 阈值")


class SampleUpdateMessage(BaseMessage):
    """样本更新消息 - 报告当前样本收集状态"""
    type: str = "sample_update"

    sample_count: int = Field(description="当前有效样本数")
    target_count: int = Field(description="目标样本数")
    remaining: int = Field(description="还需收集样本数")


class WeightCalculationMessage(BaseMessage):
    """权重计算消息 - 携带计算出的权重"""
    type: str = "weight_calculation"

    weights: np.ndarray = Field(description="计算出的权重")
    weight_dict: Dict[str, float] = Field(description="因子名称到权重的映射")
    method: str = Field(default="eigenvalue", description="计算方法")


class VisualizationMessage(BaseMessage):
    """可视化消息 - 携带生成的图表路径"""
    type: str = "visualization"

    plot_paths: List[str] = Field(description="生成的图表路径列表")
    risk_index_path: str = Field(description="风险指数地图路径")
    weight_dist_path: str = Field(description="权重分布图路径")


# ========== 消息构建器 ==========

class MessageBuilder:
    """消息构建工具"""

    @staticmethod
    def build_scoring_message(matrix: np.ndarray, factor_names: List[str]) -> AHPScoringMessage:
        return AHPScoringMessage(
            content=f"已完成 AHP 成对比较打分，共 {len(factor_names)} 个因子",
            score_matrix=matrix,
            factor_names=factor_names
        )

    @staticmethod
    def build_consistency_message(
        cr: float,
        passed: bool,
        threshold: float = 0.1
    ) -> ConsistencyCheckMessage:
        status = "✅ 通过" if passed else "❌ 未通过"
        return ConsistencyCheckMessage(
            content=f"一致性检验{status}: CR = {cr:.4f} (阈值: {threshold})",
            consistency_ratio=cr,
            passed=passed,
            threshold=threshold
        )

    @staticmethod
    def build_sample_update(
        count: int,
        target: int = 20
    ) -> SampleUpdateMessage:
        remaining = max(0, target - count)
        return SampleUpdateMessage(
            content=f"样本收集进度: {count}/{target} (还需 {remaining} 个)",
            sample_count=count,
            target_count=target,
            remaining=remaining
        )

    @staticmethod
    def build_weight_message(
        weights: np.ndarray,
        factor_names: List[str]
    ) -> WeightCalculationMessage:
        weight_dict = dict(zip(factor_names, weights.tolist()))
        content = "权重计算完成:\n" + "\n".join([
            f"  • {name}: {w:.4f}"
            for name, w in weight_dict.items()
        ])

        return WeightCalculationMessage(
            content=content,
            weights=weights,
            weight_dict=weight_dict
        )

    @staticmethod
    def build_viz_message(
        risk_map_path: str,
        weight_dist_path: str
    ) -> VisualizationMessage:
        return VisualizationMessage(
            content=f"可视化完成\n  • 风险地图: {risk_map_path}\n  • 权重分布: {weight_dist_path}",
            plot_paths=[risk_map_path, weight_dist_path],
            risk_index_path=risk_map_path,
            weight_dist_path=weight_dist_path
        )
```

---

## 6. LangChain 工具设计

**文件**: `src/graph/tools/ahp_tools.py`

```python
from langchain_core.tools import tool
import numpy as np
from typing import List, Tuple


@tool
def calculate_ahp_weights(matrix: np.ndarray) -> np.ndarray:
    """
    使用特征值法计算 AHP 权重

    Args:
        matrix: 成对比较矩阵 (n x n)

    Returns:
        归一化的权重数组
    """
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues)
    principal_eigenvector = eigenvectors[:, max_idx].real
    weights = principal_eigenvector / principal_eigenvector.sum()
    return weights


@tool
def calculate_max_eigenvalue(matrix: np.ndarray, weights: np.ndarray) -> float:
    """
    计算最大特征值 λ_max

    Args:
        matrix: 成对比较矩阵
        weights: 权重向量

    Returns:
        最大特征值
    """
    n = len(matrix)
    weighted_sum = (matrix @ weights) / weights
    return weighted_sum.sum() / n


@tool
def check_consistency(matrix: np.ndarray, threshold: float = 0.1) -> Tuple[bool, float]:
    """
    检查矩阵的一致性

    Args:
        matrix: 成对比较矩阵
        threshold: CR 阈值 (默认 0.1)

    Returns:
        (是否通过, CR 值)
    """
    from ..core.consistency import calculate_consistency_ratio, calculate_weights, calculate_max_eigenvalue

    weights = calculate_weights(matrix)
    lambda_max = calculate_max_eigenvalue(matrix, weights)
    cr = calculate_consistency_ratio(matrix, lambda_max, len(matrix))

    return cr < threshold, cr


@tool
def validate_pairwise_matrix(matrix: np.ndarray) -> Tuple[bool, List[str]]:
    """
    验证成对比较矩阵的有效性

    Args:
        matrix: 待验证的矩阵

    Returns:
        (是否有效, 错误消息列表)
    """
    errors = []

    # 检查是否为方阵
    if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
        errors.append("矩阵必须是方阵")
        return False, errors

    n = matrix.shape[0]

    # 检查对角线是否为1
    if not np.allclose(np.diag(matrix), 1):
        errors.append("对角线元素必须为 1")

    # 检查是否所有值为正
    if not np.all(matrix > 0):
        errors.append("所有元素必须为正数")

    # 检查互反性质 a_ij = 1/a_ji
    for i in range(n):
        for j in range(i + 1, n):
            if not np.isclose(matrix[i, j], 1 / matrix[j, i], rtol=1e-5):
                errors.append(f"矩阵不满足互反性质: a[{i},{j}] ≠ 1/a[{j},{i}]")

    return len(errors) == 0, errors
```

**文件**: `src/graph/tools/data_tools.py`

```python
from langchain_core.tools import tool
import numpy as np
from pathlib import Path
from typing import Dict, Any, List


@tool
def load_raster_data(file_path: str) -> np.ndarray:
    """
    加载栅格数据 (GeoTIFF)

    Args:
        file_path: 文件路径

    Returns:
        栅格数据数组
    """
    import rasterio

    with rasterio.open(file_path) as src:
        data = src.read(1)
        # 处理 nodata 值
        if src.nodata is not None:
            data = np.where(data == src.nodata, np.nan, data)

    return data


@tool
def load_vector_data(file_path: str) -> Dict[str, Any]:
    """
    加载矢量数据 (Shapefile/GeoJSON)

    Args:
        file_path: 文件路径

    Returns:
        包含几何和属性数据的字典
    """
    import geopandas as gpd

    gdf = gpd.read_file(file_path)

    return {
        "geometry": gdf.geometry.tolist(),
        "crs": str(gdf.crs),
        "columns": gdf.columns.tolist(),
        "data": gdf.to_dict("records")
    }


@tool
def normalize_raster(data: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    归一化栅格数据到 [0, 1]

    Args:
        data: 输入数据
        method: 归一化方法 (minmax, zscore)

    Returns:
        归一化后的数据
    """
    if method == "minmax":
        valid_data = data[~np.isnan(data)]
        if len(valid_data) == 0:
            return data
        min_val, max_val = valid_data.min(), valid_data.max()
        if max_val == min_val:
            return np.zeros_like(data)
        return (data - min_val) / (max_val - min_val)

    elif method == "zscore":
        valid_data = data[~np.isnan(data)]
        if len(valid_data) == 0:
            return data
        mean, std = valid_data.mean(), valid_data.std()
        if std == 0:
            return np.zeros_like(data)
        return (data - mean) / std

    else:
        raise ValueError(f"未知的归一化方法: {method}")


@tool
def calculate_risk_index(
    factor_data: List[np.ndarray],
    weights: np.ndarray
) -> np.ndarray:
    """
    计算加权风险指数

    Args:
        factor_data: 因子数据列表 (已归一化)
        weights: 对应的权重

    Returns:
        风险指数数组
    """
    if len(factor_data) != len(weights):
        raise ValueError("因子数量与权重数量不匹配")

    # 确保权重和为1
    weights = weights / weights.sum()

    # 计算加权和
    risk_index = sum(w * f for w, f in zip(weights, factor_data))

    return risk_index
```

**文件**: `src/graph/tools/viz_tools.py`

```python
from langchain_core.tools import tool
import numpy as np
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


@tool
def plot_risk_map(
    risk_index: np.ndarray,
    output_path: str,
    title: str = "风险评估图"
) -> str:
    """
    生成风险评估地图

    Args:
        risk_index: 风险指数数组
        output_path: 输出文件路径
        title: 地图标题

    Returns:
        生成的文件路径
    """
    # 创建输出目录
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 10))

    # 风险等级颜色
    colors = ['#00ff00', '#ffff00', '#ff9900', '#ff0000', '#990000']
    cmap = ListedColormap(colors)

    im = ax.imshow(risk_index, cmap=cmap, vmin=0, vmax=1)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('风险指数', fontsize=12)

    ax.set_title(title, fontsize=16, fontproperties='SimHei')
    ax.axis('off')

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return output_path


@tool
def plot_weight_distribution(
    weight_dict: Dict[str, float],
    output_path: str
) -> str:
    """
    绘制因子权重分布图

    Args:
        weight_dict: 因子名到权重的映射
        output_path: 输出文件路径

    Returns:
        生成的文件路径
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 按权重排序
    sorted_items = sorted(weight_dict.items(), key=lambda x: x[1])
    factors = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    plt.figure(figsize=(10, 6))
    bars = plt.barh(factors, values, color='steelblue')

    # 添加数值标签
    for bar, value in zip(bars, values):
        plt.text(value, bar.get_y() + bar.get_height()/2,
                f'{value:.4f}', va='center', fontsize=10)

    plt.xlabel('权重', fontsize=12)
    plt.title('各因子权重分布', fontsize=14)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path
```

---

## 7. LangChain Agent 定义 (可选)

**文件**: `src/agents/risk_agent.py`

```python
from langchain.agents import AgentExecutor, create_tool_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.tools import StructuredTool

from ..graph.tools.ahp_tools import calculate_ahp_weights, check_consistency
from ..graph.tools.data_tools import load_raster_data, normalize_raster, calculate_risk_index
from ..graph.tools.viz_tools import plot_risk_map, plot_weight_distribution


def create_risk_assessment_agent(
    model_name: str = "gpt-4",
    temperature: float = 0,
    api_key: str = None
) -> AgentExecutor:
    """
    创建风险评估智能体

    Args:
        model_name: LLM 模型名称
        temperature: 温度参数
        api_key: OpenAI API 密钥

    Returns:
        AgentExecutor 实例
    """
    # 创建 LLM
    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key
    )

    # 定义工具列表
    tools = [
        calculate_ahp_weights,
        check_consistency,
        load_raster_data,
        normalize_raster,
        calculate_risk_index,
        plot_risk_map,
        plot_weight_distribution
    ]

    # 创建提示模板
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个专业的风险评估智能体，使用 AHP (层次分析法) 进行风险评估。

你的任务是:
1. 加载和预处理因子数据
2. 进行 AHP 成对比较打分
3. 检验打分的一致性 (CR < 0.1)
4. 收集足够的有效样本 (≥ 20 个)
5. 计算最终权重并生成风险评估地图

可用工具:
- calculate_ahp_weights: 计算权重
- check_consistency: 检验一致性
- load_raster_data: 加载栅格数据
- normalize_raster: 归一化数据
- calculate_risk_index: 计算风险指数
- plot_risk_map: 生成风险地图
- plot_weight_distribution: 生成权重分布图

请按步骤执行，确保每一步都完成后再进行下一步。"""),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ])

    # 创建智能体
    agent = create_tool_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    return executor


async def run_agent_with_human_feedback(
    executor: AgentExecutor,
    initial_query: str
) -> str:
    """
    运行带人工反馈的智能体

    Args:
        executor: AgentExecutor 实例
        initial_query: 初始查询

    Returns:
        最终结果
    """
    result = await executor.ainvoke({"input": initial_query})

    # 如果一致性检验未通过，请求人工重新打分
    while "一致性检验未通过" in result.get("output", ""):
        user_input = input("请重新输入成对比较矩阵 (JSON 格式): ")
        result = await executor.ainvoke({"input": user_input})

    return result["output"]
```

---

## 实施步骤

### 步骤 1: 项目结构搭建
**预期交付**: 完整的 LangChain + LangGraph 项目脚手架

**操作**:
- 创建目录结构
- 初始化 `pyproject.toml`
- 创建 `requirements.txt`

**依赖包**:
```
# LangChain 生态
langchain>=0.1.0
langchain-core>=0.1.0
langchain-openai>=0.0.5
langgraph>=0.0.20

# 科学计算
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0

# 地理空间
rasterio>=1.3.0
geopandas>=0.13.0
shapely>=2.0.0

# 可视化
matplotlib>=3.7.0
folium>=0.14.0

# CLI
typer>=0.9.0
rich>=13.0.0

# 数据验证
pydantic>=2.0.0

# 测试
pytest>=7.4.0
pytest-asyncio>=0.21.0
pytest-cov>=4.1.0

# 开发工具
python-dotenv>=1.0.0
```

---

### 步骤 2: 实现状态定义
**文件**: `src/graph/state.py`

---

### 步骤 3: 实现核心工具
**文件**: `src/graph/tools/ahp_tools.py`, `data_tools.py`, `viz_tools.py`

---

### 步骤 4: 实现节点函数
**文件**: `src/graph/nodes.py`

---

### 步骤 5: 构建 LangGraph
**文件**: `src/graph/graph.py`

---

### 步骤 6: CLI 入口
**文件**: `src/main.py`

```python
import typer
from rich.console import Console
from rich.progress import track
from pathlib import Path

from .graph import create_risk_assessment_graph, run_risk_assessment

app = typer.Typer()
console = Console()


@app.command()
def run(
    data_dir: str = typer.Option("data/input", help="因子数据目录"),
    output_dir: str = typer.Option("data/output", help="输出目录"),
    visualize: bool = typer.Option(True, help="生成可视化图表"),
    thread_id: str = typer.Option("risk_001", help="线程 ID (用于恢复)")
):
    """运行风险评估流程"""
    console.print("[bold blue]🚀 启动风险评估智能体...[/bold blue]")

    with console.status("[bold green]正在运行 LangGraph...[/bold green]"):
        result = run_risk_assessment(
            factor_data_dir=data_dir,
            output_dir=output_dir,
            config={"configurable": {"thread_id": thread_id}}
        )

    # 打印消息历史
    for msg in result["messages"]:
        if hasattr(msg, 'content'):
            console.print(msg.content)

    console.print(f"[bold green]✅ 完成! 结果保存在: {output_dir}[/bold green]")


@app.command()
def graph_viz(
    output: str = typer.Option("data/output/graph.png", help="输出路径")
):
    """可视化 LangGraph 结构"""
    from .graph import visualize_graph

    console.print("[bold blue]📊 生成图结构可视化...[/bold blue]")
    visualize_graph(output)
    console.print(f"[bold green]✅ 图结构已保存到: {output}[/bold green]")


@app.command()
def interactive():
    """交互式 AHP 打分模式"""
    console.print("[bold yellow]⚖️ 交互式 AHP 打分模式[/bold yellow]")
    console.print("此功能需要配置 LLM API")
    # TODO: 实现 LLM 驱动的交互式打分


if __name__ == "__main__":
    app()
```

---

### 步骤 7: 测试
**文件**: `tests/`

```python
# test_graph.py
import pytest
from src.graph import create_risk_assessment_graph, run_risk_assessment


def test_graph_creation():
    """测试图创建"""
    app = create_risk_assessment_graph()
    assert app is not None


def test_state_flow():
    """测试状态流转"""
    result = run_risk_assessment(
        factor_data_dir="tests/fixtures",
        output_dir="tests/output"
    )

    assert result["final_weights"] is not None
    assert len(result["plot_paths"]) > 0
```

---

## 关键文件

| 文件 | 操作 | 描述 |
|------|-----------|-------------|
| `src/graph/state.py` | 创建 | LangGraph 状态定义 |
| `src/graph/nodes.py` | 创建 | 所有节点函数实现 |
| `src/graph/edges.py` | 创建 | 条件边函数 |
| `src/graph/graph.py` | 创建 | LangGraph 构建和编译 |
| `src/graph/tools/ahp_tools.py` | 创建 | AHP 计算 LangChain 工具 |
| `src/graph/tools/data_tools.py` | 创建 | 数据处理 LangChain 工具 |
| `src/graph/tools/viz_tools.py` | 创建 | 可视化 LangChain 工具 |
| `src/models/messages.py` | 创建 | 自定义消息格式 |
| `src/agents/risk_agent.py` | 创建 | LangChain Agent 定义 |
| `src/core/ahp.py` | 创建 | AHP 核心算法 |
| `src/core/consistency.py` | 创建 | 一致性比率计算 |
| `requirements.txt` | 创建 | 依赖包列表 |
| `tests/test_graph.py` | 创建 | 图流程测试 |

---

## LangGraph 图设计总结

### 图结构

```
                    ┌─────────────────┐
                    │   data_input    │
                    │   (数据输入)     │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │  ahp_scoring    │◄──────┐
                    │   (AHP打分)      │       │
                    └────────┬────────┘       │
                             │                │
                             ▼                │
              ┌────────────────────────┐      │
              │  consistency_check     │      │
              │   (一致性检验 CR<0.1)   │      │
              └────────┬───────────────┘      │
                       │                       │
            ┌──────────┴──────────┐           │
            │                      │           │
       ✅通过│                      │❌未通过    │
            ▼                      └───────────┘
┌─────────────────────┐
│ check_sample_size   │◄─────┐
│ (√样本数 ≥ 20?)     │      │
└──────────┬──────────┘      │
           │                 │
    ┌──────┴──────┐          │
    │             │          │
 ✅充足│           │❌不足      │
    │             └──────────┘
    ▼
┌─────────────────────┐
│ calculate_weights   │
│ (计算20样本平均权重) │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   visualization     │
│   (生成风险地图)     │
└──────────┬──────────┘
           │
           ▼
         END
```

### 消息流

```
HumanMessage("开始风险评估")
    ↓
AIMessage("✅ 数据加载完成...")
    ↓
AIMessage("⚖️ AHP 打分完成... CR = 0.0456")
    ↓
AIMessage("✅ 一致性检验通过... 已收集样本: 1")
    ↓
AIMessage("⚖️ AHP 打分完成... CR = 0.0523")  [循环继续...]
    ↓
AIMessage("✅ 一致性检验通过... 已收集样本: 20")
    ↓
AIMessage("📈 权重计算完成... 平均权重: ...")
    ↓
AIMessage("🎨 可视化完成... 风险地图: ...")
```

---

## 风险与缓解措施

| 风险 | 缓解措施 |
|------|------------|
| **LangGraph 版本兼容** | LangGraph 快速迭代，API 可能变化 | → 固定版本号；使用稳定 API |
| **LLM API 成本** | 交互式打分需要调用 LLM | → 本地模型备选；缓存打分模板 |
| **状态序列化** | NumPy 数组无法直接 JSON 序列化 | → 自定义 checkpointer |
| **图调试困难** | 条件边逻辑复杂 | → 详细日志；可视化图结构 |
| **内存消耗** | 长循环可能积累大量消息 | → 限制消息历史；分片保存 |

---

## 下一步

计划已保存。您可以：
- **修改计划**: 告诉我需要调整什么
- **执行计划**: 在新会话中运行

```
/everything-claude-code:multi-execute .claude/plan/risk-agent-ahp-system-v2.md
```
