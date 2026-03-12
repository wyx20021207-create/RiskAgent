# 实施计划：Risk Agent AHP 风险评估系统

## 任务类型
- [x] 后端 (Python 科学计算/数据处理)
- [ ] 前端 (CLI + 可选可视化界面)
- [x] 全栈 (后端核心 + 可视化输出)

---

## 需求分析

基于 `src/read.md`，系统实现基于 **AHP (层次分析法)** 的风险评估工作流：

### 输入因子
| 类别 | 因子 |
|----------|---------|
| **孕灾环境** | 地形高程、不透水地表、植被覆盖、地形湿度指数 (TWI) |
| **脆弱性** | 人口密度、道路密度 |

### 核心工作流
1. **数据输入** → 多因子风险评估数据
2. **AHP 打分** → 成对比较矩阵打分
3. **一致性检验** → CR (一本根 致性比率) < 0.1 验证
4. **样本量检验** → 验证样≥ 20
5. **权重计算** → 20 个有效样本的平均值
6. **可视化** → 风险评估地图/图表

---

## 技术方案

### 架构概览

```
risk-agent/
├── src/
│   ├── core/
│   │   ├── ahp.py              # AHP 算法实现
│   │   ├── consistency.py      # 一致性比率计算
│   │   └── weight_calculator.py # 权重聚合
│   ├── data/
│   │   ├── loader.py           # 多源数据加载
│   │   ├── processor.py        # 数据预处理/归一化
│   │   └── validator.py        # 输入验证
│   ├── visualization/
│   │   ├── plotter.py          # Matplotlib/Plotly 可视化
│   │   └── exporter.py         # 导出 PDF/PNG/GeoTIFF
│   ├── models/
│   │   └── factors.py          # 因子数据模型
│   └── main.py                 # CLI 入口
├── tests/
├── data/
│   ├── input/                  # 示例输入数据
│   └── output/                 # 生成输出
├── requirements.txt
└── pyproject.toml
```

### 技术栈

| 组件 | 技术 | 理由 |
|-----------|-----------|-----------|
| **语言** | Python 3.10+ | 科学计算生态系统 |
| **数值计算** | NumPy | AHP 矩阵运算 |
| **数据分析** | Pandas | 数据处理 |
| **可视化** | Matplotlib + Plotly | 静态/交互式图表 |
| **地理空间** | Rasterio + GeoPandas | 处理 DEM/NDVI/土地利用数据 |
| **CLI** | Click 或 Typer | 友好的命令行界面 |
| **测试** | pytest | 单元/集成测试 |
| **类型检查** | mypy | 类型安全 |

---

## 实施步骤

### 步骤 1: 项目结构搭建
**预期交付**: 完整的项目脚手架

**操作**:
- 创建目录结构
- 初始化 `pyproject.toml` 项目元数据
- 创建 `requirements.txt` 依赖列表
- 配置 pytest
- 添加 Python `.gitignore`
- 编写 README.md 使用说明

**依赖包**:
```
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
plotly>=5.14.0
rasterio>=1.3.0
geopandas>=0.13.0
click>=8.1.0
pydantic>=2.0.0
pytest>=7.4.0
pytest-cov>=4.1.0
mypy>=1.5.0
```

---

### 步骤 2: 数据模型与验证
**预期交付**: Pydantic 因子模型和输入验证

**文件**: `src/models/factors.py`

**伪代码**:
```python
from pydantic import BaseModel, Field, validator
from enum import Enum
from typing import List, Dict, Optional
import numpy as np

class FactorType(str, Enum):
    TERRAIN_ELEVATION = "terrain_elevation"      # 地形高程
    IMPERVIOUS_SURFACE = "impervious_surface"    # 不透水地表
    VEGETATION_COVER = "vegetation_cover"        # 植被覆盖
    TWI = "twi"                                  # 地形湿度指数
    POPULATION_DENSITY = "population_density"    # 人口密度
    ROAD_DENSITY = "road_density"                # 道路密度

class FactorCategory(str, Enum):
    DISASTER_ENVIRONMENT = "disaster_environment"  # 孕灾环境
    VULNERABILITY = "vulnerability"                # 脆弱性

class Factor(BaseModel):
    """评估因子模型"""
    name: str
    type: FactorType
    category: FactorCategory
    weight: Optional[float] = None
    data: np.ndarray  # 栅格或矢量数据
    metadata: Dict = {}

class AHPScoreMatrix(BaseModel):
    """AHP 打分矩阵"""
    matrix: np.ndarray  # n x n 比较矩阵
    factors: List[Factor]

    @validator('matrix')
    def validate_matrix(cls, v):
        n = len(v)
        assert v.shape == (n, n), "矩阵必须是方阵"
        assert np.allclose(v.diagonal(), 1), "对角线必须为 1"
        assert np.all(v > 0), "所有值必须为正"
        # 检查互反性质: a_ij = 1/a_ji
        return v

class Sample(BaseModel):
    """样本模型"""
    id: str
    score_matrix: AHPScoreMatrix
    consistency_ratio: float
    weights: np.ndarray
    passed: bool
```

---

### 步骤 3: AHP 核心算法
**预期交付**: 完整的 AHP 权重计算实现

**文件**: `src/core/ahp.py`

**关键函数**:
```python
def calculate_weights(matrix: np.ndarray) -> np.ndarray:
    """
    使用特征值法计算权重 (Saaty 方法)

    算法:
    1. 计算特征值和特征向量
    2. 找到主特征向量 (最大特征值对应)
    3. 归一化特征向量得到权重

    返回: 归一化权重数组
    """
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    max_idx = np.argmax(eigenvalues)
    principal_eigenvector = eigenvectors[:, max_idx].real
    weights = principal_eigenvector / principal_eigenvector.sum()
    return weights

def calculate_max_eigenvalue(matrix: np.ndarray, weights: np.ndarray) -> float:
    """
    计算最大特征值 (lambda_max)
    λ_max = sum(A * w) / w
    """
    n = len(matrix)
    weighted_sum = (matrix @ weights) / weights
    return weighted_sum.sum() / n
```

---

### 步骤 4: 一致性检验
**预期交付**: 一致性比率 (CR) 计算与验证

**文件**: `src/core/consistency.py`

**伪代码**:
```python
# 随机指数 (RI) 值，来自 Saaty (1980)
RANDOM_INDEX = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49
}

def calculate_consistency_ratio(matrix: np.ndarray, lambda_max: float) -> float:
    """
    计算一致性比率 (CR)

    CR = CI / RI
    CI = (λ_max - n) / (n - 1)

    可接受标准: CR < 0.1
    """
    n = len(matrix)
    ci = (lambda_max - n) / (n - 1)  # 一致性指标
    ri = RANDOM_INDEX.get(n, 1.49)     # 随机指数
    cr = ci / ri                        # 一致性比率
    return cr

def validate_consistency(matrix: np.ndarray, threshold: float = 0.1) -> bool:
    """验证矩阵是否通过一致性检验"""
    weights = calculate_weights(matrix)
    lambda_max = calculate_max_eigenvalue(matrix, weights)
    cr = calculate_consistency_ratio(matrix, lambda_max)
    return cr < threshold
```

---

### 步骤 5: 样本收集与权重聚合
**预期交付**: 基于阈值的样本收集和权重聚合

**文件**: `src/core/weight_calculator.py`

**伪代码**:
```python
from dataclasses import dataclass, field
from typing import List
import math

@dataclass
class WeightCalculator:
    """权重计算器"""
    target_sample_size: int = 20
    consistency_threshold: float = 0.1
    samples: List[Sample] = field(default_factory=list)

    def add_sample(self, matrix: np.ndarray) -> bool:
        """
        添加样本，如果通过一致性检验

        返回: 是否添加成功
        """
        if not validate_consistency(matrix, self.consistency_threshold):
            return False

        weights = calculate_weights(matrix)
        lambda_max = calculate_max_eigenvalue(matrix, weights)
        cr = calculate_consistency_ratio(matrix, lambda_max)

        sample = Sample(
            id=f"sample_{len(self.samples) + 1}",
            score_matrix=AHPScoreMatrix(matrix=matrix),
            consistency_ratio=cr,
            weights=weights,
            passed=True
        )
        self.samples.append(sample)
        return True

    def is_sample_size_sufficient(self) -> bool:
        """检查样本根是否 ≥ 20"""
        return math.sqrt(len(self.samples)) >= 20

    def calculate_final_weights(self) -> np.ndarray:
        """
        计算所有有效样本的平均权重

        要求: 至少 20 个有效样本
        """
        if not self.is_sample_size_sufficient():
            raise ValueError(
                f"样本数量不足: {len(self.samples)}. "
                f"至少需要 20 个样本。"
            )

        # 取前 20 个样本并平均其权重
        weights_array = np.array([s.weights for s in self.samples[:20]])
        return weights_array.mean(axis=0)
```

---

### 步骤 6: 数据加载与处理
**预期交付**: 多源数据加载与预处理

**文件**: `src/data/loader.py`, `src/data/processor.py`

**伪代码**:
```python
# loader.py
import rasterio
import geopandas as gpd
import pandas as pd
from pathlib import Path

class DataLoader:
    """从多种来源加载数据"""

    def load_raster(self, path: Path) -> np.ndarray:
        """加载 GeoTIFF/DEM 数据"""
        with rasterio.open(path) as src:
            return src.read(1)

    def load_vector(self, path: Path) -> gpd.GeoDataFrame:
        """加载 shapefile/GeoJSON"""
        return gpd.read_file(path)

    def load_csv(self, path: Path) -> pd.DataFrame:
        """加载统计数据 (人口、道路密度)"""
        return pd.read_csv(path)

# processor.py
class DataProcessor:
    """数据预处理和归一化"""

    def normalize(self, data: np.ndarray, method: str = "minmax") -> np.ndarray:
        """
        将数据归一化到 [0, 1] 范围

        方法: minmax, zscore, robust
        """
        if method == "minmax":
            return (data - data.min()) / (data.max() - data.min())
        elif method == "zscore":
            return (data - data.mean()) / data.std()
        # ... 更多方法

    def resample_to_match(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """重采样源数据以匹配目标分辨率/范围"""
        from scipy.ndimage import zoom
        scale_factor = target.shape[0] / source.shape[0]
        return zoom(source, scale_factor, order=1)
```

---

### 步骤 7: 风险指数计算
**预期交付**: 加权风险指数计算

**文件**: `src/core/risk_calculator.py`

**伪代码**:
```python
class RiskCalculator:
    """从加权因子计算综合风险指数"""

    def __init__(self, weights: Dict[FactorType, float]):
        self.weights = weights

    def calculate_risk_index(
        self,
        factors: List[Factor]
    ) -> np.ndarray:
        """
        计算所有归一化因子的加权和

        风险指数 = Σ(权重_i × 归一化因子_i)
        """
        result = np.zeros_like(factors[0].data)
        total_weight = 0

        for factor in factors:
            weight = self.weights.get(factor.type, 0)
            normalized_data = self._normalize(factor.data)
            result += weight * normalized_data
            total_weight += weight

        return result / total_weight if total_weight > 0 else result

    def classify_risk_level(
        self,
        risk_index: np.ndarray,
        bins: List[float] = [0.3, 0.5, 0.7, 0.85]
    ) -> np.ndarray:
        """
        将风险分类为等级: 极低、低、中、高、极高
        """
        return np.digitize(risk_index, bins)
```

---

### 步骤 8: 可视化模块
**预期交付**: 静态和交互式可视化

**文件**: `src/visualization/plotter.py`

**伪代码**:
```python
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap

class RiskMapPlotter:
    """生成风险评估地图"""

    # 风险等级颜色
    RISK_COLORS = [
        '#00ff00',  # 极低 - 绿色
        '#ffff00',  # 低 - 黄色
        '#ff9900',  # 中 - 橙色
        '#ff0000',  # 高 - 红色
        '#990000'   # 极高 - 深红色
    ]

    def plot_static_map(
        self,
        risk_index: np.ndarray,
        output_path: Path,
        title: str = "风险评估图"
    ):
        """使用 matplotlib 创建静态地图"""
        fig, ax = plt.subplots(figsize=(12, 10))

        im = ax.imshow(
            risk_index,
            cmap=ListedColormap(self.RISK_COLORS),
            vmin=0, vmax=1
        )

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('风险指数')
        ax.set_title(title, fontsize=16, fontproperties='SimHei')
        ax.axis('off')

        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_interactive_map(
        self,
        risk_index: np.ndarray,
        output_path: Path
    ):
        """使用 plotly 创建交互式地图"""
        fig = go.Figure(data=go.Heatmap(
            z=risk_index,
            colorscale=self.RISK_COLORS,
            colorbar=dict(title="风险指数")
        ))

        fig.update_layout(
            title="风险评估图 (交互式)",
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False)
        )

        fig.write_html(output_path)

    def plot_weight_distribution(
        self,
        weights: Dict[str, float],
        output_path: Path
    ):
        """绘制因子权重的水平条形图"""
        factors = list(weights.keys())
        values = list(weights.values())

        plt.figure(figsize=(10, 6))
        plt.barh(factors, values, color='steelblue')
        plt.xlabel('权重', fontsize=12, fontproperties='SimHei')
        plt.title('各因子权重分布', fontsize=14, fontproperties='SimHei')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
```

---

### 步骤 9: CLI 命令行界面
**预期交付**: 友好的命令行界面

**文件**: `src/main.py`

**伪代码**:
```python
import click
from pathlib import Path

@click.group()
def cli():
    """Risk Agent - AHP 风险评估智能体"""
    pass

@cli.command()
@click.option('--config', '-c', type=click.Path(), required=True,
              help='配置文件路径 (YAML/JSON)')
@click.option('--output', '-o', type=click.Path(), default='data/output',
              help='输出目录')
def run(config: str, output: str):
    """运行风险评估流程"""
    click.echo("🚀 启动风险评估智能体...")

    # 加载配置
    cfg = load_config(config)

    # 加载数据
    click.echo("📊 加载数据...")
    factors = load_factors(cfg.factors)

    # AHP 打分 (交互式或从文件)
    click.echo("⚖️ AHP 打分...")
    samples = collect_ahp_samples(factors, cfg.sample_size)

    # 计算权重
    click.echo("📈 计算权重...")
    calculator = WeightCalculator()
    for sample in samples:
        calculator.add_sample(sample)

    weights = calculator.calculate_final_weights()

    # 计算风险指数
    click.echo("🔍 计算风险指数...")
    risk_index = calculate_risk_index(factors, weights)

    # 可视化
    click.echo("🎨 生成可视化...")
    plotter = RiskMapPlotter()
    plotter.plot_static_map(risk_index, Path(output) / 'risk_map.png')
    plotter.plot_weight_distribution(weights, Path(output) / 'weights.png')

    click.echo(f"✅ 完成! 结果保存在: {output}")

@cli.command()
@click.argument('factors', nargs=-1, required=True)
def ahp_interactive(factors: tuple):
    """交互式 AHP 打分"""
    # 交互式成对比较
    pass

if __name__ == '__main__':
    cli()
```

---

### 步骤 10: 测试
**预期交付**: 覆盖率 80%+ 的综合测试套件

**文件**: `tests/`

**测试结构**:
```
tests/
├── test_ahp.py              # AHP 计算测试
├── test_consistency.py      # 一致性检验测试
├── test_weight_calculator.py # 权重聚合测试
├── test_data_loader.py      # 数据加载测试
├── test_risk_calculator.py  # 风险指数计算测试
├── test_visualization.py    # 绘图测试
└── fixtures/
    ├── sample_matrices.npy  # 测试 AHP 矩阵
    └── sample_risk_data.tif # 测试栅格数据
```

**关键测试用例**:
```python
# test_ahp.py
def test_weight_calculation_consistent_matrix():
    """测试完全一致矩阵的权重计算"""
    matrix = np.array([
        [1, 2, 4],
        [1/2, 1, 2],
        [1/4, 1/2, 1]
    ])
    weights = calculate_weights(matrix)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] > weights[1] > weights[2]

def test_consistency_ratio():
    """测试 CR 计算"""
    # 已知案例: 应通过一致性检验
    matrix = np.array([
        [1, 2, 4],
        [1/2, 1, 2],
        [1/4, 1/2, 1]
    ])
    cr = calculate_consistency_ratio(matrix, 3.0)
    assert cr < 0.1

# test_weight_calculator.py
def test_sample_size_threshold():
    """测试样本量 >= 20 的要求"""
    calculator = WeightCalculator(target_sample_size=20)
    for _ in range(20):
        calculator.add_sample(generate_valid_matrix())
    assert calculator.is_sample_size_sufficient()

def test_weight_aggregation():
    """测试从样本聚合最终权重"""
    calculator = WeightCalculator(target_sample_size=20)
    for _ in range(20):
        calculator.add_sample(generate_valid_matrix())
    weights = calculator.calculate_final_weights()
    assert len(weights) == 6  # 6 个因子
    assert np.isclose(weights.sum(), 1.0)
```

---

## 关键文件

| 文件 | 操作 | 描述 |
|------|-----------|-------------|
| `src/models/factors.py` | 创建 | 因子、矩阵、样本的 Pydantic 模型 |
| `src/core/ahp.py` | 创建 | AHP 权重计算 (特征值法) |
| `src/core/consistency.py` | 创建 | 一致性比率 (CR) 计算和验证 |
| `src/core/weight_calculator.py` | 创建 | 样本收集和权重聚合 |
| `src/core/risk_calculator.py` | 创建 | 加权风险指数计算 |
| `src/data/loader.py` | 创建 | 加载栅格/矢量/CSV 数据 |
| `src/data/processor.py` | 创建 | 数据归一化和预处理 |
| `src/visualization/plotter.py` | 创建 | Matplotlib/Plotly 可视化 |
| `src/main.py` | 创建 | Click 命令行界面 |
| `pyproject.toml` | 创建 | 项目元数据和依赖 |
| `requirements.txt` | 创建 | Python 依赖包 |
| `tests/test_ahp.py` | 创建 | AHP 算法测试 |
| `tests/test_consistency.py` | 创建 | 一致性检验测试 |
| `tests/test_weight_calculator.py` | 创建 | 权重聚合测试 |

---

## 风险与缓解措施

| 风险 | 缓解措施 |
|------|------------|
| **AHP 矩阵一致性** | 用户可能提供不一致的成对比较 | → 实时一致性反馈；CR ≥ 0.1 时建议调整 |
| **样本量要求** | 需要 20+ 样本，收集耗时 | → 提供批量导入文件；可选自动生成小幅随机化样本 |
| **数据格式兼容性** | 各种 GIS 格式可能有问题 | → 使用 GDAL/rasterio 广泛支持；早期验证输入 |
| **内存使用** | 大栅格 (DEM, NDVI) 可能占用大量内存 | → 实现分块处理；添加内存限制检查 |
| **可视化性能** | 大数据集渲染慢 | → 预览使用降采样；提供分辨率选项 |
| **中文字体支持** | Matplotlib 可能不显示中文 | → 打包字体或配置字体路径；回退英文标签 |
| **数值稳定性** | 病态矩阵特征值计算可能失败 | → 添加输入验证；使用稳健数值方法 |

---

## 下一步

计划已保存。您可以：
- **修改计划**: 告诉我需要调整什么
- **执行计划**: 在新会话中运行

```
/everything-claude-code:multi-execute .claude/plan/risk-agent-ahp-system.md
```
