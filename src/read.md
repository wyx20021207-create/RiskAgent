# Risk智能体风险评估流程图

## 流程图

```mermaid
flowchart TD
    %% 样式定义
    classDef dottedBox fill:#fff,stroke:#333,stroke-width:2px,stroke-dasharray: 5 5,color:#000;
    classDef solidBox fill:#e8f4fc,stroke:#2196F3,stroke-width:2px,color:#000;
    classDef diamondBox fill:#fff8e1,stroke:#FFA000,stroke-width:2px,stroke-dasharray: 3 3,color:#000;
    classDef startEnd fill:#f3e5f5,stroke:#9C27B0,stroke-width:2px,stroke-dasharray: 4 4,color:#000;
    classDef factorBox fill:#e3f2fd,stroke:#1976D2,stroke-width:1px,stroke-dasharray: 2 2,color:#000;

    %% 主流程
    Start(["📊 输入: 多判因/孕灾环境"]):::startEnd

    Start -->|"数据输入"| AHP["⚖️ AHP打分"]:::solidBox

    AHP -->|"权重分配"| CHECK["✓ 一致性检验"]:::dottedBox

    CHECK -->|"验证结果"| DECISION{"🔍 判断样根是否 ≥ 20?"}:::diamondBox

    DECISION -->|✅ 通过| CALC["📈 计算权重<br/>(取20个样本的平均值)"]:::dottedBox
    DECISION -->|❌ 不通过| AHP

    CALC -->|"权重确定"| PLOT["🎨 绘图"]:::solidBox
    PLOT -->|"输出结果"| End(["📋 结束"]):::startEnd

    %% 右侧因素说明框
    subgraph FACTORS ["  📋 评估因素说明  "]
        direction TB

        ENV["🌍 孕灾环境"]:::factorBox
        VUL["👥 脆弱性"]:::factorBox

        ENV -.-> ENV1["• 地形高程"]:::factorBox
        ENV -.-> ENV2["• 不透水地表"]:::factorBox
        ENV -.-> ENV3["• 植被覆盖"]:::factorBox
        ENV -.-> ENV4["• 地形湿度指数"]:::factorBox

        VUL -.-> VUL1["• 人口密度"]:::factorBox
        VUL -.-> VUL2["• 道路密度"]:::factorBox
    end

    %% 连接因素到主流程
    Start -.->|"包含"| FACTORS

    %% 图例
    subgraph LEGEND ["  📖 图例  "]
        L1["═══ 实线: 主流程"]:::solidBox
        L2["┄┄┄ 虚线: 辅助说明"]:::dottedBox
        L3["◆ 决策点"]:::diamondBox
    end
```

---

## 📐 流程图样式说明

| 样式类型 | 用途 | 线条样式 |
|---------|------|---------|
| **实线框** | 核心处理步骤 | 实线边框 |
| **虚线框** | 验证/计算步骤 | 虚线边框 (5px间隔) |
| **菱形框** | 决策判断点 | 虚线边框 (3px间隔) |
| **起止框** | 开始/结束 | 虚线边框 (4px间隔) |
| **因素框** | 输入因素说明 | 细虚线边框 (2px间隔) |

---

## 📋 评估因素详细说明

### 🌍 孕灾环境因素

| 因素 | 说明 | 数据来源 |
|------|------|---------|
| 地形高程 | 地势高低对灾害影响 | DEM数字高程模型 |
| 不透水地表 | 影响雨水渗透能力 | 土地利用分类数据 |
| 植被覆盖 | 植被对灾害的缓冲作用 | NDVI植被指数 |
| 地形湿度指数 | 土壤含水量指标 | 地形湿度指数计算 |

### 👥 脆弱性因素

| 因素 | 说明 | 数据来源 |
|------|------|---------|
| 人口密度 | 灾害暴露人口数量 | 人口统计数据 |
| 道路密度 | 基础设施脆弱程度 | 道路网络数据 |

---

## 🔄 流程步骤说明

1. **输入阶段**: 收集孕灾环境和脆弱性相关数据
2. **AHP打分**: 使用层次分析法对各因素进行权重打分
3. **一致性检验**: 验证AHP打分的逻辑一致性（CR < 0.1）
4. **样本量判断**: 检查样本根是否 ≥ 20
5. **权重计算**: 通过检验后，计算20个样本的平均权重
6. **结果可视化**: 绘制风险评估地图或评分图