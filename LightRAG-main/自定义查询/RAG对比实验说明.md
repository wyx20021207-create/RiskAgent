# RAG 对比实验 - 使用说明

## 📁 实验脚本清单

### 核心脚本

| 脚本名称 | 功能说明 |
|---------|---------|
| **运行完整rag对比实验.py** | ⭐ 一键运行完整实验流程 |
| **未使用rag进行打分.py** | 运行 10 次不使用 RAG 的查询（bypass 模式） |
| **未使用rag进行打分并一致性检验结果.py** | 分析不使用 RAG 的结果一致性 |
| **使用rag进行打分.py** | 运行 10 次使用 RAG 的查询（hybrid 模式） |
| **使用rag进行打分并一致性检验结果.py** | 分析使用 RAG 的结果一致性 |
| **rag对比实验分析.py** | 🔬 对比两组数据的差异 |

---

## 🚀 快速开始

### 方法 1：一键运行（推荐）

```bash
# 1. 确保 LightRAG 服务器已启动
python custom_lightrag_server_new.py --prompt-file prompts/prompt_new.txt

# 2. （新终端）运行完整实验
python 自定义查询/运行完整rag对比实验.py
```

---

### 方法 2：分步运行

```bash
# 1. 启动 LightRAG 服务器
python custom_lightrag_server_new.py --prompt-file prompts/prompt_new.txt

# 2. （新终端）运行不使用 RAG 的查询
python 自定义查询/未使用rag进行打分.py

# 3. 查看不使用 RAG 的结果
python 自定义查询/未使用rag进行打分并一致性检验结果.py

# 4. 运行使用 RAG 的查询
python 自定义查询/使用rag进行打分.py

# 5. 查看使用 RAG 的结果
python 自定义查询/使用rag进行打分并一致性检验结果.py

# 6. 对比分析两组结果
python 自定义查询/rag对比实验分析.py
```

---

## 📊 实验结果说明

### 输出目录

```
自定义查询/
├── output_不使用rag/      # 不使用 RAG 的 10 次输出
│   ├── output_1.txt
│   ├── output_2.txt
│   └── ...
└── output_使用rag/         # 使用 RAG 的 10 次输出
    ├── output_1.txt
    ├── output_2.txt
    └── ...
```

### 关键指标

| 指标 | 说明 | 理想值 |
|------|------|--------|
| **变异系数 (CV)** | 权重的相对离散程度 | < 10% 优秀 |
| **一致性比率 (CR)** | 判断矩阵的逻辑一致性 | < 0.1 通过 |

### 对比指标

| 指标 | 说明 | 意义 |
|------|------|------|
| **CV 改善幅度** | (无RAG_CV - 有RAG_CV) / 无RAG_CV | 正值表示改善 |
| **CR 通过率** | CR < 0.1 的占比 | 越高越好 |

---

## 📈 预期结果

### ✅ 使用 RAG 应该表现出：

1. **更低的变异系数**
   - 权重输出更稳定
   - 多次运行结果更一致

2. **更高的 CR 通过率**
   - 判断矩阵逻辑更一致
   - 推理更符合 AHP 原则

3. **更窄的置信区间**
   - 权重估计更精确
   - 不确定性更小

---

## 🔬 实验意义

这个对比实验验证了：

- ✅ RAG 技术在专业领域的价值
- ✅ 知识库对 LLM 输出稳定性的影响
- ✅ 灾害风险评估中领域知识的重要性

---

## ⚠️ 注意事项

1. **确保服务器已启动**
   ```bash
   python custom_lightrag_server_new.py --prompt-file prompts/prompt_new.txt
   ```

2. **确保知识库有数据**
   - 检查是否已上传相关文档
   - 访问 http://localhost:9621/webui 确认

3. **预计耗时**
   - 每次查询约 10-30 秒
   - 完整实验约 5-10 分钟

---

## 📝 引用

如果这个实验对你的研究有帮助，欢迎引用 LightRAG 项目：

```
@software{lightrag2024,
  title = {LightRAG: Simple and Fast Retrieval-Augmented Generation},
  author = {HKUDS Lab},
  year = {2024},
  url = {https://github.com/HKUDS/LightRAG}
}
```

---

## 💡 进一步实验建议

1. **调整查询模式**
   - 尝试 `local`, `global`, `hybrid` 等不同模式
   - 对比不同检索策略的效果

2. **调整提示词**
   - 修改 `prompts/prompt_new.txt`
   - 测试不同的提示工程策略

3. **增加运行次数**
   - 从 10 次增加到 20 次、50 次
   - 获得更稳定的统计结果

4. **对比不同模型**
   - 尝试不同的 LLM（Qwen, GPT-4, Claude 等）
   - 分析模型能力对结果的影响
