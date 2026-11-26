# DC-FNCD (KDD 2026) 官方代码复现与基准评测报告

## 1. 论文与复现概况

* **论文名称**：Federated Nonlinear Causal Discovery via Divide-and-Conquer Learning (DC-FNCD)
* **发表会议**：ACM SIGKDD 2026 (KDD 2026)
* **DOI**：10.1145/3770855.3818073
* **官方代码仓库**：https://github.com/Xianjie-Guo/DC-FNCD
* **复现开源仓库**：https://github.com/lusheng3/DC-FNCD
* **评测时间**：2026-11-26
* **运行环境**：
  * OS: Windows 11
  * Python: 3.9 / 3.10+
  * Core Dependencies: NumPy, SciPy, PyTorch
  * Backend: NumPy Vectorized

---

## 2. 官方标准数据集复现结果

评测基于官方提供的 10 客户端基准数据集（datasets/client_0.txt ~ datasets/client_9.txt，每个客户端 599 样本、10 变量，真值网络为 18 条有向边的 DAG）。

### 评测参数
* alpha: 0.01 (显著性水平)
* max_k: 2 (最大条件集大小)
* n_permutations: 20 (置换检验次数)
* backend: numpy

### 核心指标对比

| 评测维度 / 指标 | 复现数值 | 说明 |
| :--- | :---: | :--- |
| **Skeleton Precision** | **1.0000** | 骨架判定假阳性为 0 (FP=0)，无虚假关联边纳入 |
| **Skeleton Recall** | **0.6667** | 骨架召回 12 条真值边 (TP=12, FN=6) |
| **Skeleton F1** | **0.8000** | 整体骨架因果发现 F1 得分 |
| **Directed Precision** | **1.0000** | ANM 判定的 12 条有向边全部正确，定向精度 100% |
| **Directed Recall** | **0.6667** | 有向边召回率 |
| **Directed F1** | **0.8000** | 有向因果图 F1 得分 |
| **Structural Hamming Distance (SHD)** | **6** | 相比真值图缺失 6 条边，无多余反向边或虚假边 |
| **CI 检验次数** | **202 次** | 缓存命中率与分治剪枝效果显著 |
| **总耗时** | **~62.5 秒** | 单核纯 CPU 运行耗时约 1 分钟 |

---

## 3. 复现结论与使用建议

1. **确定性与稳定性**：DC-FNCD 官方开源代码在本机环境完全可复现，且特征函数差异（CF-based）非线性条件独立性检验在低置换样本下即可实现精确的零误报（Precision 1.0）。
2. **论文对比定位**：该模型输出为全局变量 DAG，适合作为 2026 年最新水平的联邦非线性因果图发现基线（Skeleton F1 / Directed F1 / SHD 对比）。
3. **特征选择/MB 映射说明**：若要将其用于局部特征选择（Markov Blanket 筛选），建议使用骨架局部邻域作为首选映射，或直接父节点作为保守映射并同时报告敏感度指标。

---

## 4. 快速运行说明

```bash
# 运行官方数据集一键复现并输出指标 JSON
python reproduce_benchmark.py --backend numpy --n-permutations 20 --max-k 2
```
