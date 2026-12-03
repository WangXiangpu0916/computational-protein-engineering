# NK fitness landscapes

## Research Background

上位性使突变效应随其他位点的状态而变化。完整的 NK 景观为研究这种背景依赖提供了参照：所有序列的适应度和单突变邻居均已知。本研究据此比较跨突变层的预测误差，穷举严格局部峰，并评估稀疏采样对局部粗糙度排名的影响。[NK 模型](https://pubmed.ncbi.nlm.nih.gov/2632988/) · [预测基准与数据来源](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/)

## Methods

选取 K = 0 和 K = 3 的第 0 号景观实现。每条序列有六个位点，每个位点可取六种残基，共有 46,656 个基因型。两份景观按序列对应。以 `AAAAAA` 为参考，按照随机种子 42，从单、双突变体中各抽取 80%，共 324 条用于训练。其余 81 条用于同层留出测试，全部 2,500 条三突变体用于外推测试。岭回归和含 200 棵树的随机森林使用相同的位置独热编码和分层五折交叉验证，以平均验证均方根误差（RMSE）选择参数。[来源表](../../raw_data/nk/) · [训练与测试索引](results/landscape_splits.npz) · [拟合与参数网格](fit_models.py)

连接仅相差一个位点的基因型，得到两个景观共用的 699,840 条单突变边。严格局部峰的适应度高于它的全部 30 个邻居。对于每个节点，将其与已观测邻居的适应度差平方取平均，作为局部粗糙度。

每次抽取 1,000 个节点。均匀策略从全图无放回抽样。集中策略先随机选取四个亲本，再按照节点到最近亲本的汉明距离从近到远选取。两种策略各重复 40 次。在每次抽样中，针对有已采邻居的节点比较抽样排名与全图排名。以全图最粗糙的 4,666 个节点为目标集，统计其入样率和识别率。[单突变边](results/edges.csv) · [全图参考排名](results/reference_ranks.csv) · [逐次采样记录](results/sampling_trials.csv)

**复现。** 在本目录使用 NumPy、pandas、SciPy、scikit-learn 和 Matplotlib，依次以 Python 运行下列入口。两条分析路径共用第一步的序列表。

| 分析 | 入口顺序 |
| --- | --- |
| 对齐与编码 | [prepare_landscapes.py](prepare_landscapes.py) |
| 适应度预测 | [split_landscapes.py](split_landscapes.py) → [fit_models.py](fit_models.py) → [compare_models.py](compare_models.py) |
| 拓扑与采样 | [build_graph.py](build_graph.py) 生成边表，[compare_edges.py](compare_edges.py) 比较边差，[find_local_peaks.py](find_local_peaks.py) → [plot_peak_fitness.py](plot_peak_fitness.py) 分析峰高，[analyze_sampling.py](analyze_sampling.py) 评估邻域采样。 |

## Results

| K | 模型 | 同层 Pearson *r* | 三突变 Pearson *r* | 同层 RMSE | 三突变 RMSE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 岭回归 | 1.000 | 1.000 | 5.01 × 10⁻⁹ | 6.12 × 10⁻⁹ |
| 0 | 随机森林 | 0.921 | 0.958 | 0.0405 | 0.0419 |
| 3 | 岭回归 | 0.493 | 0.203 | 0.1130 | 0.1486 |
| 3 | 随机森林 | 0.668 | 0.486 | 0.0991 | 0.1310 |

在可加景观上，单、双突变足以估计岭回归所用的位点贡献。在 K = 3 景观中，第六位 A→C 在 `AAAAAA` 背景下使适应度增加 0.14113，在 `FAAAAA` 背景下则使其降低 0.03505。该景观的严格局部峰有 275 个，峰高中位数为 0.8523。K = 0 的唯一局部峰也是全局峰。[岭回归](results/ridge/metrics.csv) · [随机森林](results/random_forest/metrics.csv) · [对齐序列表](results/aligned_landscapes.csv) · [峰高统计](results/local_peak_counts.csv) · [图表](figures/)

K = 3 时，均匀与集中采样每次平均采到 102.15 和 101.85 个全局高粗糙度节点，其中分别有 16.83 和 56.35 个进入候选名单。两种设计在各自可评分节点上的秩相关中位数为 0.305 和 0.633。均匀采样中平均 52.39% 的节点没有已采邻居，集中采样中这一比例为零。将粗糙度的分母从已采邻居数改为邻居数加一，两策略的秩相关中位数之差在两个景观上的变化都小于 0.005。[全局召回](results/global_recall.csv) · [邻居覆盖](results/neighbor_coverage.csv) · [归一化敏感性](results/normalization_sensitivity.csv)

![相同测量预算下，两种采样设计恢复局部粗糙度排名的表现](figures/rank_agreement.png)

## Findings and Limitations

在这两个景观中，突变层外推揭示了同层测试未充分反映的背景依赖。相同测量预算下，两种策略接触到的高粗糙度节点数相近，保留下来的邻边数决定了哪些节点可以评分。集中采样每次提名 100 个候选，均匀采样平均提名 48.05 个，识别率同时受评分覆盖、名额和排名准确度影响。

### 解释边界

每个 K 只有一个景观实现，40 次重复衡量固定景观内的采样波动。节点粗糙度衡量相邻序列的适应度差幅度，峰判定则取决于这些差值的方向。两份景观各自缩放至 0–1，跨景观的误差和峰高均以对应全距为尺度。
