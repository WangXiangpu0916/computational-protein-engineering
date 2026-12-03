# Sequence representations and PET hydrolysis activity

## Research Background

序列表征空间中的近邻是否具有相近的 PET 水解活性？保留同源位置信息能否改善活性预测？本研究先比较冻结表征的距离与活性差异，再通过按序列分组的留出预测检验不同读出方式。所用家族编码器包括训练前后的同一模型，另以预训练 LASE 和 ESM-2 作比较。[家族编码器](../README.md) · [角质酶实验数据](https://doi.org/10.1126/sciadv.ads8318)

## Methods

**样本与标签。** 按名称关联实验 FASTA、267 列比对和作者的活性表，并逐条比较去缺口序列。排除亲本 `55_547` 的一条序列冲突记录，保留与实测序列一致的双突变体。最终分析包含 195 条记录和 194 条唯一序列。两条序列相同的 TfCut2 记录保留各自测量值，并始终分入同一折。目标为对照扣除后缩放的 A₂₆₀，保留 13 个负值。[分析表](results/analysis_dataset.csv) · [差异与处置](results/anomalies.csv) · [数据质控](results/data_qc.json)

**表征与距离。** 在相同的记录顺序下构建比对位置独热编码（5,340 维）、官方 LASE（64 维）、随机及训练后的家族编码器（256 维）和 ESM-2 650M（1,280 维）向量。家族编码器和 ESM-2 对真实残基的末层状态取均值。650M 模型复用 GB1 分析的批量编码函数，使用自己的权重和实验序列。对 LASE 另比较官方池化与去除特殊标记的池化。在原始高维空间中用欧氏距离度量序列对。每条记录从其他序列组中选取五个最近邻，若第五名并列，则由并列者平分剩余权重。PCA 和 t-SNE 用于显示序列分布。[共用 ESM-2 池化实现](../../fitness_landscapes/gb1/embed.py) · [矩阵与样本顺序](results/representation_space/) · [输入权重与向量指纹](results/embedding_sources.csv) · [池化核验](results/lase_verification.json)

**留出预测。** 以完整序列为分组单位，重复十次五折外层交叉验证。在每个外层训练集内，用四个分组内折选择岭回归的 α，搜索范围为 10⁻⁴ 至 10⁴，判据为平均验证 RMSE。缩放器仅用相应训练折拟合。逐列标准化作为主分析，另比较中心化后采用单一全局尺度。每次重复先合并五个外折的预测，再对全部 195 条记录计算指标。模型间的配对差在同一次重复内计算。[外折](results/functional_prediction/outer_splits.csv) · [内折](results/functional_prediction/inner_splits.csv) · [模型设置](results/functional_prediction/settings.json)

**池化与位置。** 将同一冻结编码器的 256 维残基状态放回 267 个同源列，分别比较全蛋白均值、按位点展平、按位点记录与参考的差向量、差向量均值及逐序列打乱位置的对照。全库采用共同参考 `35_442`。另对亲本与突变清单均经序列核实的 105 个变体单独拟合，其中 40 个来自 `35_442`，65 个来自 `55_547`。子集沿用原有样本的折分配，并检验将 α 上限扩大至 10⁷ 的敏感性。[逐样本注释核对](results/pooling_ablation/mutation_audit.csv) · [残基状态](results/pooling_ablation/residue_states.npz) · [折大小](results/pooling_ablation/split_sizes.csv)

### Reproduction

从本目录运行下列命令。已有表征、预测或残基矩阵时，可从对应下游步骤开始。完整特征提取需要作者固定版本的源代码 ZIP 和 ESM-2 650M 本地模型目录。源码提交为 `298c67c8ea5153010265893aa9a72f1682f013f5`，模型提交为 `08e4846e537177426273712802403f7ba8261b6c`。将其路径分别赋给环境变量 `LASE_ARCHIVE` 和 `ESM2_DIR`。模型目录包含权重、配置、词表和分词器配置。提取器核验源码和权重指纹。[LASE 源码 ZIP](https://codeload.github.com/RSCJacksonLab/cutinase_lase/zip/298c67c8ea5153010265893aa9a72f1682f013f5) · [ESM-2 模型文件](https://huggingface.co/biohub/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c) · [推理依赖及版本](results/lase_verification.json) · [数值分析环境](results/functional_prediction/settings.json)

```powershell
python quality_control.py
python map_embeddings.py
python lase_pooling.py $env:LASE_ARCHIVE
python extract_representations.py $env:LASE_ARCHIVE --esm-dir $env:ESM2_DIR
python analyze_representation_space.py
python plot_representation_space.py

python prediction_splits.py
python fit_functional_prediction.py
python summarize_functional_prediction.py
python plot_functional_prediction.py

python pooling_features.py
python pooling_prediction.py
python pooling_prediction.py --extended-alpha
python plot_pooling_ablation.py
```

可用 `python fit_functional_prediction.py --verify-only` 从保存的特征与划分独立复算岭回归。原计算核对了 21,600 个内折候选误差和 600 个外层模型，所有 α 选择一致，外折预测的最大绝对差为 3.32 × 10⁻¹²。[独立数值核验](results/functional_prediction/verification.json)

## Results

**表征距离与活性差异。** 五种表征的五近邻平均活性绝对差为 0.174–0.189，低于全部异序列对的平均值 0.297。在全部 18,915 对记录中，高维距离与活性绝对差的 Spearman 秩相关系数 ρ 介于 −0.063 和 −0.013 之间。家族编码器训练后，同一实验阶段的近邻比例从 79.1% 升至 87.0%，近邻的平均活性差从 0.1889 降至 0.1872。去除 LASE 的特殊标记后，192 条记录的向量发生变化，两种池化的全体距离排序仍高度一致（ρ = 0.999925）。[近邻统计](results/representation_space/space_metrics.csv) · [距离与活性差](results/representation_space/distance_activity.csv) · [LASE 敏感性](results/representation_space/lase_sensitivity.json) · [序列空间图](figures/tsne_activity.png)

**留出序列的活性。** 下表为十次完整留出预测的均值。位点独热编码在十次重复中均给出最低 RMSE。使用全局缩放时，其平均 RMSE 为 0.2041。重组体的预测更困难，独热编码在 40 个重组体上的平均 MAE 为 0.2852，在 47 条祖先重建记录上为 0.0762。[逐样本留出预测](results/functional_prediction/oof_predictions.csv) · [配对比较](results/functional_prediction/paired_summary.csv) · [分实验阶段误差](results/functional_prediction/phase_error_summary.csv)

| 模型或基线 | RMSE | MAE | Spearman ρ |
| --- | ---: | ---: | ---: |
| 各折训练均值 | 0.2936 | 0.2205 | −0.1331 |
| 比对位置独热编码 | 0.2029 | 0.1394 | 0.7809 |
| 官方 LASE | 0.2633 | 0.1902 | 0.5739 |
| 随机家族编码器 | 0.2419 | 0.1806 | 0.6805 |
| 训练后家族编码器 | 0.2531 | 0.1878 | 0.6399 |
| ESM-2 650M | 0.2408 | 0.1695 | 0.6838 |

均值基线在每个外折内为常量，表中的秩相关来自每次重复合并后各折均值的差异。[完整指标与划分波动](results/functional_prediction/performance_summary.csv)

**保留同源位置的影响。** 在全库实验中，将训练后编码器的残基状态按位点展平，RMSE 为 0.2145。全蛋白均值池化的 RMSE 为 0.2531。同维度打乱残基位置后为 0.2621。对于 105 个亲本可核实的变体，原 α 网格下，全蛋白均值、按位点展平和仅在真实替换位点取差向量均值的 RMSE 分别为 0.2701、0.2772 和 0.2995。扩大正则化范围后，按位点展平的 RMSE 降至 0.2685，改变位点的差向量均值仍为 0.2995。[主实验](results/pooling_ablation/performance_summary.csv) · [扩大 α 范围](results/pooling_ablation/alpha_sensitivity/performance_summary.csv) · [亲本分层结果](results/pooling_ablation/by_parent_summary.csv)

![不同池化方式在全库与有明确亲本的变体上的留出误差和秩相关](figures/pooling_performance.png)

## Findings and Limitations

实验来源相近的序列在训练后的家族表征中更常互为近邻，但这种变化没有带来更低的活性预测误差。全库中的位置打乱对照支持同源位置对线性读出有贡献。在已知亲本的子集中，位置读出的收益依赖正则化强度，仅聚焦真实替换位点未提高精度。

### 解释边界

同序列分组隔离了完全相同的输入，近缘构建体仍可跨折出现。十次重复共享一批测量，描述的是划分敏感性。不同距离对可能包含同一条序列，因此相关系数作为描述性统计解读。两套池化实验的样本量、序列背景和训练分布同时变化，其差异不足以定位单个突变的因果作用。存档图中沿用的 “Task 8” 指本仓库训练的家族编码器。
