# Masked language modelling of the cutinase family

## Research Background

角质酶家族序列是否包含超出整体氨基酸组成的残基信息？本研究从随机权重训练掩码语言模型，并在按序列相似性分组留出的蛋白质上评价残基恢复。随后使用同一编码器训练前后的权重表示实验构建体，比较序列表征及其 PET 水解活性预测能力。[下游活性与池化研究](pet_activity/README.md)

## Methods

将 397 条现存序列去缺口，排除与实验 FASTA 全长相同的 2 条，以及仅因构建体多一个起始 M 而匹配的 9 条。所得 386 条序列含 111,604 个残基位置。按比对中双方均为标准氨基酸的列计算一致率，将一致率 ≥80% 的序列连边，再以连通分量为单位划分训练集和验证集。训练集包括 112 组、347 条序列，验证集包括 23 组、39 条序列，跨集最大一致率为 79.46%。[来源比对](../raw_data/cutinase/extant_alignment.fasta) · [训练语料](pretraining_sequences.fasta) · [语料统计](corpus_stats.json) · [组与划分](results/split.csv)

双向 Transformer 有两层、四个注意力头，隐状态宽度为 256，共 1,722,644 个参数。每轮以 15% 的概率选取标准残基。选中位置分别以 80%、10% 和 10% 的概率被掩盖、随机替换或保留原状。采用 AdamW 和 CUDA FP16 混合精度训练，以三套固定验证掩码的合并交叉熵选择权重。另对实际呈现为 MASK 的 4,021 个目标评分，并以相似性连通分量为单位重采样。序列表征取末层真实残基的平均值。[训练配置](results/config.json) · [固定验证掩码](results/validation_masks.npz) · [训练集频率](results/train_frequencies.json)

**复现。** 在本目录使用 Python 3.12、NumPy、支持 CUDA 的 PyTorch 2.9.1 和 Matplotlib。`python evaluate.py` 可读取已有权重。独立从头训练时在单独工作副本的空 `results` 中依次运行 `python prepare.py`、`python train.py`、`python evaluate.py`。续训入口为 `python train.py --resume`。[语料准备](prepare.py) · [模型](model.py) · [训练](train.py) · [评估](evaluate.py)

## Results

| 预测器 | 全部目标交叉熵（nat） | 仅 MASK 交叉熵（nat） | 仅 MASK 准确率 | 仅 MASK 困惑度 |
| --- | ---: | ---: | ---: | ---: |
| 均匀分布 | 2.996 | 2.996 | 5.00% | 20.00 |
| 训练集残基频率 | 2.822 | 2.811 | 10.94% | 16.62 |
| 随机初始化编码器 | 3.187 | 3.195 | 1.69% | 24.41 |
| 验证损失最低的编码器 | 2.164 | 2.282 | 32.31% | 9.80 |

验证损失在第 131 轮达到最低值，第 146 轮早停。在实际被掩盖的位置，训练后模型的交叉熵比残基频率基线平均低 0.528 nat，5,000 次组级重采样所得 95% 百分位区间为 0.263–0.871 nat。[完整评估](results/validation_comparison.csv) · [组级重采样](results/masked_gain.json) · [训练历史](results/history.csv) · [训练曲线](results/learning_curve.png)

在 194 条唯一实验序列的 18,721 对组合中，训练前后的余弦距离中位数分别为 0.0056 和 0.1136。序列距离与表征距离的 Pearson 相关由 0.884 降至 0.528。两份 196 × 256 矩阵按实验 FASTA 的记录顺序保存，重复序列保留各自样本行。[训练后向量](results/embeddings_trained.npy) · [随机向量](results/embeddings_random.npy) · [表征几何](results/embedding_analysis.csv) · [距离图](results/embedding_distances.png) · [样本映射](results/embedding_samples.csv) · [初始权重](results/initial.pt) · [入选权重](results/best.pt) · [可续训断点](results/checkpoint.pt)

## Findings and Limitations

模型利用了家族内超出整体残基频率的信息，并改变了实验序列在嵌入空间中的相对距离。

### 解释边界

此比较未分离位置保守性、局部序列模式和远程相互作用的贡献。验证集同时用于早停与评分，组级区间反映这批验证分量的变异。不同序列对可能包含同一蛋白质，因此距离相关系数作为描述性统计解读。对水解活性的预测性能由下游按完整序列分组的留出实验评价。
