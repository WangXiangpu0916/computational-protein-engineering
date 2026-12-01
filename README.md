1. **PET 水解酶景观的局部粗糙度对测量波动有多敏感？ / How sensitive are estimates of local ruggedness in the PET hydrolase fitness landscape to measurement variability?**\
   用 `cutinase_lase` 的角质酶序列比对建立固定近邻图，从 `cutinase_fitness.csv` 的三次 A260 技术重复中每次留出一次，用其余两次的均值重算局部 Dirichlet 能量，交付各序列的粗糙度排名变化图，以及三次分析中始终位居前 10% 的序列清单。

2. **离已测序列越远，LASE 预测 PET 水解酶活性还有优势吗？ / Does LASE retain its advantage in predicting PET hydrolase activity as sequence distance from measured variants increases?**\
   使用 `cutinase_lase` 的角质酶序列、实测 A260 均值和预训练权重，按测试序列到最近训练序列的距离分组，交付 LASE 回归、独热编码回归和最近邻活性预测的误差曲线，以及各距离区间的样本数与平均绝对误差表。

3. **集中采样会改变对适应度景观粗糙区域的判断吗？ / Does clustered sampling change which regions of a fitness landscape appear rugged?**\
   从 `nk-ml` 的模拟序列与适应度表中选取一个完整的组合子空间，在相同样本量下分别均匀抽样和围绕少数亲本集中抽样，交付两种策略相对完整景观的粗糙度排名一致性图，以及因缺少邻居而无法评估的节点比例表。

4. **NK 适应度景观中的内插与外推 / Interpolation and extrapolation on NK fitness landscapes**\
   使用 `nk-ml` 中 K=0 和 K=3 的两份序列–适应度表，以单、双突变序列训练岭回归和随机森林，分别测试同层留出序列和未见的三突变序列，交付按 K、模型和测试层汇总的 Pearson 相关系数与均方根误差表，以及内插与外推的性能对比图。

5. **用 LASE 表征预测 PET 水解酶活性 / Predicting PET hydrolase activity with LASE embeddings**\
   从 `cutinase_lase` 的角质酶 FASTA、实测 A260 均值和家族预训练权重出发，在相同的数据划分下比较独热编码与 LASE 表征，交付两种表征按实验活性着色的 PCA 图，以及同一岭回归模型在两种表征上的 Spearman 相关系数与平均绝对误差表。

6. **角质酶祖先序列重建 / Ancestral sequence reconstruction of cutinases**\
   从 `cutinase_lase` 的 `extant_alignment.fasta` 选取 12–20 条现生角质酶同源序列，重新比对、建树并推断一个内部节点的祖先状态，交付多序列比对、Newick 树、该节点的祖先序列 FASTA 和逐位点氨基酸后验概率表。

7. **从零训练小型蛋白质 Transformer / Training a small protein Transformer from scratch**\
   用 `extant_alignment.fasta` 中去除比对空位的现生角质酶序列训练掩码语言模型，再用 `cutinase_fitness.csv` 的实验序列和 A260 标签评价表征，交付验证损失曲线，以及同一模型在随机初始化和训练后对活性的预测误差对照表。

8. **NK 基因型图的局部适应度峰 / Local fitness peaks in NK genotype graphs**\
   从 `nk-ml` 的 K=0 和 K=3 景观中取相同的完整组合子空间，将仅相差一个位点的序列连边，交付各子空间的局部峰清单与计数表，以及相邻序列适应度差异的分布图。

9. **祖先 PET 水解酶的残基接触网络 / Residue contact networks in an ancestral PET hydrolase**\
   使用 PDB 条目 8ETY 中 A 链的 Cα 原子坐标，在 6 Å 和 8 Å 两种距离阈值下分别构建残基接触网络，交付两套链内接触残基对列表，以及各残基接触数和排名随阈值变化的对照表。

10. **用 ESM-2 表征预测绿色荧光蛋白亮度 / Predicting green fluorescent protein brightness with ESM-2 embeddings**\
    以 Sarkisyan 等人的 avGFP 变体序列、参考序列和实测荧光亮度为数据，用独热编码与预训练的 ESM-2 8M 分别表示变体，交付按变体到参考序列的突变距离分层的亮度预测误差表与对比图。
