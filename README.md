1. **[NK 适应度景观中的内插与外推 / Interpolation and extrapolation on NK fitness landscapes](Fitness_Landscape/NK_Prediction/)**\
   读取 `nk-ml` 的 K=0 和 K=3 两份完整序列–适应度表，按序列对齐两份数据，并计算各序列到参考序列 `AAAAAA` 的突变距离。用单、双突变训练岭回归和随机森林，交付同层留出与三突变外推的性能对比图和指标表（Pearson 相关系数、均方根误差），同时保存带距离的完整数据表供第 2 项使用。

2. **NK 基因型图的局部适应度峰 / Local fitness peaks in NK genotype graphs**\
   使用第 1 项完整数据表中的全部 46,656 条序列，为两个 K 值共建一张基因型图，将仅相差一个位点的序列连边。保存节点、边及相邻序列的适应度差，交付局部峰清单、计数表和邻边适应度差分布图。
   适应度严格高于全部 30 个单突变邻居的序列为局部峰。以各景观的全部 46,656 个节点为分母，K=0 仅有 1 个峰（密度 0.00214%，适应度 1.000），K=3 有 275 个峰（密度 0.58942%）。见[局部峰清单](Fitness_Landscape/Genotype_Graph/local_peaks.csv)、[峰密度及适应度统计](Fitness_Landscape/Genotype_Graph/local_peak_counts.csv)和[邻边适应度绝对差分布图](Fitness_Landscape/Genotype_Graph/abs_delta_distribution.png)。

   K=3 的峰适应度范围为 0.6860–1.0000，均值为 0.8510，总体标准差为 0.0607，中位数为 0.8523。中间 50% 的峰位于 0.8132–0.8898。见[K=3 峰适应度直方图](Fitness_Landscape/Genotype_Graph/local_peak_fitness_k3.png)。

   **实验局限性**在于每个 K 值只分析了一个景观实现（`k0_r0.csv` 和 `k3_r0.csv`，均为 replicate 0）。K=3 的 275 个峰都来自同一个实现。估计景观间的变异、判断峰密度差异在其他实现中是否稳定，需要每个 K 值的多个独立 replicate。

3. **[集中采样会改变对适应度景观粗糙区域的判断吗？ / Does clustered sampling change which regions of a fitness landscape appear rugged?](Fitness_Landscape/Clustered_Sampling_Ruggedness/)**\
   用第 2 项的完整图和邻边适应度差计算各节点的平均平方差，得到局部粗糙度的参考排名。在相同样本量下，分别均匀抽样和围绕少数亲本集中抽样，复用同一计算方法评价两种策略，交付抽样排名与参考排名的一致性对比图，以及因缺少邻居而无法评估的节点比例表。

   每次抽取 1,000 个节点，重复 40 次。在各自可评估的节点中，均匀采样与集中采样的 Spearman 相关系数中位数分别为 0.158 和 0.415（K=0）、0.305 和 0.633（K=3）。均匀采样中平均 52.39% 的已采节点缺少已采邻居，集中采样中为 0%。见[排名一致性对比图](Fitness_Landscape/Clustered_Sampling_Ruggedness/rank_agreement.png)和[邻居覆盖统计](Fitness_Landscape/Clustered_Sampling_Ruggedness/neighbor_coverage.csv)。

   以完整景观中最粗糙的 4,666 个节点为目标，K=3 下均匀与集中采样平均分别采到 2.189% 和 2.183%，经抽样排名实际识别出 0.361% 和 1.208%。完整图的 MSFD 分母为 30，LDE 分母为 31。在抽样子图按实际邻居数调整后，两个景观上集中与均匀采样的 Spearman 中位数之差随指标变化均小于 0.005。见[全局召回统计](Fitness_Landscape/Clustered_Sampling_Ruggedness/global_recall.csv)和[归一化敏感性统计](Fitness_Landscape/Clustered_Sampling_Ruggedness/normalization_sensitivity.csv)。

4. **角质酶祖先序列重建 / Ancestral sequence reconstruction of cutinases**\
   从 `cutinase_lase` 的 `extant_alignment.fasta` 整理出去空位、去重的现生角质酶序列全集，保存为 FASTA 供第 8 项使用。选取其中 12–20 条重新比对、建树，交付子集的多序列比对、Newick 树、一个内部节点的祖先序列 FASTA 和逐位点氨基酸后验概率表。

5. **用 LASE 表征预测 PET 水解酶活性 / Predicting PET hydrolase activity with LASE embeddings**\
   将 `cutinase_lase` 的实验序列 FASTA、作者比对和 `cutinase_fitness.csv` 按名称关联，并核对去空位序列。保留三次 A260 读数及其均值，把相同序列分在同一折，提取独热编码与预训练 LASE 表征并用相同的岭回归流程评估。交付按活性着色的 PCA 图、Spearman 相关系数与平均绝对误差表，并保存样本表、表征、折号和逐序列留出预测供后续复用。

6. **离已测序列越远，LASE 预测 PET 水解酶活性还有优势吗？ / Does LASE retain its advantage in predicting PET hydrolase activity as sequence distance from measured variants increases?**\
   读取第 5 项的独热编码、折号、A260 均值和两种回归模型的留出预测，计算对齐序列的独热编码距离矩阵。对每条测试序列，只在该折训练集中寻找最近邻，以其活性作第三条预测基线。保存距离矩阵，交付三种方法按最近训练序列距离分组的误差曲线，以及各组的样本数与平均绝对误差表。

7. **PET 水解酶景观的局部粗糙度对测量波动有多敏感？ / How sensitive are estimates of local ruggedness in the PET hydrolase fitness landscape to measurement variability?**\
   用第 6 项的距离矩阵建立固定近邻图，每条唯一序列作为一个节点。读取第 5 项保留的三次 A260 技术重复，每次留出一次测量，用其余读数计算各节点的平均活性并重算局部 Dirichlet 能量，交付粗糙度排名变化图，以及三次分析中始终位居前 10% 的序列清单。

8. **从零训练小型蛋白质 Transformer / Training a small protein Transformer from scratch**\
   用第 4 项的现生角质酶序列全集训练小型掩码语言模型，排除与下游测试序列完全相同的训练记录。将随机初始化和训练后的模型分别用于第 5 项的实验序列，复用其 A260 标签、折号和岭回归评估代码，交付验证损失曲线与训练前后的活性预测误差对照表。

9. **祖先 PET 水解酶的残基接触网络 / Residue contact networks in an ancestral PET hydrolase**\
   使用 PDB 条目 8ETY 中 A 链的 Cα 原子坐标，计算一次链内残基距离矩阵，再分别以 6 Å 和 8 Å 筛选接触。交付两套接触残基对列表，以及各残基接触数和排名随阈值变化的对照表。

10. **用 ESM-2 表征预测绿色荧光蛋白亮度 / Predicting green fluorescent protein brightness with ESM-2 embeddings**\
    以 Sarkisyan 等人的 avGFP 参考序列、变体序列和实测荧光亮度为输入，用独热编码和预训练 ESM-2 8M 分别表示变体。沿用第 5 项的回归评估代码和第 6 项的分组误差统计，这次按变体到 GFP 参考序列的突变距离分组，交付亮度预测误差表与对比图。
