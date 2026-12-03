# Ancestral uncertainty in PET-hydrolysing cutinases

## Research Background

LCC 与 TfCut2 的最近共同祖先可以在不同候选系统发育树上重建。本研究首先比较三棵树推断出的祖先残基和后验概率，再将重建结果与已发表祖先及其替代构建体的 PET 水解活性对应。[Vongsouthi 等的祖先重建与活性实验](https://doi.org/10.1126/sciadv.ads8318) · [发表数据版本](https://github.com/RSCJacksonLab/cutinase_lase/tree/298c67c8ea5153010265893aa9a72f1682f013f5/data)

## Methods

输入包括 397 条现存角质酶的 753 列比对，以及 100 棵发表树中的第 10、35、55 棵。对每棵树，先核对 LCC 与 TfCut2 的最近共同祖先及其后代集合。随后用 CodeML 4.9j 固定发表的拓扑和枝长，采用 LG 替换矩阵与四类离散 Gamma 速率，并逐树估计形状参数 α。每列取边际后验概率最高的氨基酸。

祖先在某一列是否存在残基，由二元最简约法单独判定。只有当“存在”状态的变化代价严格低于“缺口”状态时，才保留该列。[原始比对与候选树集](../raw_data/cutinase/) · [树与节点](results/tree_mrca.csv) · [CodeML 配置](codeml.ctl)

发表亲本取活性 CSV 中含起始 M 的序列。对于 `55_547`，发表 FASTA 的同名记录对应二硫键构建体，CSV 保留 N206/S253 的亲本。先用全局 BLOSUM62 比对比较各重建与发表序列，再用两个比对间共有的 11 个现存构建体逐列投票，用所有等分最优全局比对核对有分歧的映射。对三个 20 状态后验分别归一化后计算成对 Jensen–Shannon 散度。活性取作者在 60 °C、16 h 条件下报告的对照扣除、缩放 A₂₆₀，按样本保留三次技术重复。[发表参照](results/ancestor_references.fasta) · [坐标映射](results/coordinate_map.csv) · [亲本读数](results/parent_activity.csv)

**复现。** 在本目录运行以下 PowerShell 命令。已有逐树后验时，从 `compare_ancestors.py` 开始。完整重建需要 PAML 4.9j 的 CodeML 可执行文件和同版本的 `dat/lg.dat`。示例从环境变量读取两者路径，每棵树使用独立的中间目录。下游分析使用 Biopython、NumPy、pandas 和 Matplotlib。[PAML 4.9j 发布包](https://github.com/abacus-gene/paml/releases/download/releases-prior-to-v4.10/paml4.9j.tgz)

```powershell
foreach ($tree in 10, 35, 55) {
    python reconstruct.py "$env:TEMP/cutinase-asr/tree_$tree" $env:CODEML $env:PAML_LG --tree $tree
    if ($LASTEXITCODE) { throw "CodeML failed for tree $tree" }
}
python compare_ancestors.py
python map_assays.py
python plot_assays.py
```

## Results

| 树 | 祖先节点 | 后代叶数 | 拟合 α | 对数似然 | 与发表参照全长一致率 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [10](results/tree_10/) | 543 | 97 | 0.76143 | −83564.119393 | 97.34% |
| [35](results/tree_35/) | 442 | 91 | 0.74436 | −83519.825209 | 95.44% |
| [55](results/tree_55/) | 547 | 97 | 0.73812 | −83555.844433 | 96.58% |

三棵树都保留同样的 260 列，第 288 列的存在状态代价平局。三条重建序列在 10 个位置出现替换，三对树分别相差 7、7、6 个残基。对每一列取三棵树中最低的首选残基后验概率。10 个变化列的这一数值的中位数为 0.564，其余 250 列为 0.999。Tree 35 的重建与发表序列全局比对后，263 列中有 251 列相同，另有 7 处替换和 5 个单侧缺口列。[全长一致率](results/published_comparisons.csv) · [三条重建序列](results/ancestors_753.fasta) · [两两差异](results/pairwise_distances.csv) · [置信度统计](results/confidence_summary.csv)

三个发表祖先共有 11 个替换位置，其中 10 个定位至重建中的同源列。7 个位置重现了三条发表序列的残基模式，另有 2 个位置的首选残基相同，但最大成对散度超过共同残基列的第 95 百分位（0.07604 bit）。发表位置 52 对应的候选列为 288 或 289，因此未纳入已定位位点的计数。[逐列后验比较](results/homologous_sites.csv) · [发表替换及候选列](results/published_substitutions.csv)

![发表祖先的替换位点、重建残基及跨树后验散度](figures/published_sites.png)

在 `35_442` 的 29 个单点替代构建体中，28 个实验替代残基可定位，Tree 35 将其中 7 个排第一、19 个排第二、2 个排第三。29 个构建体中有 27 个实测活性均值低于亲本，差值中位数为 −0.151。替代残基后验与相对亲本活性差值的描述性 Spearman ρ 为 −0.304。同为第二候选的 S15A（后验 0.432）和 I225V（0.437）分别给出 0.376 和 0.197 的缩放 A₂₆₀，亲本均值为 0.369。[实验替代残基、后验与读数](results/tested_alternates.csv) · [活性与后验图](figures/alternate_activity.png)

## Findings and Limitations

树间替换集中在至少一个系统发育背景下后验较分散的位置。后验支持相近的替代残基对应了不同的实测活性。后验概率量化的是给定树和模型下对残基状态的支持。

### 解释边界

三棵树共享一个比对，同时在拓扑、枝长、拟合速率参数及部分后代组成上存在差异，无法由三次重建分解各因素的贡献。

全长一致率含缺口列，祖先长度依赖所用的存在性规则。连续 S 区有多个等分最优排列，逐树后验表记录首个最优比对的坐标。跨实验解读采用现存蛋白锚定的坐标表，其中发表位置 R114 对应原比对第 355 列。活性来自发表构建体，三条计算重建序列缺少直接测量。技术重复的 SEM 衡量同一构建体读数的精度。
