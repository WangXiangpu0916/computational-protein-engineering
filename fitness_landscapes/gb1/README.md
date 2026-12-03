# Fitness extrapolation on GB1

## Research Background

GB1 的四位点结合筛选提供了从单突变到四突变的实测适应度。本研究用单、双突变体训练模型，比较同层留出预测与更远突变组合的外推表现。通过比较相同架构下的随机权重和预训练权重，检验预训练带来的收益如何随突变距离变化。[原始实验](https://doi.org/10.7554/eLife.16965) · [预测基准](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/)

## Methods

实验标签采用 Sandhu 等在 `nk-ml` 中发布的 GB1 表。数值表示 IgG-Fc 筛选前后序列丰度的相对富集程度，以野生型为 1，受蛋白折叠和结合共同影响。发布表包含零值，采用线性尺度。该文方法 5.2 节公式 2 给出了对数形式。全部 149,361 个标签与 Wu 的实测补充表按变体匹配，最大绝对差为 1.78 × 10⁻¹⁵。后文误差均以发布表的原始单位计算。[Wu 等，2016](https://elifesciences.org/articles/16965) · [Sandhu 等的方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/) · [原始文件与校验值](../../raw_data/GB1/README.md)

模型输入为实验构建体的 56 残基 GB1 结构域，第 2 位为 Q。将四字母变体写入共同序列背景中的 39、40、41 和 54 位，野生型在这些位置的残基依次为 V、D、G、V。随后核对完整序列与野生型之间的汉明距离。160,000 个理论组合中，10,639 个缺少实验标签，抽样时予以排除。测量表中明确报告为零的 29,477 个值全部保留。[野生型 FASTA](../../raw_data/GB1/reference.fasta) · [预处理](prepare.py) · [各突变层完整统计](results/landscape_summary.csv)

| 到野生型的距离 | 理论组合 | 有标签 | 缺失 | 实测零值 | 适应度中位数 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0 | 0 | 1.00000 |
| 1 | 76 | 76 | 0 | 0 | 0.12244 |
| 2 | 2,166 | 2,091 | 75 | 269 | 0.01867 |
| 3 | 27,436 | 26,019 | 1,417 | 4,079 | 0.00479 |
| 4 | 130,321 | 121,174 | 9,147 | 25,129 | 0.00317 |

三种表征使用同一份划分，单、双突变的层内抽样复用 NK 基准的划分函数。在单、双突变层内，分别将 80% 的变体用于训练、20% 用于留出测试，三、四突变分别从有实验标签的序列中等概率、不放回地抽取 2,000 条。野生型仅用于距离计算和图示。单个氨基酸按位置编码为 20 维独热向量，展平后为 1,120 维。两种 ESM-2 均在完整 56 残基序列上前向传播，将最后一层的 56 个残基向量取平均，得到 320 维表征。特殊标记和填充位置在池化前排除。两者使用同一分词器和六层网络，均冻结参数并关闭训练模式。随机模型从配置和种子初始化，预训练模型加载本地官方权重。[层内划分](../nk/split_landscapes.py) · [表征代码](embed.py) · [官方权重文件](https://huggingface.co/facebook/esm2_t6_8M_UR50D/blob/main/model.safetensors)

训练集按突变距离分为五折，各表征共用折号。在每个训练折内去除常量特征并拟合标准化参数，以五折平均 RMSE 最小化选择岭回归系数（从 10⁻⁶ 到 10³，每个数量级一个值）。选定后用全部训练样本重新拟合，原样输出预测，包括小于零的预测值。训练均值作为常量基线，其 Pearson 和 Spearman 相关系数无定义。各层 RMSE 的方法间差值以同一组测试变体配对重采样 5,000 次，报告 2.5% 和 97.5% 分位数。[交叉验证划分](results/cv_folds.csv) · [逐折误差](results/cv_results.csv) · [回归与独立复算](fit.py) · [配对比较](compare_predictions.py)

**复现。** 在本目录以 Python 3.12 运行以下命令。分析使用 PyTorch 2.9.1、Transformers 4.57.3、NumPy 2.2.6、pandas 2.3.3、SciPy 1.16.3、scikit-learn 1.7.2 和 Matplotlib 3.11.2。已有预测可直接运行最后一行核验。独立复现可将所有命令的输出指向同一个新目录。[特征提取配置与指纹](results/embedding_audit.json)

```sh
python prepare.py --out results --seed 42 --cap 2000
python embed.py --out results --seed 42 --batch-size 32
python fit.py --out results --seed 42
python plot.py --out results
python compare_predictions.py --out results --seed 42
python fit.py --out results --verify-only
```

## Results

| 表征或基线 | 单突变（16） | 双突变（419） | 三突变（2,000） | 四突变（2,000） |
|---|---:|---:|---:|---:|
| 训练均值 | 1.201 | 0.547 | 0.597 | **0.447** |
| 独热编码 | 0.849 | 0.447 | **0.593** | 0.581 |
| 随机 ESM-2 | 0.853 | 0.454 | 0.650 | 0.877 |
| 预训练 ESM-2 | **0.442** | **0.382** | 0.690 | 0.958 |

表中为测试 RMSE，括号内为各层样本数。训练样本包括 60 条单突变、1,672 条双突变，平均适应度为 0.312。独热编码、随机 ESM-2 和预训练 ESM-2 的最优岭系数分别为 100、0.001 和 1。预训练相对随机模型的 RMSE 差从双突变的 −0.072（配对 95% 区间 −0.121 至 −0.024）转为三突变的 +0.039（+0.011 至 +0.067）和四突变的 +0.081（+0.037 至 +0.126）。相对独热编码的差值同样由负转正。[四项评价指标](results/metrics.csv) · [配对差值与区间](results/paired_rmse.csv) · [各测试集标签分布](results/test_fitness.csv) · [所选参数](results/best_parameters.csv)

![图 1，按到野生型的距离分层绘制适应度经验累积分布](results/figures/fitness_by_distance.png)

**图 1　距离越远，低适应度样本越集中。** 曲线包含各层全部已测变体。野生型的分布在 1 处跃升。从双突变层到四突变层，适应度中位数下降约六倍。在实际四突变测试集中，21.15% 的标签为零，75% 不超过 0.0077。[SVG](results/figures/fitness_by_distance.svg)

![图 2，四项评价指标随突变距离的变化](results/figures/performance_by_distance.png)

**图 2　相关性与绝对误差给出不同信息。** 三种表征的 Pearson 相关性均随距离逐层下降。预训练 ESM-2 在三突变层仍有最高的 Pearson *r*（0.447，随机模型 0.435，独热编码 0.416），但 Spearman *ρ* 和两项误差均落后于两种对照。独热编码在四个距离上的 Spearman *ρ* 均最高。在四突变层，训练均值基线的 RMSE 和 MAE 均低于三种表征模型。[SVG](results/figures/performance_by_distance.svg)

![图 3，按模型和距离分面的实测与预测适应度](results/figures/observed_predicted_fitness.png)

**图 3　外推中出现系统性低估。** 四突变测试集的实测均值为 0.056，预训练模型的预测均值为 −0.547，77.35% 的预测低于零。保留岭回归原始输出，使这种绝对标度偏移在散点图和误差指标中都可见。[SVG](results/figures/observed_predicted_fitness.svg) · [逐样本预测](results/predictions.csv)

![图 4，各层到野生型的表征余弦距离](results/figures/embedding_distance.png)

**图 4　预训练改变了到野生型的表征距离。** 在抽取的 6,167 条非野生型序列上，汉明距离与到野生型的余弦距离之间，Spearman *ρ* 在随机和预训练模型中分别为 0.775 和 0.655。四突变的余弦距离中位数从 0.01587 降至 0.00771。两种模型都保留了突变数与表征距离的正关联。[SVG](results/figures/embedding_distance.svg) · [各层分位数](results/geometry.csv)

## Findings and Limitations

相对于随机初始化和独热编码，预训练降低了单、双突变留出集的绝对误差。三、四突变中这项优势消失。三突变层的 Pearson 相关仍以预训练模型最高，而四突变层中预训练模型对大量接近零的标签给出了负预测。模型对变体的排序和数值校准随突变距离呈现不同变化。

### 解释边界

该比较使用一次划分、一个随机模型种子、全序列均值池化和线性读出。单突变留出集有 16 条，标签来自单独校准的高覆盖度测量。配对区间描述固定模型下测试变体的抽样波动。表征与野生型的距离本身不能区分结合与折叠对筛选读数的贡献。[原始测量与校准](../../raw_data/GB1/README.md)
