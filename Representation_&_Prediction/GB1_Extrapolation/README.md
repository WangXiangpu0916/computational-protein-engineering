# Task 10　GB1 适应度预测能外推多远？

## Background

Task 1 用 NK 景观研究了从单、双突变向三突变外推时的预测损失。Task 8 在角质酶上观察到，掩码语言模型训练改变了序列表征的几何结构，但该实验未用活性标签检验变化的功能意义。本实验在 GB1 的同一批实测序列上比较独热编码、随机初始化 ESM-2 和预训练 ESM-2，检验预训练是否改善跨突变距离的预测。[Task 1](../../Fitness_Landscape/NK_Prediction/) · [Task 8](../../Protein_Language_Modeling/README.md)

Sandhu 等用 Wu 等的四位点 GB1 景观比较多种学习算法，发现到训练突变层的距离增加时，预测相关性通常下降。这里复用了其实验景观、按突变距离分层以及层内留出的方法。固定野生型参照、使用完整结构域、冻结编码器、统一用岭回归读出并加入同架构随机对照，属于对表征问题的拓展。Matthews 等用家族祖先序列训练 LASE，并将表征几何与下游功能预测联系起来。本实验借鉴这一问题设置，使用通用 ESM-2 权重；没有进行祖先重建或家族特异性预训练。[Sandhu 等，2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/) · [Matthews 等，2024](https://doi.org/10.1038/s42256-024-00935-2)

## Methods

实验标签采用 Sandhu 等在 `nk-ml` 中发布的 GB1 表。数值表示 IgG-Fc 筛选前后序列丰度的相对富集程度，以野生型为 1，受蛋白折叠和结合共同影响。发布表含零且未取对数，与该文方法 5.2 节公式 2 印出的对数尺度不同。全部 149,361 个标签与 Wu 的实测补充表按变体匹配，最大绝对差为 1.78 × 10⁻¹⁵。后文误差均以发布表的原始单位计算。[Wu 等，2016](https://elifesciences.org/articles/16965) · [Sandhu 等的方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC12278695/) · [原始文件与校验值](../../raw_data/GB1/README.md)

全长输入使用实验构建体的 56 残基 GB1 结构域（第 2 位为 Q）。在共同背景上将四字母变体还原到 V39、D40、G41、V54，并核对完整序列到野生型的汉明距离。160,000 个理论组合中有 10,639 个缺少实验标签，抽样时排除；测量表中明确报告为零的 29,477 个值全部保留。[野生型 FASTA](../../raw_data/GB1/reference.fasta) · [预处理](prepare.py) · [各突变层完整统计](results/landscape_summary.csv)

| 到野生型的距离 | 理论组合 | 有标签 | 缺失 | 实测零值 | 适应度中位数 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0 | 0 | 1.00000 |
| 1 | 76 | 76 | 0 | 0 | 0.12244 |
| 2 | 2,166 | 2,091 | 75 | 269 | 0.01867 |
| 3 | 27,436 | 26,019 | 1,417 | 4,079 | 0.00479 |
| 4 | 130,321 | 121,174 | 9,147 | 25,129 | 0.00317 |

三种表征使用同一份划分。单、双突变分别按 80% 和 20% 分为训练和留出集，三、四突变分别从有实验标签的序列中等概率、不放回地抽取 2,000 条。野生型仅用于距离计算和图示。单个氨基酸按位置编码为 20 维独热向量，展平后为 1,120 维。两种 ESM-2 均在完整 56 残基序列上前向传播，将最后一层的 56 个残基向量取平均，得到 320 维表征。特殊标记和填充位置在池化前排除。两者使用同一分词器和六层网络，均冻结参数并关闭训练模式。随机模型从配置和种子初始化，预训练模型加载本地官方权重。[表征代码](embed.py) · [官方权重文件](https://huggingface.co/facebook/esm2_t6_8M_UR50D/blob/main/model.safetensors)

训练集按突变距离分为五折，各表征共用折号。在每个训练折内去除常量特征并拟合标准化参数，以五折平均 RMSE 最小化选择岭回归系数（从 10⁻⁶ 到 10³，每个数量级一个值）。选定后用全部训练样本重新拟合，原样输出预测，包括小于零的预测值。训练均值作为常量基线，其 Pearson 和 Spearman 相关系数无定义。各层 RMSE 的方法间差值以同一组测试变体配对重采样 5,000 次，报告 2.5% 和 97.5% 分位数。区间仅描述固定训练集和模型下测试样本带来的波动。[交叉验证划分](results/cv_folds.csv) · [逐折误差](results/cv_results.csv) · [回归与独立复算](fit.py) · [配对比较](compare_predictions.py)

## Results

| 表征或基线 | 单突变（16） | 双突变（419） | 三突变（2,000） | 四突变（2,000） |
|---|---:|---:|---:|---:|
| 训练均值 | 1.201 | 0.547 | 0.597 | **0.447** |
| 独热编码 | 0.849 | 0.447 | **0.593** | 0.581 |
| 随机 ESM-2 | 0.853 | 0.454 | 0.650 | 0.877 |
| 预训练 ESM-2 | **0.442** | **0.382** | 0.690 | 0.958 |

表中为测试 RMSE，括号内为各层样本数。训练样本包括 60 条单突变、1,672 条双突变，平均适应度为 0.312。独热编码、随机 ESM-2 和预训练 ESM-2 的最优岭系数分别为 100、0.001 和 1。预训练相对随机模型的 RMSE 差从双突变的 −0.072（配对 95% 区间 −0.121 至 −0.024）转为三突变的 +0.039（+0.011 至 +0.067）和四突变的 +0.081（+0.037 至 +0.126）。相对独热编码的差值同样由负转正。[四项评价指标](results/metrics.csv) · [配对差值与区间](results/paired_rmse.csv) · [各测试集标签分布](results/test_fitness.csv) · [所选参数](results/best_parameters.csv)

![图 1，按到野生型的距离分层绘制适应度经验累积分布](results/figures/figure_1_fitness_distribution.png)

**图 1　距离越远，低适应度样本越集中。** 曲线包含各层全部已测变体。野生型的分布在 1 处跃升。双突变到四突变的中位数下降约六倍。在实际四突变测试集中，21.15% 的标签为零，75% 不超过 0.0077。[SVG](results/figures/figure_1_fitness_distribution.svg)

![图 2，四项评价指标随突变距离的变化](results/figures/figure_2_predictive_performance.png)

**图 2　相关性与绝对误差给出不同信息。** 三种表征的 Pearson 相关性均随距离逐层下降。预训练 ESM-2 在三突变层仍有最高的 Pearson *r*（0.447，随机模型 0.435，独热编码 0.416），但 Spearman *ρ* 和两项误差均落后于两种对照。独热编码在四个距离上的 Spearman *ρ* 均最高。四突变层的训练均值基线也优于三种表征的 RMSE 和 MAE。[SVG](results/figures/figure_2_predictive_performance.svg)

![图 3，按模型和距离分面的实测与预测适应度](results/figures/figure_3_observed_predicted.png)

**图 3　外推中出现系统性低估。** 四突变测试集的实测均值为 0.056，预训练模型的预测均值为 −0.547，77.35% 的预测低于零。保留岭回归原始输出，使这种绝对标度偏移在散点图和误差指标中都可见。[SVG](results/figures/figure_3_observed_predicted.svg) · [逐样本预测](results/predictions.csv)

![图 4，各层到野生型的表征余弦距离](results/figures/figure_4_representation_distance.png)

**图 4　预训练改变了到野生型的表征距离。** 在抽取的 6,167 条非野生型序列上，汉明距离与到野生型的余弦距离之间，Spearman *ρ* 在随机和预训练模型中分别为 0.775 和 0.655。四突变的余弦距离中位数从 0.01587 降至 0.00771。两种模型都保留了突变数与表征距离的正关联。[SVG](results/figures/figure_4_representation_distance.svg) · [各层分位数](results/geometry.csv)

## Findings and limitations

预训练提高了同距离留出集上的 Pearson *r*，并降低了相对两种对照的 RMSE 和 MAE；其优势主要出现在训练覆盖的距离。外推时预训练表征没有带来一致的排序或绝对误差优势。表征几何的变化伴随近距离误差改善，却没有伴随远距离误差改善。仅凭到野生型的余弦距离无法判断模型是否学习了折叠稳定性或结合界面的具体机制。

Task 1 的 K=3 岭回归在同层留出与三突变外推间，Pearson *r* 从 0.493 降至 0.203；K=0 的两项结果都接近 1。GB1 三种表征的相关性下降与 K=3 的观察方向一致。不同层的标签方差也有变化，因而 RMSE 不必随距离单调增加。GB1 的结果不能据此换算为 NK 模型中的某个 K 值。[Task 1 岭回归实测指标](../../Fitness_Landscape/NK_Prediction/ridge_results/metrics.csv)

四个变化位点所携带的信息可能被 56 个残基的均值池化稀释，独热编码则直接保留各位点身份。掩码预训练也没有以该筛选的富集值为目标。这些都是可能的解释，本实验未独立操纵池化方式或预训练目标。结论限于一个四位点景观、一次共同划分、一个随机模型种子和线性读出。单突变留出集仅 16 条，且其标签来自经校准的较高覆盖度实验。近零标签密集和较少的高值使 Pearson、秩相关及绝对误差对不同样本敏感。[原始测量与单突变校准](../../raw_data/GB1/README.md)

## 复现

本机可从仓库根目录运行以下 PowerShell 命令，复用 Task 8 的 CUDA 环境和本次安装的分析依赖。在其他已装齐下列包的 Python 3.12 环境中，直接从本目录执行各脚本即可。

```powershell
$rootDir = (Get-Location).Path
$env:PYTHONPATH = "$rootDir/.venv/task10-312;$rootDir/.venv/task8-torch312;$rootDir/.venv/asr-plots312"
$taskPython = "$env:USERPROFILE/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
Set-Location -LiteralPath 'Representation_&_Prediction/GB1_Extrapolation'
& $taskPython prepare.py --out results --seed 42 --cap 2000
& $taskPython embed.py --out results --seed 42 --batch-size 32
& $taskPython fit.py --out results --seed 42
& $taskPython plot.py --out results
& $taskPython compare_predictions.py --out results --seed 42
& $taskPython fit.py --out results --verify-only
```

小规模验证时，将各命令中的输出目录统一改为 `smoke`，并在第一条 Python 命令后加上 `--smoke`。正式实验可通过 `--cap` 调整每个外推层的抽样上限。再次运行表征提取会复用与输入、模型及配置匹配的缓存，中断后可从已完成的分块恢复。

实跑环境为 Python 3.12、PyTorch 2.9.1+cu128、Transformers 4.57.3、NumPy 2.2.6、pandas 2.3.3、SciPy 1.16.3、scikit-learn 1.7.2 和 Matplotlib 3.11.2。在 RTX 3050 Laptop GPU（4 GiB）上，按每批 32 条提取随机和预训练表征，累计分词、前向和回传时间分别为 6.67 秒与 6.54 秒，PyTorch 分配显存峰值分别为 83.75 MiB 与 83.20 MiB。完整提取命令实耗 33.5 秒，包括导入、模型初始化和缓存读写。[表征运行记录](results/embedding_audit.json)

预训练文件的 SHA-256 为 `24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189`，已与发布方的 LFS 记录比对。两个模型参数量相同，随机分支仅从配置构造，词嵌入权重指纹不同。每种表征的 NPZ 文件保存同序的 `variant` 和 `X`。65 条实测序列先行通过全流程测试。正式运行核对了训练折与测试集的互斥性、表征行顺序、原始实验标签，并从 17,740 条已保存预测独立复算了全部 16 行指标。[数据配置](results/data_config.json) · [样本映射](results/samples.csv) · [独热编码](results/onehot.npz) · [随机 ESM-2](results/random.npz) · [预训练 ESM-2](results/pretrained.npz)
