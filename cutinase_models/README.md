# 角质酶模型

每个模型目录包含运行入口和 `results/`。其中 `*_oof.csv` 保存十次重复五折的折外预测，`*_sensitivity.csv` 保存标签减半及按同源性分组留出的预测。置换对照存放在对应模型的结果目录中，文件名带有 `shuffle`。

| 模型 | 训练入口 | 权重与实验结果 |
| --- | --- | --- |
| Extant-sequence MLM（Extant MLM） | [train.py](extant_mlm/train.py) · [数据准备与复现说明](extant_mlm/README.md) | [extant_mlm/results](extant_mlm/results/) |
| 等预算 MLM | [run.py](budget_mlm/run.py) | [budget_mlm/results](budget_mlm/results/) |
| 系统发育对比学习 | [run.py](phylogenetic_contrast/run.py) | [phylogenetic_contrast/results](phylogenetic_contrast/results/) |
| 全参数活性监督 | [run.py](supervised_full/run.py) | [supervised_full/results](supervised_full/results/) |
| 全参数活性与 MLM 多任务学习 | [run.py](multitask_full/run.py) | [multitask_full/results](multitask_full/results/) |
| Extant MLM 活性监督适配 | [run.py](supervised_adapter/run.py) | [supervised_adapter/results](supervised_adapter/results/) |
| Extant MLM 活性与 MLM 多任务适配 | [run.py](multitask_adapter/run.py) | [multitask_adapter/results](multitask_adapter/results/) |

**单模型运行。** 在对应模型目录执行 `python run.py`。等预算 MLM 和系统发育对比模型由此训练家族编码器。两者在活性数据上的折外评估使用[冻结编码器评估脚本](pet_activity/objectives/frozen.py)，分别传入 `budget_mlm` 或 `phylo phylo_shuffle`，Extant MLM 传入 `mlm`。四种功能模型的 `run.py` 默认运行主交叉验证，`--sensitivity` 运行补充划分，`--final-models` 用全部记录拟合最终权重。两种适配器加载时还需要 [Extant MLM 基座权重](extant_mlm/results/best.pt)。

**跨模型比较。** 数据质控、共用划分、训练实现和绘图脚本由各模型共用。要从已保存的预测重建比较图，在 `pet_activity/objectives/` 运行 `python analyze.py`，再在 `pet_activity/` 运行 `python plot_functional_prediction.py`。[训练目标对照报告](pet_activity/objectives/README.md) · [跨模型指标](pet_activity/objectives/results/) · [总体性能图](pet_activity/figures/activity_prediction_performance.svg)
