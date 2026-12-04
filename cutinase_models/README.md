# Cutinase models

Each model directory contains a training script and a `results/` directory. The `*_oof.csv` files contain out-of-fold predictions from ten repeats of five-fold cross-validation. The `*_sensitivity.csv` files contain predictions from experiments that halve the number of training labels or hold out groups of homologous sequences. Files with `shuffle` in their names contain results for the corresponding permutation controls.

| Model | Training script | Weights and results |
| --- | --- | --- |
| Extant-sequence masked language model (Extant MLM) | [train.py](extant_mlm/train.py) · [Data preparation and reproduction instructions](extant_mlm/README.md) | [extant_mlm/results](extant_mlm/results/) |
| Matched-budget MLM | [run.py](budget_mlm/run.py) | [budget_mlm/results](budget_mlm/results/) |
| Phylogenetic contrastive learning | [run.py](phylogenetic_contrast/run.py) | [phylogenetic_contrast/results](phylogenetic_contrast/results/) |
| Full-encoder activity supervision | [run.py](supervised_full/run.py) | [supervised_full/results](supervised_full/results/) |
| Full-encoder multitask learning with activity and MLM | [run.py](multitask_full/run.py) | [multitask_full/results](multitask_full/results/) |
| Extant MLM adapter with activity supervision | [run.py](supervised_adapter/run.py) | [supervised_adapter/results](supervised_adapter/results/) |
| Extant MLM adapter with activity and MLM | [run.py](multitask_adapter/run.py) | [multitask_adapter/results](multitask_adapter/results/) |

**Running individual models.** In directories with a `run.py` entry point, run `python run.py`. For the matched-budget MLM and phylogenetic contrastive models, this trains the family encoder. To evaluate out-of-fold activity predictions, run the [frozen-encoder evaluation script](pet_activity/objectives/frozen.py) with `budget_mlm` for the matched-budget MLM, `phylo phylo_shuffle` for the phylogenetic model and its control, or `mlm` for the Extant MLM. For the four activity-trained models, `run.py` runs the main cross-validation by default. Use `--sensitivity` for the supplementary splits or `--final-models` to fit the final weights on all records. Both adapters also require the [Extant MLM base weights](extant_mlm/results/best.pt) when loaded.

**Comparing models.** The models share data quality checks, cross-validation splits, training code and plotting scripts. To regenerate the comparison figures from saved predictions, run `python analyze.py` in `pet_activity/objectives/`, then `python plot_functional_prediction.py` in `pet_activity/`. [Training objective comparison](pet_activity/objectives/README.md) · [Cross-model metrics](pet_activity/objectives/results/) · [Overall performance figure](pet_activity/figures/activity_prediction_performance.svg)
