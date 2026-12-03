"""Locations of model-specific results used by the joint activity comparison."""
from pathlib import Path

STUDY = Path(__file__).resolve().parent
MODELS = STUDY.parents[1]
FOLDERS = {
    "mlm": "extant_mlm",
    "budget_mlm": "budget_mlm",
    "phylo": "phylogenetic_contrast",
    "phylo_shuffle": "phylogenetic_contrast",
    "scratch_supervised": "supervised_full",
    "scratch_shuffle": "supervised_full",
    "scratch_multitask": "multitask_full",
    "supervised": "supervised_adapter",
    "supervised_shuffle": "supervised_adapter",
    "multitask": "multitask_adapter",
}


def results_for(model):
    if model in ("ohe", "random"):
        return STUDY / "results"
    return MODELS / FOLDERS[model] / "results"


def predictions_for(model, kind):
    return results_for(model) / f"{model}_{kind}.csv"
