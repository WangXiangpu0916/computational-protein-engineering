"""Paired RMSE differences over held-out variants, conditional on the fitted models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def compare(predictions, seed=42, draws=5000):
    rng = np.random.default_rng(seed)
    rows = []
    for distance, group in predictions.groupby("distance", sort=True):
        table = group.pivot(index=["variant", "y_true"], columns="model", values="y_pred")
        models = ["pretrained", "random", "onehot"]
        error2 = (table[models].to_numpy() - table.index.get_level_values("y_true").to_numpy()[:, None]) ** 2
        assert np.isfinite(error2).all()
        rmse = np.sqrt(error2.mean(axis=0))
        differences = []
        for start in range(0, draws, 100):
            indices = rng.integers(len(table), size=(min(100, draws-start), len(table)))
            sampled = np.sqrt(error2[indices].mean(axis=1))
            differences.append(sampled[:, :1] - sampled[:, 1:])
        lower, upper = np.quantile(np.concatenate(differences), [0.025, 0.975], axis=0)
        for i, control in enumerate(models[1:]):
            rows.append(dict(distance=distance, n=len(table), control=control,
                             pretrained_minus_control_rmse=rmse[0] - rmse[i + 1],
                             lower_95=lower[i], upper_95=upper[i], seed=seed, draws=draws))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    predictions = pd.read_csv(args.out / "predictions.csv", float_precision="round_trip")
    differences = compare(predictions, args.seed)
    rmse = pd.read_csv(args.out / "metrics.csv").pivot(index="distance", columns="model", values="rmse")
    for row in differences.itertuples():
        expected = rmse.at[row.distance, "pretrained"] - rmse.at[row.distance, row.control]
        np.testing.assert_allclose(row.pretrained_minus_control_rmse, expected, atol=1e-12)
    differences.to_csv(args.out / "paired_rmse.csv", index=False)
