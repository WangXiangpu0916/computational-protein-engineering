from sklearn.ensemble import RandomForestRegressor

if __package__:
    from .landscape_experiment import HERE, run_experiment
else:
    from landscape_experiment import HERE, run_experiment


def main():
    run_experiment(
        RandomForestRegressor(n_estimators=200, random_state=42),
        {"max_features": [0.25, 0.5, 1.0], "min_samples_leaf": [1, 2, 4]},
        ("n_estimators", "random_state"),
        HERE / "random_forest_results",
    )


if __name__ == "__main__":
    main()
