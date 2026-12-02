import numpy as np
from sklearn.linear_model import Ridge

if __package__:
    from .landscape_experiment import HERE, run_experiment
else:
    from landscape_experiment import HERE, run_experiment

OUTPUT = HERE / "ridge_results"
ALPHAS = np.logspace(-6, 3, 10)


def main():
    run_experiment(
        Ridge(fit_intercept=True, solver="svd"),
        {"alpha": ALPHAS},
        ("fit_intercept", "solver"),
        OUTPUT,
    )


if __name__ == "__main__":
    main()
