from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 42


def split_layer(indices, rng):
    shuffled = rng.permutation(indices)
    n_train = len(shuffled) * 4 // 5
    return shuffled[:n_train], shuffled[n_train:]


def make_cv_test_fold(train_distance, seed):
    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    test_fold = np.empty(len(train_distance), dtype=np.int8)
    for fold, (_, validation) in enumerate(splitter.split(train_distance, train_distance)):
        test_fold[validation] = fold
    return test_fold


if __name__ == "__main__":
    with np.load(RESULTS / "encoded_landscapes.npz") as data:
        distance = data["hamming_distance"]
        row_index = data["row_index"]
    if distance.shape != row_index.shape or not np.array_equal(
        row_index, np.arange(len(distance))
    ):
        raise ValueError("Expected one Hamming distance per consecutive feature row")

    rng = np.random.default_rng(SEED)
    train_m1, test_m1 = split_layer(row_index[distance == 1], rng)
    train_m2, test_m2 = split_layer(row_index[distance == 2], rng)
    train_idx = np.concatenate([train_m1, train_m2])
    interp_test_idx = np.concatenate([test_m1, test_m2])
    extrap_test_idx = row_index[distance == 3]

    # Exact coverage also rules out duplicate rows within or between splits.
    in_domain = np.sort(np.concatenate([train_idx, interp_test_idx]))
    if not np.array_equal(in_domain, np.flatnonzero(np.isin(distance, [1, 2]))):
        raise ValueError("Train and interpolation splits must partition M1 and M2")
    if not np.array_equal(extrap_test_idx, np.flatnonzero(distance == 3)):
        raise ValueError("Extrapolation split must contain every M3 row exactly once")

    output = RESULTS / "landscape_splits.npz"
    np.savez_compressed(
        output,
        seed=SEED,
        train_idx=train_idx,
        cv_test_fold=make_cv_test_fold(distance[train_idx], SEED),
        interp_test_idx=interp_test_idx,
        extrap_test_idx=extrap_test_idx,
    )
    print(
        f"Saved {len(train_idx)} train, {len(interp_test_idx)} interpolation and "
        f"{len(extrap_test_idx)} extrapolation indices to {output}"
    )
