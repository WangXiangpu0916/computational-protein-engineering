"""Materialize the group assignments before any model sees an activity label."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from quality_control import OUT

SPACE = OUT / "representation_space"
PRED = OUT / "functional_prediction"
REPEATS = 10
OUTER = 5
INNER = 4
SEED = 5200


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")


def main():
    ids = read_table(SPACE / "samples.csv")[["row_0based", "Name", "sequence_group_id"]]
    assert ids.Name.is_unique and ids.sequence_group_id.nunique() == 194
    np.testing.assert_array_equal(ids.row_0based, np.arange(195))
    outer_rows, inner_rows = [], []
    for repeat in range(1, REPEATS + 1):
        outer_seed = SEED + repeat
        outer = GroupKFold(n_splits=OUTER, shuffle=True, random_state=outer_seed)
        for fold, (train,test) in enumerate(outer.split(ids, groups=ids.sequence_group_id), 1):
            outer_rows.append(ids.iloc[test].assign(repeat=repeat, outer_fold=fold, outer_seed=outer_seed))
            local = ids.iloc[train]
            inner_seed = SEED + 100 + 10*repeat + fold
            inner = GroupKFold(n_splits=INNER, shuffle=True, random_state=inner_seed)
            for inner_fold, (_,val) in enumerate(inner.split(local, groups=local.sequence_group_id), 1):
                inner_rows.append(local.iloc[val].assign(repeat=repeat, outer_fold=fold,
                                                         inner_fold=inner_fold, inner_seed=inner_seed))
    PRED.mkdir(exist_ok=True)
    pd.concat(outer_rows).sort_values(["repeat","row_0based"]).to_csv(PRED / "outer_splits.csv", index=False)
    pd.concat(inner_rows).sort_values(["repeat","outer_fold","row_0based"]).to_csv(PRED / "inner_splits.csv", index=False)


if __name__ == "__main__":
    main()
