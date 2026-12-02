"""Shared setup for the housing (Idealista) experiment: data, groups, splits.

Used by main_idealista_trees.py and main_idealista_NN.py, so both scripts use
the same data, splits and groups.

Groups: the expert groups (SAFE_GROUPS), none of which contains an unstable
interaction (check_groups), plus one extra group ("others") with every variable
that is not part of an unstable interaction.

Data: <data_path>/{madrid,barcelona,valencia}_clean.csv (default: data/idealista/
in the repository root).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_PATH = str(Path(__file__).resolve().parents[1] / "data" / "idealista")
CITIES = ["madrid", "barcelona", "valencia"]

# Interactions the expert knowledge (LLM, Appendix A) flags as city-dependent.
UNSTABLE_INTERACTIONS = [
    ("DISTANCE_TO_CITY_CENTER", "CONSTRUCTEDAREA"),
    ("PARKINGSPACEPRICE", "DISTANCE_TO_METRO"),
    ("HASGARDEN", "DISTANCE_TO_CITY_CENTER"),
    ("HASSOUTHORIENTATION", "LATITUDE"),
    ("HASLIFT", "FLOORCLEAN"),
]

# Interactions the expert knowledge considers stable across cities.
SAFE_GROUPS = [
    ["DISTANCE_TO_CITY_CENTER", "DISTANCE_TO_MAIN_STREET", "FLOORCLEAN"],
    ["CONSTRUCTEDAREA", "ROOMNUMBER", "BATHNUMBER", "HASPARKINGSPACE",
     "HASSWIMMINGPOOL", "HASGARDEN"],
    ["PARKINGSPACEPRICE", "HASPARKINGSPACE", "ISPARKINGSPACEINCLUDEDINPRICE",
     "DISTANCE_TO_CITY_CENTER", "HASLIFT"],
    ["DISTANCE_TO_METRO", "DISTANCE_TO_MAIN_STREET", "DISTANCE_TO_CITY_CENTER",
     "LATITUDE", "LONGITUDE"],
    ["HASSOUTHORIENTATION", "ROOMNUMBER", "CONSTRUCTEDAREA", "HASGARDEN"],
    ["LATITUDE", "CONSTRUCTEDAREA"],
    ["HASLIFT", "CONSTRUCTEDAREA", "PARKINGSPACEPRICE"],
    ["FLOORCLEAN", "CONSTRUCTEDAREA"],
]

UNSTABLE_VARS = sorted({v for pair in UNSTABLE_INTERACTIONS for v in pair})


def load_cities(data_path=DEFAULT_DATA_PATH):
    """Load the cleaned CSV of every city (same 43 columns in all three)."""
    return {c: pd.read_csv(Path(data_path) / f"{c}_clean.csv") for c in CITIES}


def feature_columns(df):
    return [c for c in df.columns if c not in ("ASSETID", "PRICE")]


def stable_columns(cols):
    """Columns that take part in no unstable interaction (Stable Features model)."""
    return [c for c in cols if c not in UNSTABLE_VARS]


def causal_groups(cols):
    """Groups as column names: [others] + SAFE_GROUPS (others keeps cols order)."""
    return [stable_columns(cols)] + [list(g) for g in SAFE_GROUPS]


def check_groups(groups, unstable=UNSTABLE_INTERACTIONS):
    """Raise if any group contains both variables of an unstable interaction."""
    for g in groups:
        for a, b in unstable:
            if a in g and b in g:
                raise ValueError(f"group {g} contains unstable pair ({a}, {b})")


def unstable_pairs_allowed(groups, unstable=UNSTABLE_INTERACTIONS):
    """Number of unstable interactions whose two variables share some group."""
    return sum(any(a in g and b in g for g in groups) for a, b in unstable)


def to_indices(groups, cols):
    pos = {c: i for i, c in enumerate(cols)}
    return [[pos[c] for c in g] for g in groups]


def make_split(cities, int_city, seed, n_sample=None):
    """Train on the other cities, intervene on `int_city`.

    Returns standardized arrays (scalers fitted on the training split only)
    plus the price scaler, so MAE can also be reported in euros.
    Splits: train/val/test = 64/16/20 of the training cities; the whole
    intervention city is the intervention set. If n_sample is given, each city
    is first subsampled to n_sample rows (as in the NN experiment).
    """
    train_cities = [c for c in CITIES if c != int_city]
    parts = {}
    for c in CITIES:
        df = cities[c]
        if n_sample is not None:
            df = df.sample(n_sample, random_state=seed)
        parts[c] = df
    df = pd.concat([parts[c] for c in train_cities], axis=0)
    df_int = parts[int_city]

    train_val, df_test = train_test_split(df, test_size=0.2, random_state=seed)
    df_train, df_val = train_test_split(train_val, test_size=0.2, random_state=seed)

    cols = feature_columns(df)
    sx, sy = StandardScaler(), StandardScaler()
    sx.fit(df_train[cols].to_numpy())
    sy.fit(df_train[["PRICE"]].to_numpy())

    def xy(d):
        return sx.transform(d[cols].to_numpy()), sy.transform(d[["PRICE"]].to_numpy())

    data = {name: xy(d) for name, d in
            [("train", df_train), ("val", df_val), ("test", df_test),
             ("intervention", df_int)]}
    return data, cols, sy


def duplicate_columns_dag_constraints(groups_idx, arrays):
    """Make groups disjoint by duplicating columns used in more than one group.

    groups_idx: list of lists of column indices. arrays: list of 2D arrays with
    the same columns. Returns (groups over the new column indices, new arrays),
    so the model is exactly sum_k f_k(X_{G_k}).
    """
    n_cols = arrays[0].shape[1]
    extra, used, new_groups = [], set(), []
    for g in groups_idx:
        new_g = []
        for j in g:
            if j in used:
                extra.append(j)
                new_g.append(n_cols + len(extra) - 1)
            else:
                used.add(j)
                new_g.append(j)
        new_groups.append(new_g)
    arrays = [np.hstack([a, a[:, extra]]) for a in arrays]
    return new_groups, arrays
