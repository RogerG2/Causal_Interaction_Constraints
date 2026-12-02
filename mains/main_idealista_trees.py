"""Housing experiment, XGBoost (Table 6).

Train on two cities, evaluate in-distribution (test split of those cities) and
under intervention (the third city). Models (XGBoost defaults, 100 rounds):
- Unconstrained:            all features
- Interaction Constraints:  all features, groups = [others] + expert groups
                            (shared variables duplicated, see
                            duplicate_columns_dag_constraints)
- Random Groups:            all features, the causal groups with the feature
                            names randomly permuted (same number, sizes and
                            overlaps; new permutation per rep), a
                            capacity-matched non-causal control
- Stable Features:          only features in no unstable interaction

Per repetition only the random train/val/test split changes (XGBoost with
default parameters is deterministic given the data). Repetition r uses seed
--seed + r, shared by all models (paired design). With --tag, per-repetition
results go to results/housing_xgb/<tag>.csv (long format).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import mean_absolute_error

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parent))
from experiment_utils import save_reps, summary_table, paired_table, random_groups  # noqa: E402
from housing_setup import (CITIES, DEFAULT_DATA_PATH, load_cities, causal_groups,  # noqa: E402
                           check_groups, stable_columns, to_indices, make_split,
                           duplicate_columns_dag_constraints, unstable_pairs_allowed)

parser = argparse.ArgumentParser()
parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
parser.add_argument("--n_reps", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--int_city", type=str, default="valencia",
                    choices=CITIES + ["all"],
                    help="held-out (intervention) city; 'all' = leave-one-city-out")
parser.add_argument("--n_sample", type=int, default=None,
                    help="subsample each city to this many rows (default: all)")
parser.add_argument("--n_rounds", type=int, default=100)
parser.add_argument("--tag", type=str, default=None)
args = parser.parse_args()

XGB_PARAMS = {}  # XGBoost defaults


def fit_predict(X_train, y_train, X_eval, seed, constraints=None):
    params = dict(XGB_PARAMS, seed=seed)
    if constraints is not None:
        # string form: xgboost 1.7 maps list-form constraints through feature
        # names, so integer column indices must be passed as a string
        params["interaction_constraints"] = str(constraints)
    t0 = time.perf_counter()
    model = xgboost.train(params, xgboost.DMatrix(X_train, label=y_train),
                          num_boost_round=args.n_rounds)
    fit_time = time.perf_counter() - t0
    return {k: model.predict(xgboost.DMatrix(X)).reshape(-1, 1)
            for k, X in X_eval.items()}, fit_time


cities = load_cities(args.data_path)
int_cities = CITIES if args.int_city == "all" else [args.int_city]

records = []
for int_city in int_cities:
    for rep in range(args.n_reps):
        seed = args.seed + rep
        data, cols, sy = make_split(cities, int_city, seed, args.n_sample)
        X_train, y_train = data["train"]
        evals = ("train", "test", "intervention")

        groups = causal_groups(cols)
        check_groups(groups)
        g_idx, arrs = duplicate_columns_dag_constraints(
            to_indices(groups, cols), [data[k][0] for k in evals])
        # random control: rng seeded only by the rep seed, so the NN script
        # draws the same grouping for the same seed
        rand_groups = random_groups(groups, cols, np.random.default_rng(seed))
        r_idx, r_arrs = duplicate_columns_dag_constraints(
            to_indices(rand_groups, cols), [data[k][0] for k in evals])
        n_unstable_rand = unstable_pairs_allowed(rand_groups)
        stable_idx = to_indices([stable_columns(cols)], cols)[0]

        models = {
            "Unconstrained": ({k: data[k][0] for k in evals}, None),
            "Interaction Constraints": (dict(zip(evals, arrs)), g_idx),
            "Random Groups": (dict(zip(evals, r_arrs)), r_idx),
            "Stable Features": ({k: data[k][0][:, stable_idx] for k in evals}, None),
        }
        for name, (Xs, constraints) in models.items():
            preds, fit_time = fit_predict(Xs["train"], y_train, Xs, seed, constraints)
            base = dict(rep=rep, seed=seed, model=name, int_city=int_city)
            for split in evals:
                y = data[split][1]
                records.append(dict(base, split=split, metric="MAE_norm",
                                    value=mean_absolute_error(y, preds[split])))
                if split != "train":
                    records.append(dict(base, split=split, metric="MAE_eur",
                                        value=mean_absolute_error(
                                            sy.inverse_transform(y),
                                            sy.inverse_transform(preds[split]))))
            records.append(dict(base, split="train", metric="fit_time_s", value=fit_time))
            if name == "Random Groups":
                records.append(dict(base, split="train", metric="n_unstable_pairs",
                                    value=n_unstable_rand))
        print(f"{int_city} rep {rep} done", flush=True)
        if args.tag and (rep + 1) % 50 == 0:  # checkpoint for long runs
            save_reps(records, "housing_xgb", f"{args.tag}_partial", overwrite=True)

df = pd.DataFrame.from_records(records)
if args.tag:
    save_reps(records, "housing_xgb", args.tag)

pd.set_option("display.width", 200)
for int_city, d in df.groupby("int_city", sort=False):
    print(f"\n=== intervention city: {int_city} ===")
    print(summary_table(d, metric="MAE_norm").round(4).to_string(index=False))
    print(summary_table(d, metric="fit_time_s").round(3).to_string(index=False))
    if d.rep.nunique() > 1:
        print("Paired intervention MAE_norm vs Unconstrained:")
        print(paired_table(d, "intervention", "Unconstrained",
                           ["Interaction Constraints", "Random Groups", "Stable Features"],
                           metric="MAE_norm").to_string(index=False))
