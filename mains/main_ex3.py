"""Example 3 (Table 4): a variable shared by a stable and an unstable mechanism.

DGP (training):  A, B, C ~ N(0,1);  Y = 3A + 2C + 3AB + 3BC + N(0,1)
Intervention:    the A x B coefficient changes: Y = 3A + 2C + beta_int*AB + 3BC + N(0,2),
                 beta_int ~ N(-3,1) drawn once per repetition.
(numpy's normal(loc, scale) -> second argument is the standard deviation)

Models (all gradient-boosted XGBoost, default hyperparameters, 100 rounds):
- Unconstrained:            A, B, C
- Interaction Constraints:  A, B, C with interaction_constraints [[A], [B, C]]
- Stable Features:          C only

Repetition r uses seed --seed + r, shared by all models (paired design). With
--tag, per-repetition results go to results/ex3/<tag>.csv (long format).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parents[1]))
from experiment_utils import save_reps, summary_table, paired_table  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--n_reps", type=int, default=100)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--beta_int_mean", type=float, default=-3.0)
parser.add_argument("--n_rounds", type=int, default=100, help="boosting rounds")
parser.add_argument("--tag", type=str, default=None, help="results file name")
args = parser.parse_args()

N_SAMPLES = 500
N_INT = N_SAMPLES // 5
XGB_PARAMS = {}  # XGBoost defaults (as in the housing experiment)
N_ROUNDS = args.n_rounds

MODELS = {
    "Unconstrained": (["A", "B", "C"], None),
    "Interaction Constraints": (["A", "B", "C"], [["A"], ["B", "C"]]),
    "Stable Features": (["C"], None),
}


def generate(rng, n, beta_int=None):
    A, B, C = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
    if beta_int is None:
        Y = 3 * A + 2 * C + 3 * A * B + 3 * B * C + rng.normal(0, 1, n)
    else:
        Y = 3 * A + 2 * C + beta_int * A * B + 3 * B * C + rng.normal(0, 2, n)
    return pd.DataFrame({"A": A, "B": B, "C": C}), Y


def fit_predict(feats, constraints, X_train, y_train, X_eval_list, seed):
    params = dict(XGB_PARAMS, seed=seed)
    if constraints is not None:
        params["interaction_constraints"] = constraints
    t0 = time.perf_counter()
    model = xgboost.train(params, xgboost.DMatrix(X_train[feats], label=y_train),
                          num_boost_round=N_ROUNDS)
    fit_time = time.perf_counter() - t0
    return [model.predict(xgboost.DMatrix(X[feats])) for X in X_eval_list], fit_time


records = []
for rep in range(args.n_reps):
    seed = args.seed + rep
    rng = np.random.default_rng(seed)
    X, y = generate(rng, N_SAMPLES)
    beta_int = rng.normal(args.beta_int_mean, 1)
    X_i, y_i = generate(rng, N_INT, beta_int=beta_int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )
    for name, (feats, constraints) in MODELS.items():
        (p_test, p_int), fit_time = fit_predict(
            feats, constraints, X_train, y_train, [X_test, X_i], seed
        )
        base = dict(rep=rep, seed=seed, model=name, beta_int=beta_int)
        records += [
            dict(base, split="test", metric="MSE", value=mean_squared_error(y_test, p_test)),
            dict(base, split="intervention", metric="MSE", value=mean_squared_error(y_i, p_int)),
            dict(base, split="train", metric="fit_time_s", value=fit_time),
        ]

df = pd.DataFrame.from_records(records)
if args.tag:
    save_reps(records, "ex3", args.tag)

pd.set_option("display.width", 200)
print(summary_table(df, metric="MSE").round(3).to_string(index=False))
print("\nPaired intervention MSE vs Unconstrained (diff = model - Unconstrained):")
print(paired_table(df, "intervention", "Unconstrained",
                   ["Interaction Constraints", "Stable Features"],
                   metric="MSE").round(4).to_string(index=False))
