"""Example 1 (Table 1): spurious A x B interaction.

DGP (training):      A ~ N(0,1);  Y = 3A + N(0,1);  B = 2Y + N(0,1)
Intervention:        B's mechanism changes: B = beta_int * Y + N(0,1),
                     beta_int ~ N(0,2) drawn once per repetition.
                     P(Y|A) is unchanged, so the A-only model is the stable one.
(numpy's normal(loc, scale) -> second argument is the standard deviation)

Models (all gradient-boosted XGBoost, default hyperparameters, 100 rounds):
- Unconstrained:            features A, B
- Interaction Constraints:  features A, B, interaction_constraints [[A], [B]]
- Stable Features:          feature A only

Repetition r uses seed --seed + r, shared by all models (paired design). With
--tag, per-repetition results go to results/ex1/<tag>.csv (long format).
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
parser.add_argument("--n_reps", type=int, default=200)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--n_rounds", type=int, default=100, help="boosting rounds")
parser.add_argument("--tag", type=str, default=None, help="results file name")
args = parser.parse_args()

N_SAMPLES = 500
N_INT = N_SAMPLES // 5
B_NOISE_SD = 1.0
XGB_PARAMS = {}  # XGBoost defaults (as in the housing experiment)
N_ROUNDS = args.n_rounds

MODELS = {
    "Unconstrained": (["A", "B"], None),
    "Interaction Constraints": (["A", "B"], [["A"], ["B"]]),
    "Stable Features": (["A"], None),
}


def generate(rng, n, beta_int=None):
    A = rng.normal(0, 1, n)
    Y = 3 * A + rng.normal(0, 1, n)
    beta_B = 2 if beta_int is None else beta_int
    B = beta_B * Y + rng.normal(0, B_NOISE_SD, n)
    return pd.DataFrame({"A": A, "B": B}), Y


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
    beta_int = rng.normal(0, 2)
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
    save_reps(records, "ex1", args.tag)

pd.set_option("display.width", 200)
print(summary_table(df, metric="MSE").round(3).to_string(index=False))
print("\nPaired intervention MSE vs Unconstrained (diff = model - Unconstrained):")
print(paired_table(df, "intervention", "Unconstrained",
                   ["Interaction Constraints", "Stable Features"],
                   metric="MSE").round(4).to_string(index=False))
