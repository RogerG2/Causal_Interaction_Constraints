"""Housing experiment, masked neural network (Table 7).

Train on two cities, evaluate in-distribution (test split of those cities) and
under intervention (the third city). Each city is subsampled to --n_sample rows
per repetition (10,000) to keep the cost down.
Models (maskNNTrainer, same hyperparameters for all):
- Unconstrained:            all features, one group
- Interaction Constraints:  all features, groups = [others] + expert groups
                            (overlapping masks, no column duplication needed)
- Random Groups:            the causal groups with the feature names randomly
                            permuted (same number, sizes and overlaps; new
                            permutation per rep, identical to the XGBoost
                            script for the same seed)
- Stable Features:          only features in no unstable interaction

Per repetition the city subsample, the train/val/test split and the network
initialisation change (seed --seed + r for numpy, random and torch); all four
models share them (paired design). With --tag, per-repetition results go to
results/housing_nn/<tag>.csv (long format).
"""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parent))
from maskNN import maskNNTrainer  # noqa: E402
from experiment_utils import save_reps, summary_table, paired_table, random_groups  # noqa: E402
from housing_setup import (CITIES, DEFAULT_DATA_PATH, load_cities, causal_groups,  # noqa: E402
                           check_groups, stable_columns, to_indices, make_split,
                           unstable_pairs_allowed)

parser = argparse.ArgumentParser()
parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
parser.add_argument("--n_reps", type=int, default=500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--int_city", type=str, default="valencia", choices=CITIES,
                    help="held-out (intervention) city")
parser.add_argument("--n_sample", type=int, default=10000,
                    help="rows sampled per city in each repetition")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--tag", type=str, default=None)
args = parser.parse_args()

LAYERS = (80, 80)
NN_PARAMS = dict(layers=LAYERS, epochs=args.epochs, learning_rate=0.0006,
                 batch_size=512, output_size=1, loss="mse", astro=False,
                 merge_dim=LAYERS[-1], regression=True)


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def fit_predict(X_train, y_train, X_val, y_val, X_eval, groups_idx, seed):
    set_seed(seed)  # same initialisation stream for every model in the rep
    t0 = time.perf_counter()
    model = maskNNTrainer(X_train, y_train, X_val, y_val, groups_idx,
                          params=dict(NN_PARAMS))
    model.train()
    fit_time = time.perf_counter() - t0
    return {k: model.predict(X) for k, X in X_eval.items()}, fit_time


cities = load_cities(args.data_path)
int_city = args.int_city

records = []
for rep in range(args.n_reps):
    seed = args.seed + rep
    data, cols, sy = make_split(cities, int_city, seed, args.n_sample)
    evals = ("train", "test", "intervention")
    all_idx = list(range(len(cols)))

    groups = causal_groups(cols)
    check_groups(groups)
    # same rng as the XGBoost script -> same random grouping for the same seed
    rand_groups = random_groups(groups, cols, np.random.default_rng(seed))
    n_unstable_rand = unstable_pairs_allowed(rand_groups)
    stable_idx = to_indices([stable_columns(cols)], cols)[0]

    # name -> (column subset, groups over that subset)
    models = {
        "Unconstrained": (all_idx, [all_idx]),
        "Interaction Constraints": (all_idx, to_indices(groups, cols)),
        "Random Groups": (all_idx, to_indices(rand_groups, cols)),
        "Stable Features": (stable_idx, [list(range(len(stable_idx)))]),
    }
    for name, (sub, g_idx) in models.items():
        Xs = {k: data[k][0][:, sub] for k in evals}
        preds, fit_time = fit_predict(Xs["train"], data["train"][1],
                                      data["val"][0][:, sub], data["val"][1],
                                      Xs, g_idx, seed)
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
        save_reps(records, "housing_nn", f"{args.tag}_partial", overwrite=True)

df = pd.DataFrame.from_records(records)
if args.tag:
    save_reps(records, "housing_nn", args.tag)

pd.set_option("display.width", 200)
print(f"\n=== intervention city: {int_city} ===")
print(summary_table(df, metric="MAE_norm").round(4).to_string(index=False))
print(summary_table(df, metric="fit_time_s").round(3).to_string(index=False))
if df.rep.nunique() > 1:
    print("Paired intervention MAE_norm vs Unconstrained:")
    print(paired_table(df, "intervention", "Unconstrained",
                       ["Interaction Constraints", "Random Groups", "Stable Features"],
                       metric="MAE_norm").to_string(index=False))
