import pandas as pd

import numpy as np
import random
import os
import glob
import math
import pickle
import argparse
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

import sys

sys.path.append("..")

import utils_roguewaves.constants as uc
import utils_roguewaves.data_functions as udf
from feature_groups import FEATURE_GROUPS
from maskNN import maskNNTrainer
import torch
import torch.nn.functional as F

from utils import *
from utils_roguewaves.symbolic_regression import (
    run_symbolic_regression,
    preprocess_symreg,
)

seed = 0
np.random.seed(seed)
random.seed(seed)
# 0. Params and funcs -------------------------------------------------------------
DATA_PATH = "/Users/rogerprosrius/projects/rogue-wave-discovery-main/data/"
# DATA_PATH = "/home/serverci/remote/rogue-wave-discovery/data/"

parser = argparse.ArgumentParser()
parser.add_argument("--FG", type=str)
parser.add_argument(
    "--data_path", type=str, default="data/", help="The path to the data folder"
)
args = parser.parse_args()
FG = args.FG

# FG = "DAG_ICM"
# FG = "UNCONSTRAINED"

subset_execution = False
# subset_execution = True
# run_m2 = True
run_m2 = False
# FG = "DAG_ICM"
# FG = "E18"

MODEL_FEATURE_GROUPS = FEATURE_GROUPS[FG]

MODEL_FEATURES = set()
for grp in MODEL_FEATURE_GROUPS:
    MODEL_FEATURES |= set(grp)
MODEL_FEATURES = list(MODEL_FEATURES)
feature_group_idx = [
    [MODEL_FEATURES.index(feat) for feat in grp] for grp in MODEL_FEATURE_GROUPS
]

metrics_dict = {}

print(feature_group_idx)
# 1. Load Data -------------------------------------------------------------------
infiles = []
validation_infiles = []

for f in sorted(glob.glob(os.path.join(DATA_PATH, "*-agg.parquet"))):
    if any(os.path.basename(f).startswith(s) for s in uc.VALIDATION_STATIONS):
        validation_infiles.append(f)
    else:
        infiles.append(f)

len(infiles), len(validation_infiles)

df_all = udf.read_files(infiles)
df_all = udf.convert_log_features(df_all)
df_all = udf.drop_invalid(df_all, MODEL_FEATURES)
df_all = udf.apply_constraints(df_all, uc.BASE_CONSTRAINTS)

df_all["day_of_year"] = df_all.aggregate_100_start_time.dt.dayofyear
if subset_execution:
    df_all = df_all.sample(int(df_all.shape[0] * 0.1))

# 2. Prepare Data ----------------------------------------------------------------
df_train, df_val = udf.train_test_split(df_all, train_ratio=uc.TRAIN_SIZE)
x_train, y_train = udf.get_model_inputs(df_train, MODEL_FEATURES)
x_val, y_val = udf.get_model_inputs(df_val, MODEL_FEATURES)

preprocess = RobustScaler(quantile_range=(1e-2, 100 - 1e-2))
preprocess.fit(x_train)

x_train = preprocess.transform(x_train)
x_val = preprocess.transform(x_val)

print(
    "\n".join(
        [
            f"train samples: {len(y_train)}",
            f"train base rate: {np.count_nonzero(y_train) / len(y_train)}",
            f"val samples: {len(y_val)}",
            f"val base rate: {np.count_nonzero(y_val) / len(y_val)}",
        ]
    )
)
sub_xy = udf.generate_subsets(df_train, MODEL_FEATURES)
for subset, (sub_x, sub_y) in sub_xy.items():
    sub_x_pre = preprocess.transform(sub_x)
    sub_xy[subset] = (
        np.array(sub_x_pre, dtype="float32"),
        np.array(sub_y, dtype="float32"),
    )

if subset_execution:
    sample_keys = random.sample(list(sub_xy.keys()), 3)
    sub_xy = {k: sub_xy[k] for k in sample_keys}

for subset, (sub_x, sub_y) in sub_xy.items():
    print(f"{subset}: {len(sub_y) / 1e6:.2f}M")

# 3.  Modelling ----------------------------------------------------------------
base_rate = float(y_train.sum()) / len(y_train)
model_layers = [x * 2 for x in uc.MLP_LAYERS]

params = {}
params["layers"] = model_layers
params["epochs"] = uc.EPOCHS
params["learning_rate"] = uc.LEARNING_RATE
params["batch_size"] = 1024
params["base_rate"] = base_rate
params["merge_dim"] = len(feature_group_idx) * model_layers[-1]
params["output_size"] = 1

model = maskNNTrainer(
    x_train,
    y_train.to_numpy().reshape(-1, 1),
    x_val,
    y_val.to_numpy().reshape(-1, 1),
    feature_group_idx,
    params=params,
)
model.train()

pred_train = model.predict(x_train)
pred_val = model.predict(x_val)

metrics_dict["score_nn_train"] = score(pred_train, y_train)
metrics_dict["score_nn_val"] = score(pred_val, y_val)

# 3-2. M2 Modelling ----------------------------------------------------------------

if run_m2:
    base_rate = float(y_train.sum()) / len(y_train)
    single_group_idx = [[x for xs in feature_group_idx for x in xs]]

    params["layers"] = model_layers
    params["epochs"] = uc.EPOCHS
    params["learning_rate"] = uc.LEARNING_RATE
    params["batch_size"] = 1024
    params["base_rate"] = base_rate

    ###########################################
    m2 = maskNNTrainer(
        x_train,
        y_train.to_numpy().reshape(-1, 1),
        x_val,
        y_val.to_numpy().reshape(-1, 1),
        single_group_idx,
        params=params,
    )
    self = model
    ##########################################
    m2.train()

    pred_train = m2.predict(x_train)
    pred_val = m2.predict(x_val)

    metrics_dict["score_m2_train"] = score(pred_train, y_train)
    metrics_dict["score_m2_val"] = score(pred_val, y_val)


# 4-2. Groups Nostre -----------------------------------------------------------
params["epochs"] = 100
score_CI_nn = 0
score_CI_m2 = 0

for subset, (sub_x, sub_y) in sub_xy.items():
    # sub_train_X = []
    # sub_train_Y = []
    # for sub, (x, y) in sub_xy.items():
    #     if sub != subset:
    #         sub_train_X.append(x)
    #         sub_train_Y.append(y)

    # sub_train_X = np.concatenate(sub_train_X, axis=0)
    # sub_train_Y = np.concatenate(sub_train_Y)
    # sub_X_train, sub_X_val, sub_Y_train, sub_Y_val = train_test_split(
    #     sub_train_X, sub_train_Y, test_size=0.4, random_state=42
    # )

    sub_test_X = []
    sub_test_Y = []
    for sub, (x, y) in sub_xy.items():
        if sub != subset:
            sub_test_X.append(x)
            sub_test_Y.append(y)

    sub_test_X = np.concatenate(sub_test_X, axis=0)
    sub_test_Y = np.concatenate(sub_test_Y)
    sub_X_train, sub_X_val, sub_Y_train, sub_Y_val = train_test_split(
        sub_x, sub_y, test_size=0.2, random_state=42
    )

    print(f"4-2 subset: {subset}")
    mg = maskNNTrainer(
        sub_X_train,
        sub_Y_train.reshape(-1, 1),
        sub_X_val,
        sub_Y_val.reshape(-1, 1),
        feature_group_idx,
        params=params,
    )
    mg.train()
    pred_subset = mg.predict(sub_test_X)

    # m2
    if run_m2:
        mg2 = maskNNTrainer(
            sub_X_train,
            sub_Y_train.reshape(-1, 1),
            sub_X_val,
            sub_Y_val.reshape(-1, 1),
            single_group_idx,
            params=params,
        )
        ########
        mg2.train()
        pred_subset_m2 = mg2.predict(sub_test_X)

        score_CI_m2 += score(pred_subset_m2, sub_test_Y)

    # Predict Causal invariance
    score_CI_nn += score(pred_subset, sub_test_Y)


metrics_dict["score_CI_nn"] = score_CI_nn / len(sub_xy)
if run_m2:
    metrics_dict["score_CI_m2"] = score_CI_m2 / len(sub_xy)
# print_metrics(metrics_dict)

# # 5.  Test data ----------------------------------------------------------------
HINDCAST_FEATURES = [
    f.replace("sea_state_dynamic_", "ecmwf_hindcast_").replace(
        "direction_", "ecmwf_hindcast_"
    )
    for f in MODEL_FEATURES
]

df_test = udf.read_files(validation_infiles)
df_test = udf.convert_log_features(df_test)
df_test = udf.drop_invalid(df_test, MODEL_FEATURES + HINDCAST_FEATURES)
df_test["day_of_year"] = df_test.aggregate_100_start_time.dt.dayofyear

x_test, y_test = udf.get_model_inputs(df_test, MODEL_FEATURES)
y_test = y_test.values

x_test = preprocess.transform(x_test.values)

pred_test = model.predict(x_test)
metrics_dict["score_nn_test"] = score(pred_test, y_test)
if run_m2:
    pred_test_m2 = m2.predict(x_test)
    metrics_dict["score_m2_test"] = score(pred_test_m2, y_test)
print(FG)
print_metrics(metrics_dict)
a = metrics_dict
with open(f"metrics_dict_{FG}.pickle", "wb") as handle:
    pickle.dump(a, handle, protocol=pickle.HIGHEST_PROTOCOL)

# 9.  Final results ------------------------------------------------------------
# ### Reporting

from utils import print_metrics
import pickle


def print_metric_dict(FG):

    with open(f"metrics_dict_{FG}.pickle", "rb") as handle:
        b = pickle.load(handle)

    print(FG)
    print_metrics(b)


print_metric_dict("E18")
print_metric_dict("DAG_ICM")
print_metric_dict("UNCONSTRAINED")
print_metric_dict("UNCONSTRAINED_DAG_ICM")
