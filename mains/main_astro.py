import pandas as pd

import numpy as np
import random
import sys

sys.path.append("..")
sys.path.append("/Users/rogerprosrius/projects/phd_CI/src/hypothesis_3/anon_clean/")


import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from maskNN import maskNNTrainer
import torch
import torch.nn.functional as F

from utils import *

seed = 42
np.random.seed(seed)
random.seed(seed)

rep_N = 100
# 0. Params and funcs -------------------------------------------------------------
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_path", type=str, default="data/", help="The path to the data folder"
)
args = parser.parse_args()
DATA_PATH = args.data_path + "/astro_data/"
metrics_dict = {}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


train_MAE_constr = []
test_MAE_constr = []
int_MAE_constr = []
train_MAE = []
test_MAE = []
int_MAE = []
for _ in range(rep_N):
    # 1. Load Data -------------------------------------------------------------------
    df = pd.read_csv(DATA_PATH + "astro_data.csv")
    n_vars_group = 6

    df_train = df[:1000]
    df_val = df[1000:1200]
    df_test = df[1200:]
    # 2. Prepare Data ----------------------------------------------------------------
    X_train = df_train[[c for c in df.columns if "_X_" in c]]
    Y_train = df_train[[c for c in df.columns if "_Y_" in c]]

    X_val = df_val[[c for c in df.columns if "_X_" in c]]
    Y_val = df_val[[c for c in df.columns if "_Y_" in c]]

    X_test = df_test[[c for c in df.columns if "_X_" in c]]
    Y_test = df_test[[c for c in df.columns if "_Y_" in c]]

    # Put Mars inside the sun
    X_test_intervention = X_test.copy()
    Y_test_intervention = Y_test.copy()

    p1 = "ve"

    X_test_intervention.loc[:, [c for c in X_train.columns if p1 in c]] = 0
    Y_test_intervention.loc[:, [c for c in Y_train.columns if p1 in c]] = 0

    bint = [x != 0 for x in Y_test_intervention.iloc[0]]

    preprocess = StandardScaler()
    preprocess.fit(df[[c for c in df.columns if "_X_" in c]].to_numpy())

    X_train = preprocess.transform(X_train.to_numpy())
    Y_train = preprocess.transform(Y_train.to_numpy())
    X_val = preprocess.transform(X_val.to_numpy())
    Y_val = preprocess.transform(Y_val.to_numpy())
    X_test = preprocess.transform(X_test.to_numpy())
    Y_test = preprocess.transform(Y_test.to_numpy())
    X_test_intervention = preprocess.transform(X_test_intervention.to_numpy())
    Y_test_intervention = preprocess.transform(Y_test_intervention.to_numpy())

    # 3.  Modelling ----------------------------------------------------------------
    feature_group_idx = [
        list(range(i, i + n_vars_group))
        for i in range(0, X_train.shape[1], n_vars_group)
    ]
    model_layers = (32, 16, int(Y_train.shape[1] / len(feature_group_idx)))
    # model_layers = (64, 64, 64)

    params = {}
    params["layers"] = model_layers
    params["epochs"] = 100
    params["learning_rate"] = 0.0001
    params["batch_size"] = 16
    params["output_size"] = Y_train.shape[1]
    params["loss"] = "mse"
    params["astro"] = False
    params["merge_dim"] = len(feature_group_idx) * model_layers[-1]
    params["regression"] = True

    model = maskNNTrainer(
        X_train,
        Y_train,
        # X_train,
        # Y_train,
        X_val,
        Y_val,
        feature_group_idx,
        params=params,
    )

    model.train()

    pred_train = model.predict(X_train)

    train_MAE_constr.append(mean_absolute_error(pred_train, Y_train))
    pred_test = model.predict(X_test)
    test_MAE_constr.append(mean_absolute_error(pred_test[:, bint], Y_test[:, bint]))

    pred_test_intervention = model.predict(X_test_intervention)

    int_MAE_constr.append(
        mean_absolute_error(
            pred_test_intervention[:, bint], Y_test_intervention[:, bint]
        )
    )

    # 3.  Modelling 2 ----------------------------------------------------------------

    params = {}
    params["layers"] = model_layers
    params["epochs"] = 100
    params["learning_rate"] = 0.0001
    params["batch_size"] = 16
    params["output_size"] = Y_train.shape[1]
    params["loss"] = "mse"
    params["merge_dim"] = len(feature_group_idx) * model_layers[-1]
    params["regression"] = True

    feature_group_idx = [list(range(X_train.shape[1]))]
    model = maskNNTrainer(
        X_train,
        Y_train,
        # X_train,
        # Y_train,
        X_val,
        Y_val,
        feature_group_idx,
        params=params,
    )

    model.train()

    pred_train = model.predict(X_train)
    train_MAE.append(mean_absolute_error(pred_train, Y_train))
    pred_test = model.predict(X_test)
    test_MAE.append(mean_absolute_error(pred_test[:, bint], Y_test[:, bint]))
    pred_test_intervention = model.predict(X_test_intervention)
    int_MAE.append(
        mean_absolute_error(
            pred_test_intervention[:, bint], Y_test_intervention[:, bint]
        )
    )

from scipy.stats import sem

print(f"train MAE: {np.mean(train_MAE):.4f} ± {sem(train_MAE):.4f}")
print(f"test MAE: {np.mean(test_MAE):.4f} ± {sem(test_MAE):.4f}")
print(f"int MAE: {np.mean(int_MAE):.4f} ± {sem(int_MAE):.4f}")

print(
    f"train MAE constr: {np.mean(train_MAE_constr):.4f} ± {sem(train_MAE_constr):.4f}"
)
print(f"test MAE constr: {np.mean(test_MAE_constr):.4f} ± {sem(test_MAE_constr):.4f}")
print(f"int MAE constr: {np.mean(int_MAE_constr):.4f} ± {sem(int_MAE_constr):.4f}")
