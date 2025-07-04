import pandas as pd
import numpy as np
import random
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.ensemble import RandomForestRegressor
import itertools

import xgboost

sys.path.append("..")
sys.path.append("/Users/rogerprosrius/projects/phd_CI/src/")

seed = 42
np.random.seed(seed)
random.seed(seed)

# 0. Params and funcs -------------------------------------------------------------
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_path", type=str, default="data/", help="The path to the data folder"
)
args = parser.parse_args()
DATA_PATH = args.data_path + "/idealista/"

metrics_dict = {}
run_rf = False
rep_N = 500


def load_clean_idealista_data(city):

    df = pd.read_csv(DATA_PATH + f"{city}.csv", sep=";")

    df.drop("geometry", axis=1, inplace=True)  # Redundant
    df.drop("UNITPRICE", axis=1, inplace=True)  # Derivable from price
    df.drop("CONSTRUCTIONYEAR", axis=1, inplace=True)  # we have cadconstrucyear

    distance_cols = [x for x in df.columns if "DISTANCE_TO" in x]
    distance_street = [
        x for x in distance_cols if x.split("_")[2] not in ["CITY", "METRO"]
    ][0]
    df.rename(columns={distance_street: "DISTANCE_TO_MAIN_STREET"}, inplace=True)

    df.dropna(inplace=True)
    df.rename(columns={"FLATLOCATIONID": "FLATVIEWSID"}, inplace=True)

    for c in df.columns:
        if c not in ["ASSETID", "FLATVIEWSID"]:
            df[c] = df[c].apply(lambda x: str(x).replace(",", ".")).apply(pd.to_numeric)

    df["FLATVIEWSID"] = df["FLATVIEWSID"].astype(str)
    df["PERIOD"] = df["PERIOD"].astype(str)
    df = pd.get_dummies(df, columns=["FLATVIEWSID", "PERIOD"])

    return df


def duplicate_columns_dag_constraints(dag_edges, df, test_df, test_df2):

    # Convert to df with names
    df = pd.DataFrame(df, columns=[f"X{i}" for i in range(df.shape[1])])
    test_df = pd.DataFrame(test_df, columns=[f"X{i}" for i in range(test_df.shape[1])])
    test_df2 = pd.DataFrame(
        test_df2, columns=[f"X{i}" for i in range(test_df2.shape[1])]
    )

    for i in range(len(dag_edges)):
        for j in range(len(dag_edges[i])):
            dag_edges[i][j] = f"X{dag_edges[i][j]}"

    # Duplicate columns to fit to dag constraints
    used_vars = []
    copies_used = 1
    for i in range(len(dag_edges)):
        for j in range(len(dag_edges[i])):

            if dag_edges[i][j] in used_vars:
                copy_name = dag_edges[i][j] + "constr" + str(copies_used)
                df[copy_name] = df[dag_edges[i][j]].copy()
                test_df[copy_name] = test_df[dag_edges[i][j]].copy()
                test_df2[copy_name] = test_df2[dag_edges[i][j]].copy()
                # X_features.append(copy_name)
                dag_edges[i][j] = copy_name
                copies_used += 1

            else:
                used_vars.append(dag_edges[i][j])

    return dag_edges, df, test_df, test_df2


df_list = []
for _ in range(rep_N):
    print(_)
    # 1. Load data  -----------------------------------------------

    madrid = pd.read_csv(DATA_PATH + "madrid_clean.csv")  # .sample(10000)
    barcelona = pd.read_csv(DATA_PATH + "barcelona_clean.csv")  # .sample(10000)
    valencia = pd.read_csv(DATA_PATH + "valencia_clean.csv")  # .sample(10000)

    df = pd.concat([madrid, barcelona], axis=0)
    df_intervention = valencia

    # First, split the data into train+validation and test sets
    train_val_df, df_test = train_test_split(df, test_size=0.2)

    # Then, split the train+validation set into separate train and validation sets
    df_train, df_val = train_test_split(train_val_df, test_size=0.2)

    print(f"Train DataFrame: {df_train.shape}")
    print(f"Valid DataFrame: {df_val.shape}")
    print(f"Test  DataFrame: {df_test.shape}")
    print(f"Inter Dataframe: {df_intervention.shape}")

    # 2. Prepare Data ----------------------------------------------------------------
    X_train = df_train.drop(["ASSETID", "PRICE"], axis=1)
    Y_train = df_train[["PRICE"]]

    X_val = df_val.drop(["ASSETID", "PRICE"], axis=1)
    Y_val = df_val[["PRICE"]]

    X_test = df_test.drop(["ASSETID", "PRICE"], axis=1)
    Y_test = df_test[["PRICE"]]

    X_test_intervention = df_intervention.drop(["ASSETID", "PRICE"], axis=1)
    Y_test_intervention = df_intervention[["PRICE"]]

    preprocess_X = StandardScaler()
    preprocess_X.fit(X_train.to_numpy())
    preprocess_Y = StandardScaler()
    preprocess_Y.fit(Y_train.to_numpy())

    X_train = preprocess_X.transform(X_train.to_numpy())
    Y_train = preprocess_Y.transform(Y_train.to_numpy())
    X_val = preprocess_X.transform(X_val.to_numpy())
    Y_val = preprocess_Y.transform(Y_val.to_numpy())
    X_test = preprocess_X.transform(X_test.to_numpy())
    Y_test_norm = preprocess_Y.transform(Y_test.to_numpy())
    X_test_intervention = preprocess_X.transform(X_test_intervention.to_numpy())
    Y_test_intervention_norm = preprocess_Y.transform(Y_test_intervention.to_numpy())

    # 3.0 - RF MODELLING ----------
    if run_rf:
        rf = RandomForestRegressor().fit(X_train, Y_train.reshape(1, -1)[0])
        print("Using RF")
        pred_train = rf.predict(X_train).reshape(-1, 1)
        pred_test_norm = rf.predict(X_test).reshape(-1, 1)
        pred_test = preprocess_Y.inverse_transform(pred_test_norm)
        pred_test_intervention_norm = rf.predict(X_test_intervention).reshape(-1, 1)
        pred_test_intervention = preprocess_Y.inverse_transform(
            pred_test_intervention_norm
        )

        # Print train, test, and intervention errors on the same line, rounded to 4 decimals
        metrics = {
            "Train MAE": mean_absolute_error(pred_train, Y_train),
            "Test Norm MAE": mean_absolute_error(pred_test_norm, Y_test_norm),
            "Test MAE": mean_absolute_error(pred_test, Y_test),
            "Int Norm MAE": mean_absolute_error(
                pred_test_intervention_norm, Y_test_intervention_norm
            ),
            "Int MAE": mean_absolute_error(pred_test_intervention, Y_test_intervention),
        }

        # Creating the pandas series
        metrics1 = pd.Series(metrics).round(4)

    # print(mean_absolute_percentage_error(pred_test_intervention, Y_test_intervention))

    # 3.  Modelling ----------------------------------------------------------------

    feature_group_idx = [list(range(X_train.shape[1]))]

    params = {}
    # params["n_estimators"] = 100
    n_estimators = 100

    dmatrix = xgboost.DMatrix(X_train, label=Y_train)
    model = xgboost.train(params, dmatrix, num_boost_round=int(n_estimators))

    print("MODEL tree NORMAL")
    pred_train = model.predict(xgboost.DMatrix(X_train))
    pred_test_norm = model.predict(xgboost.DMatrix(X_test)).reshape(-1, 1)
    pred_test = preprocess_Y.inverse_transform(pred_test_norm)
    pred_test_intervention_norm = model.predict(
        xgboost.DMatrix(X_test_intervention)
    ).reshape(-1, 1)
    pred_test_intervention = preprocess_Y.inverse_transform(pred_test_intervention_norm)

    # Print train, test, and intervention errors on the same line, rounded to 4 decimals
    metrics2 = {
        "Train MAE": f"{mean_absolute_error(pred_train, Y_train):.4f}",
        "Test Norm MAE": f"{mean_absolute_error(pred_test_norm, Y_test_norm):.4f}",
        "Test MAE": f"{mean_absolute_error(pred_test, Y_test):.4f}",
        "Int Norm MAE": f"{mean_absolute_error(pred_test_intervention_norm, Y_test_intervention_norm):.4f}",
        "Int MAE": f"{mean_absolute_error(pred_test_intervention, Y_test_intervention):.4f}",
    }
    metrics2 = pd.Series(metrics2)

    # 3.  Modelling 2 ----------------------------------------------------------------
    city_dependent_interactions = [
        ("DISTANCE_TO_CITY_CENTER", "CONSTRUCTEDAREA"),  #
        ("PARKINGSPACEPRICE", "DISTANCE_TO_METRO"),
        ("HASGARDEN", "DISTANCE_TO_CITY_CENTER"),  #
        ("HASSOUTHORIENTATION", "LATITUDE"),
        ("HASLIFT", "FLOORCLEAN"),  #
    ]

    train_cols = list(df_train.drop(["ASSETID", "PRICE"], axis=1).columns)

    # Replace the column names in dag_edges with their corresponding positions
    city_dependent_interactions_flat = list(
        set([item for sublist in city_dependent_interactions for item in sublist])
    )
    cols_not_in_interactions = list(
        set(train_cols) - set(city_dependent_interactions_flat)
    )
    # feature_group_idx = [list(range(len(cols_not_in_interactions)))]

    safe_interactions_list = [
        [
            "DISTANCE_TO_CITY_CENTER",
            "DISTANCE_TO_MAIN_STREET",
            "FLOORCLEAN",
        ],
        [
            "CONSTRUCTEDAREA",
            "ROOMNUMBER",
            "BATHNUMBER",
            "HASPARKINGSPACE",
            "HASSWIMMINGPOOL",
            "HASGARDEN",
        ],
        [
            "PARKINGSPACEPRICE",
            "HASPARKINGSPACE",
            "ISPARKINGSPACEINCLUDEDINPRICE",
            "DISTANCE_TO_CITY_CENTER",
            "HASLIFT",
        ],
        [
            "DISTANCE_TO_METRO",
            "DISTANCE_TO_MAIN_STREET",
            "DISTANCE_TO_CITY_CENTER",
            "LATITUDE",
            "LONGITUDE",
        ],
        [
            "HASGARDEN",
            "CONSTRUCTEDAREA",
            "HASSWIMMINGPOOL",
        ],
        [
            "HASSOUTHORIENTATION",
            "ROOMNUMBER",
            "CONSTRUCTEDAREA",
            "HASGARDEN",
        ],
        [
            "LATITUDE",
            "DISTANCE_TO_CITY_CENTER",
            "CONSTRUCTEDAREA",
        ],
        [
            "HASLIFT",
            "CONSTRUCTEDAREA",
            "PARKINGSPACEPRICE",
            "DISTANCE_TO_CITY_CENTER",
        ],
        [
            "FLOORCLEAN",
            "CONSTRUCTEDAREA",
            "DISTANCE_TO_CITY_CENTER",
        ],
    ]

    dag_edges = [cols_not_in_interactions] + safe_interactions_list

    final_used_columns = list(set([item for sublist in dag_edges for item in sublist]))
    train_cols = list(df_train.drop(["ASSETID", "PRICE"], axis=1).columns)
    train_cols_dict = {col: idx for idx, col in enumerate(train_cols)}
    final_used_columns_id = [train_cols_dict[col] for col in final_used_columns]

    # Create a mapping from column names to their positions (indices)
    col_position_map = {col: idx for idx, col in enumerate(final_used_columns)}
    feature_group_idx = [[col_position_map[col] for col in edge] for edge in dag_edges]

    # XGBOOST -----
    # Handle variables in more than one group
    feature_group_names, X_train_M2, X_test_M2, X_int_M2 = (
        duplicate_columns_dag_constraints(
            feature_group_idx.copy(),
            X_train.copy(),
            X_test.copy(),
            X_test_intervention.copy(),
        )
    )

    params = {}
    params["interaction_constraints"] = feature_group_names
    # params["n_estimators"] = 100
    n_estimators = 100

    dmatrix = xgboost.DMatrix(X_train_M2, label=Y_train)
    model = xgboost.train(params, dmatrix, num_boost_round=int(n_estimators))

    # print(feature_group_idx)
    print("MODEL XGB CONSTR ISOLATED VARS")
    pred_train = model.predict(xgboost.DMatrix(X_train_M2)).reshape(-1, 1)
    pred_test_norm = model.predict(xgboost.DMatrix(X_test_M2)).reshape(-1, 1)
    pred_test = preprocess_Y.inverse_transform(pred_test_norm)
    pred_test_intervention_norm = model.predict(xgboost.DMatrix(X_int_M2)).reshape(
        -1, 1
    )
    pred_test_intervention = preprocess_Y.inverse_transform(pred_test_intervention_norm)

    # Print train, test, and intervention errors on the same line, rounded to 4 decimals
    metrics35 = {
        "Train MAE": f"{mean_absolute_error(pred_train, Y_train):.4f}",
        "Test Norm MAE": f"{mean_absolute_error(pred_test_norm, Y_test_norm):.4f}",
        "Test MAE": f"{mean_absolute_error(pred_test, Y_test):.4f}",
        "Int Norm MAE": f"{mean_absolute_error(pred_test_intervention_norm, Y_test_intervention_norm):.4f}",
        "Int MAE": f"{mean_absolute_error(pred_test_intervention, Y_test_intervention):.4f}",
    }
    metrics35 = pd.Series(metrics35)

    # 3.  Modelling 3 ----------------------------------------------------------------
    train_cols = list(df_train.drop(["ASSETID", "PRICE"], axis=1).columns)

    # Create a mapping from column names to their positions (indices)
    col_position_map = {col: idx for idx, col in enumerate(train_cols)}
    # Replace the column names in dag_edges with their corresponding positions
    city_dependent_interactions_flat = [
        item for sublist in city_dependent_interactions for item in sublist
    ]
    cols_not_in_interactions = list(
        set(train_cols) - set(city_dependent_interactions_flat)
    )
    ids_X_no_int = [col_position_map[col] for col in cols_not_in_interactions]
    feature_group_idx = [list(range(len(cols_not_in_interactions)))]

    params = {}
    # params["n_estimators"] = 100
    n_estimators = 100

    dmatrix = xgboost.DMatrix(X_train[:, ids_X_no_int], label=Y_train)
    model = xgboost.train(params, dmatrix, num_boost_round=int(n_estimators))

    # print(feature_group_idx)
    print("MODEL NORMAL XGB WITHOUT EDGE VARS (LVL1)")
    pred_train = model.predict(xgboost.DMatrix(X_train[:, ids_X_no_int]))
    pred_test_norm = model.predict(xgboost.DMatrix(X_test[:, ids_X_no_int])).reshape(
        -1, 1
    )
    pred_test = preprocess_Y.inverse_transform(pred_test_norm)
    pred_test_intervention_norm = model.predict(
        xgboost.DMatrix(X_test_intervention[:, ids_X_no_int])
    ).reshape(-1, 1)
    pred_test_intervention = preprocess_Y.inverse_transform(pred_test_intervention_norm)

    # Print train, test, and intervention errors on the same line, rounded to 4 decimals
    metrics4 = {
        "Train MAE": f"{mean_absolute_error(pred_train, Y_train):.4f}",
        "Test Norm MAE": f"{mean_absolute_error(pred_test_norm, Y_test_norm):.4f}",
        "Test MAE": f"{mean_absolute_error(pred_test, Y_test):.4f}",
        "Int Norm MAE": f"{mean_absolute_error(pred_test_intervention_norm, Y_test_intervention_norm):.4f}",
        "Int MAE": f"{mean_absolute_error(pred_test_intervention, Y_test_intervention):.4f}",
    }
    metrics4 = pd.Series(metrics4)

    ################################################################################
    metrics_df = pd.concat([metrics2, metrics35, metrics4], axis=1)
    metrics_df.columns = [
        # "RF",
        "XGB",
        "XGB ISOLATED VARS",
        "XGB FEW VARS",
    ]
    # metrics_df.iloc[[0, 1, 3, 2, 4]]
    df_list.append(metrics_df)

# print(mean_absolute_percentage_error(pred_test_intervention, Y_test_intervention))

from scipy.stats import sem

# print(mean_absolute_percentage_error(pred_test_intervention, Y_test_intervention))
stacked_arrays = np.stack([df.values.astype(float) for df in df_list])
mean_array = np.mean(stacked_arrays, axis=0)
sd_array = sem(stacked_arrays, axis=0)

# Convert the result back to a DataFrame
mean_df = pd.DataFrame(mean_array, columns=df_list[0].columns, index=df_list[0].index)
mean_df.iloc[[0, 1, 3, 2, 4]]
# print(mean_df)
sd_df = pd.DataFrame(sd_array, columns=df_list[0].columns, index=df_list[0].index)
# sd_df.iloc[[0, 1, 3, 2, 4]]


print(mean_df.iloc[[0, 1, 3, 2, 4]].round(3))
print((2 * sd_df.iloc[[0, 1, 3, 2, 4]]).round(3))
