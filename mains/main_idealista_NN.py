import pandas as pd
import numpy as np
import random
import sys

sys.path.append("..")


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
import itertools

from maskNN import maskNNTrainer


seed = 0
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
run_rf = True
rep_N = 500


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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


df_list = []
for _ in range(rep_N):
    print(_)
    # 1. Load data  -----------------------------------------------
    madrid = pd.read_csv(DATA_PATH + "madrid_clean.csv").sample(10000)
    barcelona = pd.read_csv(DATA_PATH + "barcelona_clean.csv").sample(10000)
    valencia = pd.read_csv(DATA_PATH + "valencia_clean.csv").sample(10000)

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

    # 3.  Modelling ----------------------------------------------------------------
    model_layers = (80, 80)

    feature_group_idx = [list(range(X_train.shape[1]))]

    params = {}
    params["layers"] = model_layers
    params["epochs"] = 50
    params["learning_rate"] = 0.0006
    params["batch_size"] = 512
    params["output_size"] = Y_train.shape[1]
    params["loss"] = "mse"
    params["astro"] = False
    params["merge_dim"] = model_layers[-1]
    params["regression"] = True

    # model = groupNNTrainer(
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

    # print(feature_group_idx)
    print("MODEL NN NORMAL")
    print(count_parameters(model.model))
    pred_train = model.predict(X_train)
    pred_test_norm = model.predict(X_test)
    pred_test = preprocess_Y.inverse_transform(pred_test_norm)
    pred_test_intervention_norm = model.predict(X_test_intervention)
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

    # dag_edges = FEATURE_GROUPS["LLMDISCOVERY2"]
    train_cols = list(df_train.drop(["ASSETID", "PRICE"], axis=1).columns)

    all_combinations = list(itertools.product(*city_dependent_interactions))
    # len(all_combinations)

    city_dependent_interactions_flat = [
        item for sublist in city_dependent_interactions for item in sublist
    ]
    vars_not_in_restr = list(set(train_cols) - set(city_dependent_interactions_flat))

    dag_edges = []
    for comb in all_combinations:
        dag_edges.append(list(comb) + vars_not_in_restr)

    # Create a mapping from column names to their positions (indices)
    col_position_map = {col: idx for idx, col in enumerate(train_cols)}

    # Replace the column names in dag_edges with their corresponding positions
    feature_group_idx = [[col_position_map[col] for col in edge] for edge in dag_edges]
    model_layers = (80, 80)

    params = {}
    params["layers"] = model_layers
    params["epochs"] = 50
    params["learning_rate"] = 0.0006
    params["batch_size"] = 512
    params["output_size"] = Y_train.shape[1]
    params["loss"] = "mse"
    params["astro"] = False
    params["merge_dim"] = model_layers[-1]
    params["regression"] = True

    # 3.  Modelling 2.5 ----------------------------------------------------------------

    # Replace the column names in dag_edges with their corresponding positions
    city_dependent_interactions_flat = list(
        set([item for sublist in city_dependent_interactions for item in sublist])
    )
    cols_not_in_interactions = list(
        set(train_cols) - set(city_dependent_interactions_flat)
    )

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

    model_layers = (80, 80)

    params = {}
    params["layers"] = model_layers
    params["epochs"] = 50
    params["learning_rate"] = 0.0006
    params["batch_size"] = 512
    params["output_size"] = Y_train.shape[1]
    params["loss"] = "mse"
    params["astro"] = False
    params["merge_dim"] = model_layers[-1]
    params["regression"] = True

    model = maskNNTrainer(
        X_train[:, final_used_columns_id],
        Y_train,
        # X_train,
        # Y_train,
        X_val[:, final_used_columns_id],
        Y_val,
        feature_group_idx,
        params=params,
    )
    # self = model
    model.train()

    print("MODEL HNET ISOLATED VARS")
    print(count_parameters(model.model))
    pred_train = model.predict(X_train[:, final_used_columns_id])
    pred_test_norm = model.predict(X_test[:, final_used_columns_id])
    pred_test = preprocess_Y.inverse_transform(pred_test_norm)
    pred_test_intervention_norm = model.predict(
        X_test_intervention[:, final_used_columns_id]
    )
    pred_test_intervention = preprocess_Y.inverse_transform(pred_test_intervention_norm)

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
    model_layers = (80, 80)

    params = {}
    params["layers"] = model_layers
    params["epochs"] = 50
    params["learning_rate"] = 0.0006
    params["batch_size"] = 512
    params["output_size"] = Y_train.shape[1]
    params["loss"] = "mse"
    params["astro"] = False
    params["merge_dim"] = model_layers[-1]
    params["regression"] = True

    model = maskNNTrainer(
        X_train[:, ids_X_no_int],
        Y_train,
        # X_train,
        # Y_train,
        X_val[:, ids_X_no_int],
        Y_val,
        feature_group_idx,
        params=params,
    )
    # self = model
    model.train()

    # print(feature_group_idx)
    print("MODEL NORMAL NN WITHOUT EDGE VARS (LVL1)")
    print(count_parameters(model.model))
    pred_train = model.predict(X_train[:, ids_X_no_int])
    pred_test_norm = model.predict(X_test[:, ids_X_no_int])
    pred_test = preprocess_Y.inverse_transform(pred_test_norm)
    pred_test_intervention_norm = model.predict(X_test_intervention[:, ids_X_no_int])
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

    metrics_df = pd.concat([metrics2, metrics35, metrics4], axis=1)
    metrics_df.columns = [
        "HNET",
        "HNET ISOLATED VARS",
        "NN FEW VARS",
    ]
    df_list.append(metrics_df)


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
