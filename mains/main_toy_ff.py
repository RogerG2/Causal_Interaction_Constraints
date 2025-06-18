import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from maskNN import maskNNTrainer
import xgboost

# Set random seed for reproducibility
np.random.seed(42)

# Generate A and B
# n_rep = 200
n_rep = 100
xgb_rf_params = {
            "colsample_bynode": 0.8,
            "learning_rate": 0.8,
            "max_depth": 10,
            "num_parallel_tree": 20,
            "subsample": 0.8,
        }
n_estimators = 1

def run():
    n_samples = 500
    # Generate data
    A = np.random.normal(0, 1, n_samples)
    B = np.random.normal(0, 1, n_samples)
    C = np.random.normal(0, 1, n_samples)
    Y = (
        3 * A
        + 2 * C
        + 3 * A * B
        + 3 * B * C
        + np.random.normal(0, 1, n_samples)
    )

    # Intervention
    n_int = int(n_samples / 5)

    A_i = np.random.normal(0, 1, n_int)
    B_i = np.random.normal(0, 1, n_int)
    C_i = np.random.normal(0, 1, n_int)
    # random_param = np.random.normal(-3, 1, 1)
    random_param = np.random.normal(0, 1, 1)
    # random_param = -3
    Y_i = (
        3 * A_i
        # + 2 * B_i
        + 2 * C_i
        + random_param * A_i * B_i
        + 3 * B_i * C_i
        + np.random.normal(0, 2, n_int)
    )
    # Create a DataFrame
    data = pd.DataFrame({"A": A, "B": B, "C": C, "Y": Y})
    data_i = pd.DataFrame({"A": A_i, "B": B_i, "C": C_i, "Y": Y_i})
    # data.plot.scatter("Y", "B")
    # data_i.plot.scatter("Y", "B")

    # Prepare features and target
    X = data[["A", "B", "C"]]
    y = data["Y"]
    X_i = data_i[["A", "B", "C"]]
    y_i = data_i["Y"]

    X_tree = ["A", "B", "C"]
    X_tree_NI = ["A", "B", "C"]
    X_tree_caus = ["C"]

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Decision tree model
    dmatrix = xgboost.DMatrix(X_train[X_tree], label=y_train)
    tree_model = xgboost.train(
                xgb_rf_params, dmatrix, num_boost_round=int(n_estimators)
    )
    y_pred_tree = tree_model.predict(xgboost.DMatrix(X_test[X_tree]))
    y_pred_tree_i = tree_model.predict(xgboost.DMatrix(X_i[X_tree]))

    # Decision tree model
    xgb_rf_params["interaction_constraints"] = [["A"], ["B", "C"]]
    dmatrix = xgboost.DMatrix(X_train[X_tree_NI], label=y_train)
    tree_model = xgboost.train(
                xgb_rf_params, dmatrix, num_boost_round=int(n_estimators)
    )
    y_pred_tree_ni = tree_model.predict(xgboost.DMatrix(X_test[X_tree_NI]))
    y_pred_tree_ni_i = tree_model.predict(xgboost.DMatrix(X_i[X_tree_NI]))
    del xgb_rf_params['interaction_constraints']

    # Decision tree model
    dmatrix = xgboost.DMatrix(X_train[X_tree_caus], label=y_train)
    tree_model = xgboost.train(
                xgb_rf_params, dmatrix, num_boost_round=int(n_estimators)
    )
    y_pred_tree_caus = tree_model.predict(xgboost.DMatrix(X_test[X_tree_caus]))
    y_pred_tree_caus_i = tree_model.predict(xgboost.DMatrix(X_i[X_tree_caus]))

    # Calculate mean squared error
    mse_tree = mean_squared_error(y_test, y_pred_tree)
    mse_tree_ni = mean_squared_error(y_test, y_pred_tree_ni)
    mse_tree_caus = mean_squared_error(y_test, y_pred_tree_caus)

    # Calculate mean squared error
    mse_tree_i = mean_squared_error(y_i, y_pred_tree_i)
    mse_tree_ni_i = mean_squared_error(y_i, y_pred_tree_ni_i)
    mse_tree_caus_i = mean_squared_error(y_i, y_pred_tree_caus_i)

    return (
        mse_tree,
        mse_tree_ni,
        mse_tree_i,
        mse_tree_ni_i,
        mse_tree_caus,
        mse_tree_caus_i,
    )


mse_t = []
mse_tni = []
mse_t_i = []
mse_tni_i = []
mse_t_caus = []
mse_t_caus_i = []
for i in range(n_rep):
    print(i)
    (
        mse_tree,
        mse_tree_ni,
        mse_tree_i,
        mse_tree_ni_i,
        mse_tree_caus,
        mse_tree_caus_i,
    ) = run()
    mse_t.append(mse_tree)
    mse_tni.append(mse_tree_ni)
    mse_t_i.append(mse_tree_i)
    mse_tni_i.append(mse_tree_ni_i)
    mse_t_caus.append(mse_tree_caus)
    mse_t_caus_i.append(mse_tree_caus_i)


print("--------- TEST ACC ---------")
print(f"Decision Tree Model MSE: {np.mean(mse_t):.3f} (sd: {np.std(mse_t):.3f})")
print(f"Decision Tree NI Model MSE: {np.mean(mse_tni):.3f} (sd: {np.std(mse_tni):.3f})")
print(
    f"Decision Tree Causal Model MSE: {np.mean(mse_t_caus):.3f} (sd: {np.std(mse_t_caus):.3f})"
)

print("--------- INTERVENTION ACC ---------")
print(f"Decision Tree Model MSE: {np.mean(mse_t_i):.3f} (sd: {np.std(mse_t_i):.3f})")
print(
    f"Decision Tree NI Model MSE: {np.mean(mse_tni_i):.3f} (sd: {np.std(mse_tni_i):.3f})"
)
print(
    f"Decision Tree Causal Model MSE: {np.mean(mse_t_caus_i):.3f} (sd: {np.std(mse_t_caus_i):.3f})"
)
