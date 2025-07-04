import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from scipy.stats import sem
import sklearn.metrics as m
import xgboost

# Set random seed for reproducibility
np.random.seed(42)

# Generate A and B
n_rep = 200
n_samples = 1000
n_estimators = 100


def run():

    # Generate data
    D = np.random.normal(0, 1, n_samples)
    S = 2 * D + np.random.normal(0, 2, n_samples)
    O = S * 5 - D + np.random.normal(2, 1, n_samples)
    O = O > 0
    # pd.Series(O).hist()
    V = D * S + np.random.normal(0, 1, n_samples)
    L = S + D + 2 * O + np.random.normal(0, 1, n_samples)

    # Intervention
    n_int = int(n_samples / 5)
    D_int = np.random.normal(0, 1, n_int)  # New values for intervention
    S_int = 2 * D_int + np.random.normal(0, 2, n_int)
    beta = np.random.normal(0, 1, 1)
    # beta = 4
    O_int = S_int * beta * D_int + np.random.normal(2, 1, n_int)
    O_int = O_int > 0
    V_int = D_int * S_int + np.random.normal(0, 1, n_int)
    L_int = S_int + D_int + 2 * O_int + np.random.normal(0, 1, n_int)

    data = pd.DataFrame({"D": D, "D2": D, "D3": D, "S": S, "O": O, "V": V, "L": L})
    data_i = pd.DataFrame(
        {
            "D": D_int,
            "D2": D_int,
            "D3": D_int,
            "S": S_int,
            "O": O_int,
            "V": V_int,
            "L": L_int,
        }
    )

    # Prepare features and target
    X = data[["D", "D2", "D3", "O", "V", "L"]]
    y = data["S"]
    X_i = data_i[["D", "D2", "D3", "O", "V", "L"]]
    y_i = data_i["S"]

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    def train_pred_xgb_model(vars, params={}, train_weights=None):

        dmatrix = xgboost.DMatrix(X_train[vars], label=y_train, weight=train_weights)
        model = xgboost.train(params, dmatrix, num_boost_round=int(n_estimators))
        pred_test = model.predict(xgboost.DMatrix(X_test[vars])).reshape(-1, 1)
        pred_test_i = model.predict(xgboost.DMatrix(X_i[vars])).reshape(-1, 1)
        mse = mean_squared_error(y_test, pred_test)
        mse_i = mean_squared_error(y_i, pred_test_i)

        return mse, mse_i

    # LVL0: Non-regularized model
    lvl0_vars = ["D", "O", "V", "L"]
    mse_lvl0, mse_i_lvl0 = train_pred_xgb_model(lvl0_vars)

    # # LVL0: SIP
    # params = {}
    # params["interaction_constraints"] = [["V"], ["X", "Z"]]
    # mse_lvl0SIP, mse_i_lvl0SIP = train_pred_xgb_model(lvl0_vars, params)

    # LVL1: Conditional model
    lvl1_vars = ["D", "V"]
    mse_lvl1, mse_i_lvl1 = train_pred_xgb_model(lvl1_vars)

    # LVL2: Interventional model
    rf = RandomForestClassifier(n_estimators=1000)
    # rf = LogisticRegression()
    propensity_X = pd.DataFrame({"S": y_train.values, "D": X_train["D"]})
    rf.fit(propensity_X, X_train["O"])
    preds = rf.predict_proba(propensity_X)

    classes = rf.classes_
    # p_X = [p[classes.tolist().index(x)] for (p, x) in zip(preds, X_train["X"].values)]
    p_X = [p[classes.tolist().index(True)] for (p) in preds]
    min_p = min([x for x in p_X if x > 0.0001])
    train_weights = [1 / x if x > 0.0001 else 1 / min_p for x in p_X]
    # train_weights = [1 / x for x in p_X]

    lvl2_vars = ["D", "O", "V", "L"]
    mse_lvl2, mse_i_lvl2 = train_pred_xgb_model(lvl2_vars, train_weights=train_weights)

    # LVL2: Interventional model SIP
    params = {}
    lvl2_vars_int = ["D", "D2", "D3", "O", "V", "L"]
    params["interaction_constraints"] = [["D2", "V"], ["O", "L", "D3"], "D"]
    mse_lvl2SIP, mse_i_lvl2SIP = train_pred_xgb_model(
        lvl2_vars_int, params, train_weights
    )

    return (
        mse_lvl0,
        mse_i_lvl0,
        # mse_lvl0SIP,
        # mse_i_lvl0SIP,
        mse_lvl1,
        mse_i_lvl1,
        mse_lvl2,
        mse_i_lvl2,
        mse_lvl2SIP,
        mse_i_lvl2SIP,
    )


mse_lvl0 = []
mse_i_lvl0 = []
# mse_lvl0SIP = []
# mse_i_lvl0SIP = []
mse_lvl1 = []
mse_i_lvl1 = []
mse_lvl2 = []
mse_i_lvl2 = []
mse_lvl2SIP = []
mse_i_lvl2SIP = []

for i in range(n_rep):
    (
        mse_lvl0_run,
        mse_i_lvl0_run,
        # mse_lvl0SIP_run,
        # mse_i_lvl0SIP_run,
        mse_lvl1_run,
        mse_i_lvl1_run,
        mse_lvl2_run,
        mse_i_lvl2_run,
        mse_lvl2SIP_run,
        mse_i_lvl2SIP_run,
    ) = run()

    mse_lvl0.append(mse_lvl0_run)
    mse_i_lvl0.append(mse_i_lvl0_run)
    # mse_lvl0SIP.append(mse_lvl0SIP_run)
    # mse_i_lvl0SIP.append(mse_i_lvl0SIP_run)
    mse_lvl1.append(mse_lvl1_run)
    mse_i_lvl1.append(mse_i_lvl1_run)
    mse_lvl2.append(mse_lvl2_run)
    mse_i_lvl2.append(mse_i_lvl2_run)
    mse_lvl2SIP.append(mse_lvl2SIP_run)
    mse_i_lvl2SIP.append(mse_i_lvl2SIP_run)


# Compute means and standard deviations
mse_data = {
    "lvl0": (np.mean(mse_lvl0), sem(mse_lvl0)),
    # "lvl0SIP": (np.mean(mse_lvl0SIP), sem(mse_lvl0SIP)),
    "lvl1": (np.mean(mse_lvl1), sem(mse_lvl1)),
    "lvl2": (np.mean(mse_lvl2), sem(mse_lvl2)),
    "lvl2SIP": (np.mean(mse_lvl2SIP), sem(mse_lvl2SIP)),
    # Grouped _i values
    "lvl0_i": (np.mean(mse_i_lvl0), sem(mse_i_lvl0)),
    # "lvl0SIP_i": (np.mean(mse_i_lvl0SIP), sem(mse_i_lvl0SIP)),
    "lvl1_i": (np.mean(mse_i_lvl1), sem(mse_i_lvl1)),
    "lvl2_i": (np.mean(mse_i_lvl2), sem(mse_i_lvl2)),
    "lvl2SIP_i": (np.mean(mse_i_lvl2SIP), sem(mse_i_lvl2SIP)),
}

# Print results in a clean format
print("\nMean and Standard Deviation of MSE values:")
print("-" * 50)
print(f"{'MSE Type':<15} {'Mean':>12} {'STD':>12}")
print("-" * 50)

c = 0
for key, (mean, std) in mse_data.items():
    c += 1
    if c == 5:
        print("-" * 50)
    print(f"{key:<15} {mean:>12.3f} {std:>12.3f}")

print("-" * 50)
