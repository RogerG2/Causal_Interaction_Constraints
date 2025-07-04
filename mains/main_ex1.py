import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Set random seed for reproducibility
np.random.seed(42)

# Generate A and B
n_rep = 200


def run():
    n_samples = 500
    # Generate data
    A = np.random.normal(0, 1, n_samples)
    Y = 3 * A + np.random.normal(0, 1, n_samples)
    B = Y * 2 + np.random.normal(0, 4, n_samples)

    # Intervention
    n_int = int(n_samples / 5)

    A_i = np.random.normal(0, 1, n_int)
    # beta = -2
    beta = np.random.normal(0, 2, 1)
    Y_i = beta * A_i + np.random.normal(0, 1, n_int)
    B_i = Y_i * 2 + np.random.normal(0, 4, n_int)

    data = pd.DataFrame({"A": A, "B": B, "Y": Y})
    data_i = pd.DataFrame({"A": A_i, "B": B_i, "Y": Y_i})


    # Create interaction term
    data["A_B_interaction"] = data["A"] * data["B"]
    data_i["A_B_interaction"] = data["A"] * data["B"]

    # Prepare features and target
    X = data[["A", "B", "A_B_interaction"]]
    y = data["Y"]
    X_i = data_i[["A", "B", "A_B_interaction"]]
    y_i = data_i["Y"]

    X_lm = ["A", "B", "A_B_interaction"]
    X_lm_nointeract = ["A", "B"]
    X_tree = ["A", "B"]
    X_tree_caus = ["B"]

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Non-regularized linear model
    linear_model = LinearRegression()
    linear_model.fit(X_train[X_lm], y_train)
    y_pred_linear = linear_model.predict(X_test[X_lm])
    y_pred_linear_i = linear_model.predict(X_i[X_lm])

    # Non-regularized linear model no interact
    linear_model = LinearRegression()
    linear_model.fit(X_train[X_lm_nointeract], y_train)
    y_pred_linear_ni = linear_model.predict(X_test[X_lm_nointeract])
    y_pred_linear_ni_i = linear_model.predict(X_i[X_lm_nointeract])

    # Decision tree model
    tree_model = RandomForestRegressor(random_state=42, n_estimators=10)
    # tree_model = DecisionTreeRegressor(random_state=42)
    tree_model.fit(X_train[X_tree], y_train)
    y_pred_tree = tree_model.predict(X_test[X_tree])
    y_pred_tree_i = tree_model.predict(X_i[X_tree])

    # Decision tree model
    tree_model = RandomForestRegressor(random_state=42, n_estimators=10, max_features=1)
    tree_model.fit(X_train[X_tree], y_train)
    y_pred_tree_ni = tree_model.predict(X_test[X_tree])
    y_pred_tree_ni_i = tree_model.predict(X_i[X_tree])

    # Decision tree model
    tree_model = RandomForestRegressor(random_state=42, n_estimators=10, max_features=2)
    tree_model.fit(X_train[X_tree_caus], y_train)
    y_pred_tree_caus = tree_model.predict(X_test[X_tree_caus])
    y_pred_tree_caus_i = tree_model.predict(X_i[X_tree_caus])

    # Calculate mean squared error
    mse_linear = mean_squared_error(y_test, y_pred_linear)
    mse_linear_ni = mean_squared_error(y_test, y_pred_linear_ni)
    mse_tree = mean_squared_error(y_test, y_pred_tree)
    mse_tree_ni = mean_squared_error(y_test, y_pred_tree_ni)
    mse_tree_caus = mean_squared_error(y_test, y_pred_tree_caus)

    # Calculate mean squared error
    mse_linear_i = mean_squared_error(y_i, y_pred_linear_i)
    mse_linear_ni_i = mean_squared_error(y_i, y_pred_linear_ni_i)
    mse_tree_i = mean_squared_error(y_i, y_pred_tree_i)
    mse_tree_ni_i = mean_squared_error(y_i, y_pred_tree_ni_i)
    mse_tree_caus_i = mean_squared_error(y_i, y_pred_tree_caus_i)

    return (
        mse_linear,
        mse_linear_ni,
        mse_tree,
        mse_tree_ni,
        mse_linear_i,
        mse_linear_ni_i,
        mse_tree_i,
        mse_tree_ni_i,
        mse_tree_caus,
        mse_tree_caus_i,
    )


mse_l = []
mse_t = []
mse_lni = []
mse_tni = []
mse_l_i = []
mse_t_i = []
mse_lni_i = []
mse_tni_i = []
mse_t_caus = []
mse_t_caus_i = []
for i in range(n_rep):
    (
        mse_linear,
        mse_linear_ni,
        mse_tree,
        mse_tree_ni,
        mse_linear_i,
        mse_linear_ni_i,
        mse_tree_i,
        mse_tree_ni_i,
        mse_tree_caus,
        mse_tree_caus_i,
    ) = run()
    mse_l.append(mse_linear)
    mse_lni.append(mse_linear_ni)
    mse_t.append(mse_tree)
    mse_tni.append(mse_tree_ni)
    mse_l_i.append(mse_linear_i)
    mse_lni_i.append(mse_linear_ni_i)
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
