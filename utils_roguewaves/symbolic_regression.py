import os
import glob
import math
from functools import partial

import numpy as np
import sympy
from sklearn.preprocessing import RobustScaler
from pysr import PySRRegressor

import jax
import jax.numpy as jnp
import optax

from utils_roguewaves.training_functions import inverse_logit
from utils import score

# from constants import (
#     VALIDATION_STATIONS,
#     BASE_CONSTRAINTS,
#     TRAIN_SIZE,
#     RANDOM_SEED,
#     SWAG_EPOCHS,
#     L1_REG,
#     L2_REG,
#     LEARNING_RATE,
#     MLP_LAYERS,
#     EPOCHS,
# )

# from data_functions import (
#     read_files,
#     convert_log_features,
#     drop_invalid,
#     apply_constraints,
#     train_test_split,
#     get_model_inputs,
#     generate_subsets,
# )

# from training_functions import (
#     score,
#     train,
#     train_swag,
#     sample_swag,
#     MultiHeadMLP,
#     cross_entropy_regularized,
#     inverse_logit,
# )


# from plot_functions import (
#     check_calibration,
# )
def preprocess_symreg(x, preprocess, MODEL_FEATURES):
    out = preprocess.inverse_transform(x)

    for i, feat in enumerate(MODEL_FEATURES):
        if feat.endswith("_log10"):
            out[:, i] = 10 ** out[:, i]
            continue

        if feat.endswith("_spread"):
            out[:, i] = np.pi / 180 * out[:, i]
            continue

    return out


def run_symbolic_regression(
    p_pred, x_train, MODEL_FEATURES, preprocess, x_val, y_val, sub_xy
):

    num_samples = 100_000

    symreg_samples = np.random.choice(x_train.shape[0], size=num_samples, replace=False)
    x_symreg = x_train[symreg_samples]
    logit_symreg = p_pred[symreg_samples].copy()

    # weight_symreg = 1 / swag_samples_train[symreg_samples].std(axis=1)
    # weight_symreg /= weight_symreg.sum()

    symreg_features = [
        feat[: -len("_log10")] if feat.endswith("_log10") else feat
        for feat in MODEL_FEATURES
    ]

    def preprocess_symreg(x):
        out = preprocess.inverse_transform(x)

        for i, feat in enumerate(MODEL_FEATURES):
            if feat.endswith("_log10"):
                out[:, i] = 10 ** out[:, i]
                continue

            if feat.endswith("_spread"):
                out[:, i] = np.pi / 180 * out[:, i]
                continue

        return out

    input_symreg = preprocess_symreg(x_symreg)
    output_symreg = np.array(np.log(inverse_logit(logit_symreg)))

    # %%
    variable_names = {
        "sea_state_dynamic_crest_trough_correlation": "r",
        "sea_state_dynamic_peak_relative_depth_log10": "log(kD)",
        "sea_state_dynamic_peak_relative_depth": "kD",
        "sea_state_dynamic_steepness": "eps",
        "sea_state_dynamic_bandwidth_peakedness": "nu",
        "direction_directionality_index_log10": "log(R)",
        "direction_directionality_index": "R",
        "direction_dominant_spread": "sig",
    }

    # %%
    symreg = PySRRegressor(
        niterations=40,
        ncyclesperiteration=600,
        populations=48,
        population_size=1000,
        maxsize=32,
        maxdepth=16,
        binary_operators=["+", "*", "-", "/"],
        unary_operators=[
            "log",
            "inv(x) = 1/x",
            "square",
            "sqrt",
        ],
        nested_constraints={
            "log": {"log": 0},
            "sqrt": {"sqrt": 0},
        },
        constraints={
            "square": 4,
            "sqrt": 2,
            "inv": 4,
        },
        warmup_maxsize_by=0.5,
        model_selection="best",
        batching=False,
        multithreading=True,
        annealing=False,
        procs=48,
        loss="L2DistLoss()",
        extra_sympy_mappings={
            "inv": lambda x: 1 / x,
        },
    )
    symreg_varnames = [variable_names.get(f, f) for f in symreg_features]
    symreg.fit(
        input_symreg,
        output_symreg,
        variable_names=symreg_varnames,  # , weights=weight_symreg
    )

    # %%
    for eq in symreg.equations_.itertuples():
        print(f"{eq.loss:.3f}  {sympy.sympify(f'exp({eq.sympy_format})')}\n")

    # %%
    best_eq = None
    for eq in symreg.equations_.sort_values("score", ascending=False).itertuples():
        if all(var in str(eq.sympy_format) for var in symreg_varnames):
            best_eq = eq
            break

    print(
        f"{best_eq.score:.3f}  {best_eq.loss:.4f}  {sympy.sympify(f'exp({best_eq.sympy_format})')}\n"
    )

    # %%
    best_eq_jax = symreg.jax(best_eq.Index)
    func, params = best_eq_jax["callable"], best_eq_jax["parameters"]

    x_symreg_full = preprocess_symreg(x_train)
    # logits_train = swag_samples_train.mean(axis=1)
    logits_train = p_pred.copy()

    opt = optax.adam(learning_rate=1e-4)
    opt_state = opt.init(params)

    @jax.jit
    def polish_symreg(params, opt_state, X, y):
        def symreg_loss(params, X, y):
            pred = func(X, params)
            return jnp.mean((pred - y) ** 2)

        loss, grads = jax.value_and_grad(symreg_loss)(params, X, y)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return loss, params, opt_state

    for i in range(1000):
        loss, params, opt_state = polish_symreg(
            params, opt_state, x_symreg_full, logits_train
        )

        if i % 100 == 0:
            print(loss)

    # best_eq_jax["parameters"], params

    # %%
    final_eq = lambda x: best_eq_jax["callable"](x, params)

    return best_eq_jax
