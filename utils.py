import numpy as np
import math


def print_metrics(metrics_dict):
    for key, value in metrics_dict.items():
        print(f"-- {key}: {value:.5f} \n")


# x = logits
def log_sigmoid(x, inf_val=-100):
    out = np.log(1 / (1 + np.exp(-x))).reshape(-1)
    out = [x if np.isfinite(x) else inf_val for x in out]
    return out


# y = y_train
# logits = pred_train
def score(logits, y):
    base_rate = np.sum(y) / len(y)
    ignorance = y * log_sigmoid(logits) + (1 - y) * log_sigmoid(-logits)
    ignorance = np.mean(ignorance)
    ignorance_base = base_rate * np.log(base_rate) + (1 - base_rate) * np.log(
        1 - base_rate
    )
    return ignorance - ignorance_base


def custom_round(x, decimals=1):
    return np.round(x * 2, decimals) / 2


def r_risk(pred, hat_m, hat_e, T, Y):

    a = T
    y = Y
    hat_tau = pred
    return np.mean(((y - hat_m) - (a - hat_e) * hat_tau) ** 2)



def discretize_treatment_auto(train_t, n):

    # n -= 1  # Because 1 group will always be the 0

    percentiles = np.array([100 / n] * n) * np.array(range(1, n + 1))
    percentiles = [int(x) for x in percentiles]

    min_t = np.min(train_t)
    percentiles = np.percentile([x for x in train_t if x > min_t], percentiles)
    percentiles = [min_t] + list(percentiles)
    # print("percentiles")
    # print(percentiles)

    out = []
    for x in train_t:
        for i, p in enumerate(percentiles):
            if x <= p:
                out.append(i)
                break

    return out, percentiles

def probability_to_logit(probability):
  # calculate the ratio of the probability and its complement
  if probability < 1e-8:
      return -10
  
  ratio = probability / (1 - probability)
  # calculate the natural logarithm of the ratio
  logit = math.log(ratio)
  # return the logit
  return logit


def logit_to_probability(logit):
  # calculate the exponential of the negative logit
  exp = math.exp(-logit)
  # calculate the inverse of 1 plus the exponential
  probability = 1 / (1 + exp)
  # return the probability
  return probability