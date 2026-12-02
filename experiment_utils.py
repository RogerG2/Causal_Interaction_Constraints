"""Shared helpers for the experiments (results I/O, statistics, random groups).

Conventions:
- every experiment saves per-repetition raw results in long format
  (rep, seed, model, split, metric, value) to results/<experiment>/<tag>.csv;
- within a repetition all models see the same seed / split / intervention draw,
  so models can be compared with paired statistics.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def save_reps(records, experiment, tag, overwrite=False):
    """Save a list of dicts (rep, seed, model, split, metric, value) as CSV.

    Refuses to overwrite an existing file unless overwrite=True.
    """
    df = pd.DataFrame.from_records(records)
    out_dir = RESULTS_DIR / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.csv"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; use a new tag or overwrite=True")
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows to {path}")
    return path


def mean_ci(x, level=0.95):
    """Mean, SD and t-based CI of the mean."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n)
    return m, sd, m - half, m + half


def summary_table(df, metric=None):
    """Mean, SD and 95% CI per (model, split[, metric])."""
    if metric is not None:
        df = df[df.metric == metric]
    rows = []
    for (model, split), g in df.groupby(["model", "split"], sort=False):
        m, sd, lo, hi = mean_ci(g.value)
        rows.append(dict(model=model, split=split, n=len(g), mean=m, sd=sd,
                         ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def paired_stats(a, b, n_boot=10000, level=0.95, seed=0):
    """Paired comparison of per-repetition values a vs b (difference = a - b).

    Returns mean difference, t-based and bootstrap CIs of the mean difference,
    paired t-test and Wilcoxon signed-rank p-values, and the fraction of
    repetitions where a < b.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    _, _, lo, hi = mean_ci(d, level)
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    alpha = (1 - level) / 2
    return dict(
        n=len(d),
        mean_diff=d.mean(),
        ci_low=lo,
        ci_high=hi,
        boot_ci_low=np.quantile(boot, alpha),
        boot_ci_high=np.quantile(boot, 1 - alpha),
        t_p=stats.ttest_rel(a, b).pvalue,
        wilcoxon_p=stats.wilcoxon(a, b).pvalue,
        frac_a_better=np.mean(d < 0),
    )


def random_groups(groups, features, rng):
    """Capacity-matched random control for a list of interaction groups.

    Applies one random permutation of `features` to the variables of every
    group, so the number of groups, their sizes, their overlaps and the set of
    covered features are unchanged; only which variables share a group changes.
    """
    features = list(features)
    perm = rng.permutation(len(features))
    mapping = {f: features[i] for f, i in zip(features, perm)}
    return [[mapping[v] for v in g] for g in groups]


def paired_table(df, split, reference, others, metric=None):
    """Paired stats of each model in `others` vs `reference` on one split."""
    if metric is not None:
        df = df[df.metric == metric]
    wide = df[df.split == split].pivot(index="rep", columns="model", values="value")
    rows = []
    for m in others:
        r = paired_stats(wide[m], wide[reference])
        rows.append(dict(model=m, vs=reference, **r))
    return pd.DataFrame(rows)
