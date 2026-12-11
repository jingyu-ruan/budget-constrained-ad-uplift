"""Held-out, propensity-weighted policy evaluation."""

import numpy as np

from .predict import budget_count, sort_scores

BUDGETS = (10, 20)


def pseudo_outcomes(t, y, propensity):
    return y * (t / propensity - (1 - t) / (1 - propensity))


def evaluate(scores, pseudo):
    order = sort_scores(scores)
    sorted_y = pseudo[order]
    n = len(scores)
    cumulative = np.r_[0, np.cumsum(sorted_y)] / n
    fractions = np.arange(n + 1) / n
    random = fractions * cumulative[-1]
    results = {
        "auuc_per_1000": float(np.trapezoid(cumulative, fractions) * 1000),
        "qini_per_1000": float(np.trapezoid(cumulative - random, fractions) * 1000),
        "budgets": {},
    }
    for percent in BUDGETS:
        count = budget_count(n, percent)
        selection = np.arange(n) < count
        # Selected-minus-population lift at the observed ranking cutoff, paired on rows.
        excess = sorted_y * (selection * n / count - 1)
        uplift = sorted_y[:count].mean()
        err = 1.96 * excess.std(ddof=1) / np.sqrt(n)
        results["budgets"][str(percent)] = {
            "rows": count,
            "uplift_pp": float(uplift * 100),
            "vs_random_pp": float(excess.mean() * 100),
            "vs_random_ci95_pp": [float((excess.mean() - err) * 100),
                                  float((excess.mean() + err) * 100)],
        }
    indexes = np.round(np.linspace(0, n, 201)).astype(int)
    return results, np.column_stack([fractions[indexes], cumulative[indexes], random[indexes]]) * [1, 1000, 1000]
