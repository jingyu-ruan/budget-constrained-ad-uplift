"""Held-out failure analysis for budget-constrained uplift ranking."""

import numpy as np

from .evaluate import evaluate
from .predict import FEATURES, budget_count, sort_scores


DEFAULT_BUDGET_SWEEP = (5, 10, 15, 20, 30, 40, 50)
DEFAULT_FEATURE_SPLITS = (0, 6, 9)


def score_distribution(scores):
    """Summarize predicted uplift scores on the evaluation rows."""
    percentiles = (1, 5, 10, 25, 50, 75, 90, 95, 99)
    return {
        "mean_pp": float(scores.mean() * 100),
        "std_pp": float(scores.std(ddof=1) * 100),
        "negative_share": float((scores < 0).mean()),
        "nonpositive_share": float((scores <= 0).mean()),
        "percentiles_pp": {
            str(percent): float(np.percentile(scores, percent) * 100)
            for percent in percentiles
        },
    }


def _one_budget_metrics(scores, pseudo, percent):
    order = sort_scores(scores)
    sorted_y = pseudo[order]
    n = len(scores)
    count = budget_count(n, percent)
    if count == 0:
        return {
            "rows": 0,
            "uplift_pp": 0.0,
            "vs_random_pp": 0.0,
            "vs_random_ci95_pp": [0.0, 0.0],
        }
    selection = np.arange(n) < count
    excess = sorted_y * (selection * n / count - 1)
    err = 1.96 * excess.std(ddof=1) / np.sqrt(n)
    return {
        "rows": int(count),
        "uplift_pp": float(sorted_y[:count].mean() * 100),
        "vs_random_pp": float(excess.mean() * 100),
        "vs_random_ci95_pp": [
            float((excess.mean() - err) * 100),
            float((excess.mean() + err) * 100),
        ],
    }


def budget_policy_grid(scores, pseudo, percents=DEFAULT_BUDGET_SWEEP):
    """Evaluate fixed-budget policies on a denser grid than the training budgets."""
    points = []
    previous_uplift = None
    for percent in percents:
        budget = _one_budget_metrics(scores, pseudo, percent)
        uplift_pp = float(budget["uplift_pp"])
        points.append({
            "percent": int(percent),
            "rows": int(budget["rows"]),
            "uplift_pp": uplift_pp,
            "vs_random_pp": float(budget["vs_random_pp"]),
            "vs_random_ci95_pp": [float(v) for v in budget["vs_random_ci95_pp"]],
            "beats_random_at_95": bool(budget["vs_random_ci95_pp"][0] > 0),
            "marginal_uplift_pp": None if previous_uplift is None
            else float(uplift_pp - previous_uplift),
        })
        previous_uplift = uplift_pp
    overall, _ = evaluate(scores, pseudo)
    return {
        "auuc_per_1000": overall["auuc_per_1000"],
        "qini_per_1000": overall["qini_per_1000"],
        "budgets": points,
    }


def feature_median_subgroup(x_train, x_test, y_test, scores, pseudo, feature_index):
    """Split the test set on the training median of one raw feature."""
    name = FEATURES[feature_index]
    median = float(np.median(x_train[:, feature_index]))
    low = x_test[:, feature_index] <= median
    high = ~low
    subgroups = {}
    for label, mask in {f"{name}_at_or_below_training_median": low,
                        f"{name}_above_training_median": high}.items():
        if int(mask.sum()) < 1000:
            continue
        metrics = budget_policy_grid(scores[mask], pseudo[mask], percents=(10, 20))
        top10 = metrics["budgets"][0]
        top20 = metrics["budgets"][1]
        subgroups[label] = {
            "feature": name,
            "training_median": median,
            "rows": int(mask.sum()),
            "visit_rate": float(y_test[mask].mean()),
            "mean_predicted_uplift_pp": float(scores[mask].mean() * 100),
            "negative_score_share": float((scores[mask] < 0).mean()),
            "auuc_per_1000": metrics["auuc_per_1000"],
            "qini_per_1000": metrics["qini_per_1000"],
            "budgets": {
                "10": {key: top10[key] for key in (
                    "rows", "uplift_pp", "vs_random_pp", "vs_random_ci95_pp", "beats_random_at_95")},
                "20": {key: top20[key] for key in (
                    "rows", "uplift_pp", "vs_random_pp", "vs_random_ci95_pp", "beats_random_at_95")},
            },
        }
    return median, subgroups


def analyze_failures(x_train, x_test, y_test, scores, pseudo,
                     feature_indices=DEFAULT_FEATURE_SPLITS,
                     budget_percents=DEFAULT_BUDGET_SWEEP):
    """Assemble score, budget, and subgroup diagnostics for reporting."""
    distribution = score_distribution(scores)
    policy = budget_policy_grid(scores, pseudo, percents=budget_percents)
    subgroups = {}
    medians = {}
    for index in feature_indices:
        median, parts = feature_median_subgroup(
            x_train, x_test, y_test, scores, pseudo, index)
        medians[FEATURES[index]] = median
        subgroups.update(parts)

    weak = [
        name for name, payload in subgroups.items()
        if not payload["budgets"]["20"]["beats_random_at_95"]
    ]
    return {
        "summary": {
            "negative_predicted_uplift_share": distribution["negative_share"],
            "budgets_that_beat_random_at_95": [
                point["percent"] for point in policy["budgets"]
                if point["beats_random_at_95"]
            ],
            "weak_subgroups_at_top_20": weak,
            "notes": [
                "Predicted uplift can be negative; filling a large budget with those rows "
                "reduces estimated incremental visits.",
                "Average selected uplift falls as the budget expands because lower-ranked "
                "rows enter the selected set.",
                "Subgroups where the top-20% vs-random 95% CI includes zero are weak "
                "targeting regimes for this model and split.",
            ],
        },
        "score_distribution": distribution,
        "budget_sweep": policy,
        "feature_medians": medians,
        "subgroups": subgroups,
    }
