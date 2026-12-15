"""Recompute held-out failure analysis from the shipped checkpoint and Criteo sample."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .data import load_sample
from .evaluate import pseudo_outcomes
from .failure import analyze_failures
from .predict import ARTIFACTS, Predictors, feature_matrix
from .train import SEED


def rebuild_split(frame):
    x = feature_matrix(frame)
    t = frame.treatment.to_numpy(dtype=np.int64)
    y = frame.visit.to_numpy(dtype=np.float32)
    indices = np.arange(len(x))
    strata = 2 * t + y
    train, rest = train_test_split(indices, test_size=0.30, stratify=strata, random_state=SEED)
    _, test = train_test_split(rest, test_size=0.50, stratify=strata[rest], random_state=SEED)
    propensity = float(t[train].mean())
    return x, t, y, train, test, propensity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--model", choices=("dfum", "t_learner"), default="dfum")
    args = parser.parse_args()

    frame, _, _ = load_sample(args.rows, args.data_dir, SEED)
    x, t, y, train, test, propensity = rebuild_split(frame)
    predictors = Predictors(args.artifacts / "models.npz")
    scores = predictors.score(x[test], args.model)
    z_test = pseudo_outcomes(t[test], y[test], propensity)
    failure = analyze_failures(x[train], x[test], y[test], scores, z_test)

    metrics_path = args.artifacts / "metrics.json"
    summary = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    # Keep the original single-feature block for backward compatibility, and add the richer report.
    summary["failure_analysis"] = failure
    summary["deep_subgroups"] = {
        name: {
            "rows": payload["rows"],
            "visit_rate": payload["visit_rate"],
            "auuc_per_1000": payload["auuc_per_1000"],
            "qini_per_1000": payload["qini_per_1000"],
            "budgets": {
                key: {
                    "rows": value["rows"],
                    "uplift_pp": value["uplift_pp"],
                    "vs_random_pp": value["vs_random_pp"],
                    "vs_random_ci95_pp": value["vs_random_ci95_pp"],
                }
                for key, value in payload["budgets"].items()
            },
        }
        for name, payload in failure["subgroups"].items()
        if name.startswith("f0_")
    }
    if "f0" in failure["feature_medians"]:
        summary["f0_training_median"] = failure["feature_medians"]["f0"]
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n")

    docs = Path("docs")
    if docs.is_dir():
        (docs / "metrics.json").write_text(metrics_path.read_text())

    print(json.dumps(failure["summary"], indent=2), flush=True)
    print(f"Wrote failure analysis to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
