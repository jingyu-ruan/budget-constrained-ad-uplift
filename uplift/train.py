"""Train all three approaches and export verified, portable inference artifacts."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as functional

from .data import DATASET, DATASET_REVISION, CHECKSUMS, load_sample
from .evaluate import BUDGETS, evaluate, pseudo_outcomes
from .failure import analyze_failures
from .predict import ARTIFACTS, FEATURES, Predictors, feature_matrix

SEED = 41
ALPHAS = (0.0, 0.2)
EPOCHS = 16
BATCH_SIZE = 4096
TEMPERATURE = 0.02


class DeepUplift(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(12, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2),
        )

    def forward(self, x):
        return self.layers(x)


def fit_deep(x_train, t_train, y_train, x_val, z_val, propensity, alpha):
    torch.manual_seed(SEED)
    model = DeepUplift()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    x = torch.from_numpy(x_train)
    t = torch.from_numpy(t_train)
    y = torch.from_numpy(y_train)
    z = torch.from_numpy(pseudo_outcomes(t_train, y_train, propensity).astype(np.float32))
    validation = torch.from_numpy(x_val)
    best = None
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for idx in torch.randperm(len(x)).split(BATCH_SIZE):
            logits = model(x[idx])
            factual_logits = logits.gather(1, t[idx, None]).squeeze(1)
            objective = functional.binary_cross_entropy_with_logits(factual_logits, y[idx])
            if alpha:
                uplift = logits.sigmoid().diff(dim=1).squeeze(1)
                sorted_uplift = uplift.detach().sort(descending=True).values
                decision_terms = []
                for percent in BUDGETS:
                    k = max(1, len(idx) * percent // 100)
                    cutoff = sorted_uplift[k - 1]
                    soft_selection = torch.sigmoid((uplift - cutoff) / TEMPERATURE)
                    decision_terms.append(-(soft_selection * z[idx]).mean())
                objective = objective + alpha * torch.stack(decision_terms).mean()
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            loss_sum += float(objective.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            scores = model(validation).sigmoid().diff(dim=1).squeeze(1).numpy()
        metrics, _ = evaluate(scores, z_val)
        criterion = float(np.mean([metrics["budgets"][str(q)]["uplift_pp"] for q in BUDGETS]))
        history.append({"epoch": epoch, "objective": loss_sum / len(x_train),
                        "validation_mean_budget_uplift_pp": criterion})
        if best is None or criterion > best[0]:
            best = (criterion, epoch, deepcopy(model.state_dict()))
        print(f"alpha={alpha:g} epoch={epoch:02d} validation={criterion:.4f} pp", flush=True)
    model.load_state_dict(best[2])
    return model, best[:2], history


def export_deep(deep):
    values = {}
    for i, layer in enumerate(item for item in deep.layers if isinstance(item, nn.Linear)):
        values[f"deep_w{i}"] = layer.weight.detach().numpy().T
        values[f"deep_b{i}"] = layer.bias.detach().numpy()
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    frame, shard_sizes, sampled = load_sample(args.rows, args.data_dir, SEED)
    x = feature_matrix(frame)
    t = frame.treatment.to_numpy(dtype=np.int64)
    y = frame.visit.to_numpy(dtype=np.float32)
    indices = np.arange(len(x))
    strata = 2 * t + y
    train, rest = train_test_split(indices, test_size=0.30, stratify=strata, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=strata[rest], random_state=SEED)
    mean = x[train].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x[train].std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale == 0] = 1
    scaled = np.clip((x - mean) / scale, -12, 12)
    e = float(t[train].mean())
    z_val = pseudo_outcomes(t[val], y[val], e)
    z_test = pseudo_outcomes(t[test], y[test], e)
    print(f"Available {sum(shard_sizes):,}; sample {len(x):,}; train {len(train):,}; e={e:.6f}", flush=True)

    logistic = []
    for arm in (0, 1):
        rows = train[t[train] == arm]
        logistic.append(LogisticRegression(C=1.0, max_iter=400).fit(scaled[rows], y[rows]))

    fits = {alpha: fit_deep(scaled[train], t[train], y[train], scaled[val], z_val, e, alpha)
            for alpha in ALPHAS}
    # Keep the decision-focused model as the application's main method. Alpha=0 is the ablation.
    deep, checkpoint, _ = fits[0.2]
    deep_params = export_deep(deep)
    params = {"mean": mean, "scale": scale, **deep_params,
              "logistic_w": np.column_stack([m.coef_[0] for m in logistic]),
              "logistic_b": np.asarray([m.intercept_[0] for m in logistic])}
    np.savez_compressed(args.output / "models.npz", **params)
    portable = Predictors(args.output / "models.npz")
    with torch.no_grad():
        reference = deep(torch.from_numpy(scaled[test[:2000]])).sigmoid().numpy()
    np.testing.assert_allclose(portable.outcome_probabilities(x[test[:2000]], "dfum"), reference, atol=1e-6)

    with torch.no_grad():
        baseline_deep = fits[0.0][0](torch.from_numpy(scaled[test])).sigmoid().diff(dim=1).squeeze(1).numpy()
    scores = {name: portable.score(x[test], name) for name in ("dfum", "t_learner")}
    scores["deep_bce"] = baseline_deep
    scores["response_ranking"] = portable.outcome_probabilities(x[test], "t_learner")[:, 1]
    results, curves = {}, {}
    for name, values in scores.items():
        results[name], curves[name] = evaluate(values, z_test)
    results["random"] = {
        "auuc_per_1000": float(z_test.mean() * 500), "qini_per_1000": 0.0,
        "budgets": {str(q): {"uplift_pp": float(z_test.mean() * 100),
                             "rows": len(test) * q // 100} for q in BUDGETS},
    }
    tested_predictions = scores["dfum"]
    failure = analyze_failures(x[train], x[test], y[test], tested_predictions, z_test)
    subgroups = {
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
    median = failure["feature_medians"]["f0"]

    splits = {}
    for name, rows in {"train": train, "validation": val, "test": test}.items():
        splits[name] = {"rows": len(rows), "treated": int(t[rows].sum()), "visits": int(y[rows].sum()),
                        "control_visit_rate": float(y[rows][t[rows] == 0].mean()),
                        "treated_visit_rate": float(y[rows][t[rows] == 1].mean())}
    summary = {"dataset": DATASET, "dataset_revision": DATASET_REVISION, "available_rows": sum(shard_sizes),
               "sampled_rows": len(x), "sampled_per_shard": sampled, "shard_sha256": CHECKSUMS,
               "seed": SEED, "propensity": e, "splits": splits,
               "deep": {"primary_alpha": 0.2, "epoch": checkpoint[1], "batch_size": BATCH_SIZE,
                        "temperature": TEMPERATURE, "epochs": EPOCHS, "learning_rate": 0.002,
                        "checkpoints": {str(alpha): {"epoch": fit[1][1], "history": fit[2]}
                                        for alpha, fit in fits.items()}},
               "metrics": results, "deep_subgroups": subgroups, "f0_training_median": median,
               "failure_analysis": failure}
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    first = curves["dfum"]
    table = pd.DataFrame({"fraction": first[:, 0], "random": first[:, 2],
                          **{name: curve[:, 1] for name, curve in curves.items()}})
    table.to_csv(args.output / "gain_curves.csv", index=False)

    # Synthetic demo candidates use independently sampled marginal quantiles.
    # They contain no copied source rows or treatment and outcome labels.
    grid = np.linspace(0.02, 0.98, 257)
    marginal = np.quantile(x[train], grid, axis=0)
    rng = np.random.default_rng(SEED + 1)
    demo = pd.DataFrame({name: np.interp(rng.uniform(0.02, 0.98, 120), grid, marginal[:, i])
                         for i, name in enumerate(FEATURES)})
    demo.insert(0, "user_id", [f"demo-{i:03d}" for i in range(1, len(demo) + 1)])
    demo.to_csv(args.output / "sample_candidates.csv", index=False, float_format="%.9g")
    browser = {"features": FEATURES, "mean": mean.tolist(), "scale": scale.tolist(),
               "layers": [{"weights": deep_params[f"deep_w{i}"].tolist(),
                           "bias": deep_params[f"deep_b{i}"].tolist()} for i in range(4)]}
    (args.output / "deep_model.json").write_text(json.dumps(browser, separators=(",", ":")) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
