"""Inference and CSV ranking. NumPy arrays are loaded without pickle."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [f"f{i}" for i in range(12)]
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
LABELS = {
    "dfum": "Deep top-K model",
    "t_learner": "Logistic T-learner",
}
MAX_ROWS = 50_000
MAX_BYTES = 20 * 1024 * 1024


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -60, 60)))


def sort_scores(scores):
    """Leave ties in source order."""
    return np.argsort(-scores, kind="stable")


def budget_count(n_rows, percent):
    percent = float(percent)
    if not 0 <= percent <= 100:
        raise ValueError("Budget must be between 0% and 100%.")
    return int(np.floor(n_rows * percent / 100))


def feature_matrix(frame):
    missing = [name for name in FEATURES if name not in frame]
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(missing)}.")
    try:
        values = frame[FEATURES].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("All features f0 through f11 must be numbers.") from error
    if not np.isfinite(values).all() or (np.abs(values) > np.finfo(np.float32).max).any():
        raise ValueError("Every feature must be a finite 32-bit number. Check for blanks or overflow.")
    return values.astype(np.float32)


def read_csv(path):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("The CSV exceeds the 20 MB upload limit.")
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = csv.reader(stream, strict=True)
            header = next(records, [])
            if len(header) != len(set(header)):
                raise ValueError("Each column name must appear once.")
            rows = []
            for record in records:
                if not record:
                    continue
                if len(record) != len(header):
                    raise ValueError(f"CSV line {records.line_num} has the wrong number of fields.")
                if len(rows) == MAX_ROWS:
                    raise ValueError(f"Upload at most {MAX_ROWS:,} rows at a time.")
                rows.append(record)
        frame = pd.DataFrame(rows, columns=header)
    except (UnicodeError, csv.Error) as error:
        raise ValueError("Upload a readable UTF-8 comma-separated CSV.") from error
    if frame.empty:
        raise ValueError("The CSV must include at least one data row.")
    return frame


class Predictors:
    def __init__(self, path=ARTIFACTS / "models.npz"):
        with np.load(path, allow_pickle=False) as artifact:
            self.weights = dict(artifact.items())

    def outcome_probabilities(self, features, model):
        weights = self.weights
        x = np.clip((features - weights["mean"]) / weights["scale"], -12, 12)
        if model == "t_learner":
            return sigmoid(x @ weights["logistic_w"] + weights["logistic_b"])
        for index in range(3):
            x = np.maximum(x @ weights[f"deep_w{index}"] + weights[f"deep_b{index}"], 0)
        return sigmoid(x @ weights["deep_w3"] + weights["deep_b3"])

    def score(self, features, model):
        if model not in ("dfum", "t_learner"):
            raise ValueError(f"Unknown model: {model}")
        prob = self.outcome_probabilities(features, model)
        return prob[:, 1] - prob[:, 0]

    def rank(self, frame, model, percent):
        scores = self.score(feature_matrix(frame), model)
        order = sort_scores(scores)
        count = budget_count(len(frame), percent)
        # Neutralize spreadsheet formulas in optional identifiers in the exported CSV.
        if "user_id" in frame:
            ids = frame["user_id"].astype(str).tolist()
            ids = [f"'{value}" if value.lstrip().startswith(("=", "+", "-", "@")) or
                   value.startswith(("\t", "\r", "\n")) else value for value in ids]
        else:
            ids = [f"row-{index + 1}" for index in range(len(frame))]
        return pd.DataFrame({
            "rank": np.arange(1, len(frame) + 1),
            "user_id": np.asarray(ids)[order],
            "input_row": order + 1,
            "predicted_uplift_pp": np.round(scores[order] * 100, 5),
            "selected": np.arange(len(frame)) < count,
        }), float(scores[order[:count]].sum())
