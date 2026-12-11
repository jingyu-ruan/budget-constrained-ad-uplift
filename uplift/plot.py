"""Build the held-out gain figure shipped with the demo."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .predict import ARTIFACTS, ROOT


def main():
    curves = pd.read_csv(ARTIFACTS / "gain_curves.csv")
    fig, ax = plt.subplots(figsize=(8.8, 5.04), dpi=125)
    styles = [
        ("dfum", "Deep Top-K", "#095d47", "-", 2.8),
        ("t_learner", "Logistic T-learner", "#1e57a1", "-", 1.6),
        ("deep_bce", "Deep model, BCE only", "#ac5b15", "--", 1.7),
        ("response_ranking", "Response ranking", "#97549a", "-.", 1.5),
        ("random", "Random targeting", "#526168", ":", 2.0),
    ]
    for column, label, color, line, width in styles:
        ax.plot(100 * curves["fraction"], curves[column], label=label, color=color,
                linestyle=line, linewidth=width)
    for budget in (10, 20):
        ax.axvline(budget, color="#899d96", linewidth=0.8, linestyle="--", alpha=0.8)
    ax.set(xlabel="Candidates targeted (%)", ylabel="Estimated incremental visits per 1,000 eligible",
           xlim=(0, 100), title="Criteo held-out cumulative gain")
    ax.grid(axis="y", color="#e3eae7")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "uplift-gain.png", facecolor="white")


if __name__ == "__main__":
    main()
