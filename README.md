---
title: Ad Uplift Planner
emoji: 📊
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.9.0
app_file: app.py
pinned: false
---

# Deep Uplift Modeling for Budget-Constrained Ad Targeting

[Vanderbilt DS 5660 project instructions](https://docs.google.com/document/d/1e_dg6aC_0nMDxn5qRDg4e58rhaldrjnkKNw2LGxf7u8/edit) · [Live application](https://jingyu-ruan.github.io/budget-constrained-ad-uplift/) · [Run locally](#run-locally)

Ad Uplift Planner estimates the incremental probability of a website visit under advertising assignment. Upload an anonymized tabular CSV, choose a headcount budget, and export the populations ranked by estimated treatment effect. The browser app uses the trained four-layer model and processes CSVs locally in the browser.

## Use the app

1. Choose **Use sample data** or upload a UTF-8 CSV with finite numeric columns `f0` through `f11`. The optional `user_id` column is used for display and export. The supplied sample is synthetic.
2. Set the budget and select **Rank candidates**. A budget of 10% for 120 eligible rows selects 12. Ties use input order, and the count is rounded down.
3. View predicted uplift in percentage points and download the full ranked CSV. The model-estimated incremental visits are the sum of the selected scores, expressed as probabilities. Negative estimates can occur when a budget fills into low-scoring rows.

## Experiment

Criteo Uplift v2.1 contains 13,979,592 anonymized records from ad incrementality tests. Training uses a seeded, proportional sample of one million rows drawn without replacement across all four Parquet shards. The model receives only the 12 input features. The treatment flag provides randomized assignment, while `visit` is the binary outcome. The split is stratified on the joint treatment and outcome with 700,000 training, 150,000 validation and 150,000 test rows. The training visit rate is 4.72% and the treated share is 85.02%.

The central model is a 12 → 64 → 32 → 16 → 2 MLP with three ReLU hidden layers and one outcome logit per treatment arm. Factual binary cross-entropy trains the observed arm. A propensity-weighted, sigmoid-relaxed Top-K objective steers estimated gains at 10% and 20%. The held-out test set evaluates the resulting policies. The full objective, data provenance, serialized checkpoints, and metric definitions are in the code and artifacts.

| Ranking method | AUUC / 1,000 | Qini / 1,000 | Top 10% uplift (pp) | Top 20% uplift (pp) |
| --- | ---: | ---: | ---: | ---: |
| Deep Top-K | 9.973 | 5.114 | 9.245 | 5.184 |
| Logistic T-learner | 9.600 | 4.740 | 9.078 | 4.549 |
| Deep model with BCE only | 9.279 | 4.419 | 8.707 | 4.633 |
| Response ranking | 8.613 | 3.753 | 6.646 | 4.108 |
| Random targeting | 4.860 | 0.000 | 0.972 | 0.972 |

Cumulative gain is inverse-propensity-weighted incremental visits per 1,000 eligible. AUUC integrates this gain over the budget fraction. Qini integrates the excess gain above the theoretical random line. The fixed-budget uplift is per selected candidate. The metrics characterize this benchmark sample and one split.

![Cumulative uplift gain on held-out Criteo data](docs/uplift-gain.png)

## Failure analysis

Held-out diagnostics for Deep Top-K are stored under `failure_analysis` in `artifacts/metrics.json` (and copied to `docs/`). They cover predicted-score tails, a denser budget sweep, and median splits on `f0`, `f6`, and `f9`.

| Diagnostic | Finding on the 150,000-row test split |
| --- | --- |
| Negative predicted uplift | **25.6%** of rows have a negative score (mean 0.50 pp; p1 ≈ −5.07 pp, p99 ≈ 12.19 pp) |
| Budget expansion | Selected uplift falls from **14.36 pp** at 5% to **9.25 / 5.18 / 2.09 pp** at 10% / 20% / 50% |
| Still beats random? | Budgets 5%–50% all keep a positive vs-random 95% CI on the full test set |
| Weak subgroups (top 20%) | `f0` and `f6` **above** the training median: uplift ≈ 0.03 pp and 0.13 pp; CIs include zero |
| Stronger subgroups | `f0`/`f6` at or below median, and `f9` above median, retain clear gains vs random |

Practical reading: the global ranking is useful, but large budgets dilute average lift by admitting near-zero or negative scores, and some feature regimes are effectively no better than random. Re-run with `python -m uplift.analyze_failures` after a retrain, or rely on the failure block written by `python -m uplift.train`.

## Run locally

Tested with Python 3.12 on Linux. Use a virtual environment.

```bash
git clone https://github.com/jingyu-ruan/budget-constrained-ad-uplift.git
cd budget-constrained-ad-uplift
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open `http://localhost:7860` for Gradio. Deep Top-K is the default. The logistic T-learner is available as a comparison. Gradio also runs on Hugging Face Spaces when these project files are copied to a Gradio Space. The deployed browser version is based on `docs/` and can be served locally with `python -m http.server 8086 --directory docs`.

### Retrain and export

```bash
python -m pip install -r requirements-train.txt
python -m uplift.train --data-dir data --rows 1000000
python -m uplift.plot
# Or, without retraining, refresh failure diagnostics from models.npz:
python -m uplift.analyze_failures --data-dir data --rows 1000000
cp artifacts/{deep_model.json,metrics.json,sample_candidates.csv} docs/
```

Training downloads about 350 MB, validates the four SHA-256 digests, fits both neural objectives and the logistic baseline, and saves results under `artifacts/`. The test metrics use the same held-out rows across methods, with checkpoint selection performed on validation. `deep_model.json` stores the actual trained weights and preprocessing parameters. `models.npz` stores the same weights plus the logistic model for Gradio. Training and `analyze_failures` both write the expanded `failure_analysis` block into `metrics.json`. The shipped app requires no training download.

## Sources and use

- Eustache Diemert, Artem Betlei, Christophe Renaudin, and Massih-Reza Amini. *A Large Scale Benchmark for Uplift Modeling* (2018). [Paper](https://openreview.net/pdf?id=Q83-QeTB9lS) · [Data card and CC BY-NC-SA 4.0 license](https://huggingface.co/datasets/criteo/criteo-uplift)
- Yuquan (Althea) Chen. *Decision-Focused Uplift Modeling*. The Top-K training idea was adapted into a PyTorch implementation with a three-hidden-layer model, seeded evaluation, and deployable inference. [Reference notebook at commit 5276f39](https://github.com/althea-yuquan-chen/Decision-Focused-Uplift-Modeling/blob/5276f39/code/my_dfum_criteo_topk.ipynb)
- The raw Criteo records are excluded. The bundled weights and derived benchmark artifacts are for educational, non-commercial use under the dataset's CC BY-NC-SA 4.0 terms. The uploaded features must use the same anonymized feature definitions and scale.
- OpenAI Codex assisted with implementation, reproducible training, evaluation, testing, and documentation.
