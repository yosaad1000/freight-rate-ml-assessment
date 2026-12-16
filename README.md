# Freight rate prediction

Saad Sayed — Spotter AI, Machine Learning Engineer assessment.

The task is to predict `posted_rate` for every load in `data/validation.csv` (12,000 rows, November–December 2025) and to fill the fixed December lane that `score.py` charts. Labeled development data is `data/train_test.csv` (January–October 2025). The two files do not share a date.

The model I would submit is a switch. On days when quotes fall with distance, the prediction is `distance × quote_signal`. On every other day, including all 61 days in the file to score, it is LightGBM with absolute error on `log(posted_rate)`, plus the past rate per mile of the lane and of the origin. Those history features use only earlier days.

I chose it on a rolling-origin check: train before the test month, stop on the last 21 days, test the next month, April through October. The decision is the mean over May, July, August, and October. That mean is **$100.18 ± $10.59**. The same switch without lane history, which is the earlier submission, is **$114.73 ± $13.02** on those months. June and September stay on miles times the quote, MAE **$77.30**. The original blocked August protocol is still **$102.62** (836 trees) and is in the report for continuity. The rolling August fold of the lane switch is **$89.17**.

An outlier classifier on features only has mean AUC **0.495**. I did not add a specialist. Adversarial validation of the labeled file against November–December has AUC **0.840**, mostly from a lower market index.

**Submission files**

| File | What it is |
| --- | --- |
| `validation_predictions.csv` | **Final submission**: lane-switch (v2) predictions, 12,000 rows, columns `load_id,predicted_rate` |
| `scorer_results_v2/candidate_december.png` | **Submitted December chart**, drawn from the lane-switch December predictions in `data/december_chart_inputs_v2.csv` |
| `validation_predictions_v2.csv` | Identical copy of the final `validation_predictions.csv` (same SHA-256) |
| `validation_predictions_v1.csv` | Earlier model, kept for comparison |
| `scorer_results/candidate_december.png` | Earlier December chart |

The write-up (`report.pdf` and `report.docx`) and `notebooks/solution.ipynb` call the final predictions `validation_predictions_v2.csv`. That file holds the same predictions that are now in `validation_predictions.csv`.

Spotter scores the 12,000 loads after submission. These figures are the checks I can run on the labeled file.

## Open in Colab

`notebooks/solution.ipynb` installs dependencies, loads the data from this repository, trains both models, writes both prediction files, and runs `score.py`.

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **File → Upload notebook** and select `notebooks/solution.ipynb`.
3. Run all cells. The setup cell installs `requirements.txt`. When it is running on Colab, it clones this repository first.

The badge below opens `notebooks/solution.ipynb` in Colab:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yosaad1000/freight-rate-ml-assessment/blob/main/notebooks/solution.ipynb)

The clone URL is set in the notebook as `REPO_URL`. If you are using a fork, set `REPO_URL` to your fork. If Colab cannot clone the repository, upload `notebooks/solution.ipynb` with **File → Upload notebook** instead.

## Setup

From the repository root, with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tested with LightGBM 4.7.0, CatBoost 1.2.10, and scikit-learn 1.10.0, which `requirements.txt` pins. Pandas, NumPy, and Matplotlib use the ranges above. `score.py` needs those three. The lane model needs LightGBM. `src/rolling_cv.py` also needs CatBoost and scikit-learn. The report script needs `python-docx`, and `report.pdf` needs LibreOffice (`soffice`) on the machine.

## Run

From the repository root:

To reproduce the final submission:

```bash
python src/train_v2.py
python src/predict_v2.py
Copy-Item validation_predictions_v2.csv validation_predictions.csv   # macOS/Linux: cp validation_predictions_v2.csv validation_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs_v2.csv --output-dir scorer_results_v2
```

To reproduce everything, including the earlier model and the comparison:

```bash
python src/train.py
python src/predict.py
python score.py --predictions validation_predictions_v1.csv --december-predictions data/december_chart_inputs.csv
python src/rolling_cv.py
python src/train_v2.py
python src/predict_v2.py
python score.py --predictions validation_predictions_v2.csv --december-predictions data/december_chart_inputs_v2.csv --output-dir scorer_results_v2
python src/build_report.py
```

`src/train.py` fits the original time-blocked checks and writes `artifacts/metrics.json`, `artifacts/regime_correlation.png`, and `models/rate_model.txt`.

`src/predict.py` writes the earlier model's predictions. **Careful:** it writes them to `validation_predictions.csv`, which now holds the final lane-switch predictions, and it refills `predicted_rate` in `data/december_chart_inputs.csv`. After running it, restore the final file with `Copy-Item validation_predictions_v2.csv validation_predictions.csv` (`cp` on macOS/Linux). To keep the earlier output under its own name instead, run `Copy-Item validation_predictions.csv validation_predictions_v1.csv` right after `src/predict.py`, then restore the final file.

`src/rolling_cv.py` writes `artifacts/rolling_cv.json` and `artifacts/worst_misses.csv`. It takes a few minutes.

`src/train_v2.py` refits the chosen lane model on every labeled row through 31 October and writes `models/rate_model_v2.txt`. It checks that the August fold still matches the saved rolling MAE before it saves.

`src/predict_v2.py` writes `validation_predictions_v2.csv` and `data/december_chart_inputs_v2.csv`. Copy `validation_predictions_v2.csv` to `validation_predictions.csv` to refresh the final submission file.

`score.py` is the assessment scorer, unchanged. It checks that the predictions file has exactly the columns `load_id,predicted_rate` and 12,000 rows, checks the 31 December rows, and draws the December chart. The call with `--output-dir scorer_results_v2` writes `scorer_results_v2/candidate_december.png`, the submitted chart, and leaves the earlier chart in place.

`src/build_report.py` rebuilds `report.docx` and, if LibreOffice is installed, `report.pdf`, using only the numbers in the artifacts.

## Repository layout

| Path | What it is |
| --- | --- |
| `data/train_test.csv` | Labeled development loads |
| `data/validation.csv` | 12,000 loads to score |
| `data/validation_predictions_template.csv` | Output column order and ids |
| `data/december_chart_inputs.csv` | Fixed December lane, with `predicted_rate` filled |
| `src/features.py` | Cleaning, both regime cuts, lane history, model matrix |
| `src/model.py` | LightGBM fit and the quote / tree switch |
| `src/train.py` | Original time-blocked evaluation and refit |
| `src/predict.py` | Earlier model's validation file (written to `validation_predictions.csv`) and December file |
| `src/rolling_cv.py` | Rolling-origin comparison |
| `src/train_v2.py` | Lane model refit through 31 October |
| `src/predict_v2.py` | `validation_predictions_v2.csv` (copy of the final submission) and the new December file |
| `src/build_report.py` | Report from the saved metrics |
| `notebooks/solution.ipynb` | End-to-end notebook |
| `validation_predictions.csv` | Final submission: lane-switch predictions |
| `validation_predictions_v2.csv` | Identical copy of the final submission |
| `validation_predictions_v1.csv` | Earlier model's predictions |
| `scorer_results_v2/candidate_december.png` | Submitted December chart (lane model) |
| `scorer_results/candidate_december.png` | Earlier chart |
| `report.docx`, `report.pdf` | Write-up |
| `score.py` | Assessment scorer |

## Data files

The brief asks for a repository with code, dependencies, and run instructions. It does not say to leave the data out. The CSVs are in `data/` so a fresh clone, including the Colab notebook, can train without a separate download. `train_test.csv` is 5.7 MB.

## Reproducibility

Seed 42. LightGBM is run in deterministic mode with 4 threads. Retraining with LightGBM 4.7.0 reproduces `artifacts/metrics.json`. The earlier booster is `models/rate_model.txt`. The lane booster is `models/rate_model_v2.txt`. Both prediction scripts load a saved model, so scoring does not require a refit. `src/train_v2.py` does refit the August fold once, to confirm the lane history still matches `artifacts/rolling_cv.json`.
