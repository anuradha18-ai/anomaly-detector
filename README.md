# Isolation Forest Anomaly Detector

> **Live demo:** https://anomaly-detector-jhn1.onrender.com 

An interactive web tool that finds outliers in tabular data with scikit-learn's **Isolation Forest**.
Upload a CSV (or pick an example), move the sliders, and the Plotly charts update live, no page refresh.

## Features
- **Flask back end**: `POST /api/detect` accepts a CSV upload or a bundled sample and returns anomaly scores and labels.
- **Plotly.js front end**: scatter plot with anomalies in red, a score histogram with the decision threshold, and a top-anomalies table.
- **Live controls**: `contamination` and `n_estimators` sliders (debounced; stale requests are cancelled), axis selectors, and feature checkboxes.
- **Explainability**: every flagged row shows *why* (e.g. `amount ↑ 126σ, distance_from_home_km ↑ 122σ`), using robust z-scores (median/MAD) against typical values. Hover over a red point to see the same reason.
- **Accuracy mode**: if the CSV has a 0/1 ground-truth column named `is_anomaly` (or `label`, `anomaly`, `outlier`, `is_outlier`), the tool excludes it from the model and reports precision, recall, F1 and ROC AUC. Missed anomalies appear as orange diamonds. The bundled samples include this column.
- **Export**: download the full results (original columns + `anomaly_score` + `is_anomaly`) as CSV.
- **Examples** in `sample_data/`: `transactions` (fraud), `network_traffic` (security), `quality_control` (manufacturing).
- **Deploy-ready**: `Procfile`, `render.yaml`, `Dockerfile`, `/health` endpoint, and tests.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                       # http://localhost:5000
```
Choose an example dataset in the sidebar and drag the sliders. Run the tests with `pytest`.

## Using your own data
CSV with a header row, at least 2 numeric feature columns and 10 rows (max 5 MB / 50,000 rows).
Non-numeric columns are ignored, and missing values are filled with the column median.
Features are standardised before modelling, so differing units are fine.

## Findings: tuning on the bundled data
Each sample has 4% injected anomalies and the model never sees the labels. Contamination is the setting that matters most:

| contamination | transactions P / R / F1 | network_traffic P / R / F1 | quality_control P / R / F1 |
|---|---|---|---|
| 0.02 (too low)  | 1.00 / 0.50 / 0.67 | 1.00 / 0.67 / 0.80 | 1.00 / 0.60 / 0.75 |
| 0.04 (true rate)| 1.00 / 1.00 / 1.00 | 0.75 / 1.00 / 0.86 | 0.83 / 1.00 / 0.91 |
| 0.05            | 0.80 / 1.00 / 0.89 | 0.60 / 1.00 / 0.75 | 0.67 / 1.00 / 0.80 |
| 0.30 (too high) | 0.13 / 1.00 / 0.24 | 0.10 / 1.00 / 0.18 | 0.11 / 1.00 / 0.20 |

- **ROC AUC is 1.0 everywhere**: the *ranking* of scores is perfect, so the model separates anomalies well. What changes with contamination is only *where the cut-off falls*. Too low misses anomalies (low recall); too high floods you with false alarms (low precision).
- In practice, set contamination from domain knowledge (expected fraud rate, defect rate) and use the score histogram to check that the threshold falls in a natural gap.

## Limitations
Isolation Forest scores points by how easily random splits isolate them. It struggles with anomalies that hide inside dense normal data, can lose contrast in very high-dimensional data, ignores categorical columns here, and needs a sensible contamination value because that alone sets the threshold.

## How the parameters behave
| Parameter | Effect |
|---|---|
| **contamination** | Share of points flagged. It sets the score threshold, so raising it flags more points (more recall, more false alarms). Use your expected anomaly rate. |
| **n_estimators** | Number of random trees. Few trees give noisy scores that change between runs; beyond ~100–200 results stabilise and only cost time. |

The model uses a fixed `random_state=42`, so identical inputs give identical results.
Scores are `-decision_function`, so **higher means more anomalous**. The dashed line in the histogram is the threshold.

## API
`POST /api/detect` (multipart form): `file` *or* `sample`, plus optional `contamination` (0.001–0.5),
`n_estimators` (10–500), `features` (comma-separated column names).
Returns `explanations` (top deviating features for the 100 most anomalous rows), `evaluation` and `truth` (null when the CSV has no label column), `scores`, `labels` (1 = anomaly), `threshold`, `n_rows`, `n_anomalies`, `columns`, `features`, `data`.
Errors return HTTP 400 with `{"error": "..."}`.

## Deployment
The app is stateless (every request carries its data), so it scales across workers with no database.

**Render** (free tier): push to GitHub → *New → Blueprint* → select the repo. `render.yaml` configures everything.

**Heroku / Railway / any Procfile platform**
```bash
heroku create && git push heroku main
```

**Docker (Cloud Run, Fly.io, AWS App Runner, Azure Container Apps)**
```bash
docker build -t anomaly-detector .
docker run -p 8080:8080 anomaly-detector
# Cloud Run example
gcloud run deploy anomaly-detector --source . --allow-unauthenticated
```
The server reads the `PORT` environment variable. Health check path: `/health`.

## Project layout
```
app.py              Flask routes and request validation
anomaly.py          Isolation Forest logic (framework-independent)
generate_samples.py Recreates sample_data/*.csv
templates/ static/  UI (HTML, CSS, JS with Plotly)
tests/              pytest suite (run in CI via .github/workflows)
```

## Screenshots

**Contamination 0.04 (matches the true anomaly rate)**

![Contamination 0.04](docs/contamination-004.png)

**Contamination 0.03**

![Contamination 0.03](docs/contamination-003.png)

**Contamination 0.02 (too low)**

![Contamination 0.02](docs/contamination-002.png)

**Detected anomalies**

![Detected anomalies](docs/detected-anomalies.png)

**Threshold and CSV results**

![Threshold and CSV results](docs/threshold-and-csv-results.png)

**Quality control dataset**

![Quality control dataset](docs/quality-control-dataset.png)
