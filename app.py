"""Flask service: serves the UI and the /api/detect endpoint."""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from anomaly import DataError, detect, evaluate, explain, load_numeric, split_labels

BASE_DIR = Path(__file__).parent
SAMPLE_DIR = BASE_DIR / "sample_data"
MAX_EXPLAINED = 100  # explain the most anomalous rows only, to keep responses small

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload cap


@app.errorhandler(DataError)
def handle_data_error(err):
    return jsonify(error=str(err)), 400


@app.errorhandler(413)
def handle_too_large(_):
    return jsonify(error="File is too large (5 MB max)."), 413


def read_source() -> pd.DataFrame:
    """Read the dataset from an uploaded file or a bundled sample."""
    upload = request.files.get("file")
    if upload:
        try:
            return pd.read_csv(io.BytesIO(upload.read()))
        except Exception as exc:
            raise DataError(f"Could not parse CSV: {exc}") from exc

    sample = request.form.get("sample")
    if sample:
        path = (SAMPLE_DIR / Path(sample).name).with_suffix(".csv")  # blocks path traversal
        if not path.is_file():
            raise DataError("Unknown sample dataset.")
        return pd.read_csv(path)
    raise DataError("Upload a CSV file or choose a sample dataset.")


def parse_float(name, default):
    try:
        return float(request.form.get(name, default))
    except ValueError as exc:
        raise DataError(f"{name} must be a number.") from exc


@app.get("/")
def index():
    samples = sorted(p.stem for p in SAMPLE_DIR.glob("*.csv"))
    return render_template("index.html", samples=samples)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/api/detect")
def api_detect():
    df, truth = split_labels(read_source())
    numeric = load_numeric(df)
    all_columns = list(numeric.columns)

    requested = [c for c in request.form.get("features", "").split(",") if c]
    features = [c for c in requested if c in all_columns] or all_columns
    if len(features) < 2:
        raise DataError("Select at least two features.")

    result = detect(numeric[features],
                    contamination=parse_float("contamination", 0.05),
                    n_estimators=int(parse_float("n_estimators", 100)))

    flagged = np.flatnonzero(result.labels)
    top = flagged[np.argsort(-result.scores[flagged])][:MAX_EXPLAINED]

    return jsonify(
        explanations=explain(numeric[features], top),
        truth=None if truth is None else truth.tolist(),
        evaluation=None if truth is None else evaluate(truth, result.labels, result.scores),
        columns=all_columns,
        features=features,
        n_rows=len(numeric),
        n_anomalies=int(result.labels.sum()),
        threshold=result.threshold,
        scores=result.scores.round(4).tolist(),
        labels=result.labels.tolist(),
        data={c: numeric[c].round(4).tolist() for c in all_columns},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
