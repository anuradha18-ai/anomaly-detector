import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app  # noqa: E402


@pytest.fixture
def client():
    return app.test_client()


def post(client, **data):
    return client.post("/api/detect", data=data, content_type="multipart/form-data")


def test_index_and_health(client):
    assert client.get("/").status_code == 200
    assert client.get("/health").json == {"status": "ok"}


@pytest.mark.parametrize("sample", ["transactions", "network_traffic", "quality_control"])
def test_samples_detect_expected_share(client, sample):
    body = post(client, sample=sample, contamination="0.05", n_estimators="100").json
    assert body["n_anomalies"] == pytest.approx(0.05 * body["n_rows"], abs=2)
    assert len(body["scores"]) == len(body["labels"]) == body["n_rows"]


def test_contamination_changes_result(client):
    low = post(client, sample="transactions", contamination="0.02").json["n_anomalies"]
    high = post(client, sample="transactions", contamination="0.2").json["n_anomalies"]
    assert high > low


def test_upload_csv(client):
    csv = "a,b\n" + "\n".join(f"{i % 5},{i % 7}" for i in range(60)) + "\n500,500\n"
    body = post(client, file=(io.BytesIO(csv.encode()), "x.csv"), contamination="0.05").json
    assert body["labels"][-1] == 1  # the obvious outlier is flagged


@pytest.mark.parametrize("data", [
    {},
    {"sample": "does_not_exist"},
    {"sample": "transactions", "contamination": "0.9"},
    {"sample": "transactions", "n_estimators": "5"},
    {"sample": "transactions", "contamination": "abc"},
])
def test_bad_requests_return_400(client, data):
    assert post(client, **data).status_code == 400


def test_non_numeric_csv_rejected(client):
    resp = post(client, file=(io.BytesIO(b"name,city\nbob,x\n"), "x.csv"))
    assert resp.status_code == 400


def test_threshold_separates_anomalies(client):
    b = post(client, sample="transactions", contamination="0.09").json
    flagged = [s for s, l in zip(b["scores"], b["labels"]) if l]
    normal = [s for s, l in zip(b["scores"], b["labels"]) if not l]
    assert min(flagged) > b["threshold"] >= max(normal)


def test_label_column_is_used_for_evaluation_not_as_feature(client):
    body = post(client, sample="transactions", contamination="0.04").json
    assert "is_anomaly" not in body["columns"]
    assert body["evaluation"]["recall"] > 0.9
    assert body["evaluation"]["tp"] + body["evaluation"]["fn"] == 20


def test_explanations_cover_flagged_rows_only(client):
    body = post(client, sample="transactions", contamination="0.04").json
    explained = {int(k) for k in body["explanations"]}
    flagged = {i for i, l in enumerate(body["labels"]) if l}
    assert explained and explained <= flagged
    assert {e["feature"] for v in body["explanations"].values() for e in v} <= set(body["features"])


def test_unlabelled_csv_has_no_evaluation(client):
    csv = "a,b\n" + "\n".join(f"{i % 5},{i % 7}" for i in range(60)) + "\n"
    body = post(client, file=(io.BytesIO(csv.encode()), "x.csv")).json
    assert body["evaluation"] is None and body["truth"] is None
