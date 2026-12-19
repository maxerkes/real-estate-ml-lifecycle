from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.main import app, model_service
from app.schemas import PredictRequest


@pytest.fixture
def client(monkeypatch):

    def fake_load():

        model_service.model = MagicMock()

        model_service.model.predict.return_value = [
            250000.0
        ]

        model_service.model_version = "1"
        model_service.run_id = "test-run"

        model_service.features = list(
            PredictRequest.model_fields.keys()
        )

    monkeypatch.setattr(
        model_service,
        "load",
        fake_load,
    )

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_version(client):

    response = client.get("/version")

    assert response.status_code == 200

    data = response.json()

    assert data["service_version"] == "1.1.0"
    assert data["model_name"] == "madrid-price-predictor"
    assert data["model_version"] == "1"
    assert data["run_id"] == "test-run"
    assert data["n_features"] == 36


def test_predict(client, valid_payload):

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] == 250000.0
    assert data["currency"] == "EUR"
    assert data["model_version"] == "1"

    UUID(data["request_id"])


def test_unique_request_ids(client, valid_payload):

    first = client.post(
        "/predict",
        json=valid_payload,
    )

    second = client.post(
        "/predict",
        json=valid_payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert (
        first.json()["request_id"]
        != second.json()["request_id"]
    )


def test_predict_with_missing_values(
    client,
    valid_payload,
):

    valid_payload["FLOORCLEAN"] = None
    valid_payload["FLATLOCATIONID"] = None
    valid_payload["CADASTRALQUALITYID"] = None

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "field, value",
    [
        ("CONSTRUCTEDAREA", -100),
        ("ROOMNUMBER", -1),
        ("HASLIFT", 2),
        ("FLOORCLEAN", 4.5),
        ("CADASTRALQUALITYID", 15),
        ("LATITUDE", 90.0),
        ("LONGITUDE", 100.0),
        ("CONSTRUCTEDAREA", "100"),
        ("PRICE", 300000),
    ],
)
def test_invalid_input(
    client,
    valid_payload,
    field,
    value,
):

    valid_payload[field] = value

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 422

    model_service.model.predict.assert_not_called() # type: ignore


def test_missing_required_feature(
    client,
    valid_payload,
):

    del valid_payload["CONSTRUCTEDAREA"]

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 422

    model_service.model.predict.assert_not_called() # type: ignore


def test_prediction_failure(client, valid_payload):

    model_service.model.predict.side_effect = ( # type: ignore
        RuntimeError("Internal model error")
    )

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 500

    detail = response.json()["detail"]

    assert detail["message"] == "Prediction failed"
    assert "request_id" in detail

    assert "Internal model error" not in response.text


@pytest.mark.parametrize(
    "prediction",
    [
        float("nan"),
        float("inf"),
        -100.0,
        0.0,
    ],
)
def test_invalid_model_prediction(
    client,
    valid_payload,
    prediction,
):

    model_service.model.predict.return_value = [ # type: ignore
        prediction
    ]

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 500


def test_model_unavailable(client, valid_payload):

    model_service.model = None

    health_response = client.get("/health")
    version_response = client.get("/version")

    predict_response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert health_response.status_code == 503
    assert version_response.status_code == 503
    assert predict_response.status_code == 503


def test_request_id_header(client, valid_payload):

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 200

    assert (
        response.headers["X-Request-ID"]
        == response.json()["request_id"]
    )


def test_invalid_request_has_request_id(
    client,
    valid_payload,
):

    valid_payload["CONSTRUCTEDAREA"] = -100

    response = client.post(
        "/predict",
        json=valid_payload,
    )

    assert response.status_code == 422

    UUID(response.headers["X-Request-ID"])


def test_request_logging(
    client,
    valid_payload,
    caplog,
):

    import json
    import logging

    with caplog.at_level(
        logging.INFO,
        logger="ml_service.requests",
    ):

        response = client.post(
            "/predict",
            json=valid_payload,
        )

    assert response.status_code == 200

    records = [
        json.loads(record.message)
        for record in caplog.records
        if record.name == "ml_service.requests"
    ]

    assert len(records) == 1

    record = records[0]

    assert record["event"] == "http_request"
    assert record["method"] == "POST"
    assert record["path"] == "/predict"
    assert record["status_code"] == 200
    assert record["latency_ms"] >= 0
    assert record["model_version"] == "1"

    assert (
        record["request_id"]
        == response.json()["request_id"]
    )
