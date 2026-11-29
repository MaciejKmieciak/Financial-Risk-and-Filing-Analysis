from fastapi.testclient import TestClient

import src.api as api_module


class DummyInferenceEngine:
    model_version = "mlp_v1_test"

    def predict_probabilities(self, items) -> list[float]:
        return [0.15 for _ in items]


def valid_payload() -> dict:
    return {
        "external_id": "test_app_001",
        "person_age": 32,
        "person_income": 65000.0,
        "person_emp_length": 5.0,
        "loan_amnt": 9000.0,
        "loan_int_rate": 9.8,
        "loan_percent_income": 0.14,
        "cb_person_cred_hist_length": 7,
        "person_home_ownership": "MORTGAGE",
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
        "cb_person_default_on_file": "N",
    }


def test_health_endpoint_returns_ok(monkeypatch) -> None:
    api_module.app.state.engine = DummyInferenceEngine()
    monkeypatch.setattr(api_module, "check_db_health", lambda: True)

    client = TestClient(api_module.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": "mlp_v1_test"}


def test_predict_endpoint_persists_and_returns_response(monkeypatch) -> None:
    api_module.app.state.engine = DummyInferenceEngine()
    monkeypatch.setattr(
        api_module,
        "save_predictions_batch",
        lambda records, model_version: [(101, 202) for _ in records],
    )

    client = TestClient(api_module.app)
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["application_id"] == 101
    assert body["prediction_id"] == 202
    assert body["model_version"] == "mlp_v1_test"
    assert body["default_probability"] == 0.15
    assert body["predicted_label"] == 0


def test_predict_rejects_underage_or_invalid_grade(monkeypatch) -> None:
    api_module.app.state.engine = DummyInferenceEngine()
    client = TestClient(api_module.app)

    underage = valid_payload()
    underage["person_age"] = 17
    assert client.post("/predict", json=underage).status_code == 422

    bad_grade = valid_payload()
    bad_grade["loan_grade"] = "Z"
    assert client.post("/predict", json=bad_grade).status_code == 422