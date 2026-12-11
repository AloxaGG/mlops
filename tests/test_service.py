import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "service"))

import app as flask_app
import predict as prediction_models

TOKEN = "test-ci-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PAYLOAD = {"area": 56.0, "total_floors": 9, "rooms": 2, "floor": 5}


def make_test_predictor():
    """Мини-модель Ridge на 7 признаках вместо модели из MLflow."""
    X = prediction_models.to_frame([
        [35.0, 9, 1, 0, 0, True, False],
        [54.0, 12, 0, 1, 0, False, False],
        [78.0, 17, 0, 0, 1, False, True],
        [42.0, 5, 1, 0, 0, False, True],
    ])
    y = np.array([9_500_000, 14_200_000, 21_000_000, 11_000_000])
    reg = Ridge(alpha=1.0).fit(X, y)
    return lambda rows: reg.predict(prediction_models.to_frame(rows))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Flask-клиент с изолированной SQLite-базой и тестовой моделью."""
    monkeypatch.setattr(flask_app, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(flask_app, "TRAIN_FEATURES_PATH", str(tmp_path / "missing.csv"))
    monkeypatch.setitem(flask_app.tokens, TOKEN, "ci_user")
    flask_app.init_db()

    flask_app.app.config.update(
        TESTING=True, predictor=make_test_predictor(), model_name="ci_ridge_model"
    )
    with flask_app.app.test_client() as test_client:
        yield test_client


# ----------------------------- Модели -----------------------------
def test_baseline_predictor_contract():
    predictor = prediction_models.get_predictor("baseline_const")
    preds = predictor([[50.1, 9, 0, 0, 1, False, False], [88.0, 21, 0, 0, 1, False, True]])
    assert len(preds) == 2
    assert all(p > 0 and np.isfinite(p) for p in preds)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        prediction_models.get_predictor("no_such_model")


def test_parse_features():
    f = flask_app.parse_features({"area": "40", "rooms": "1", "total_floors": "9", "floor": "9"})
    assert f["total_meters"] == 40.0
    assert f["rooms_1"] and not f["rooms_2"]
    assert f["last_floor"] and not f["first_floor"]
    assert list(f) == list(prediction_models.FEATURES)


@pytest.mark.parametrize("bad", [
    {"area": "abc", "rooms": 1, "total_floors": 9, "floor": 2},
    {"area": 40, "rooms": 1, "total_floors": 5, "floor": 7},
    {"area": -1, "rooms": 1, "total_floors": 5, "floor": 2},
    {"rooms": 1},
])
def test_parse_features_rejects_bad_input(bad):
    with pytest.raises((ValueError, KeyError)):
        flask_app.parse_features(bad)


# ----------------------------- API и мониторинг -----------------------------
def test_api_requires_token(client):
    assert client.post("/api/numbers", json=PAYLOAD).status_code == 401
    bad = {"Authorization": "Bearer wrong"}
    assert client.post("/api/numbers", json=PAYLOAD, headers=bad).status_code == 401


def test_api_predict_and_sqlite_logging(client):
    resp = client.post("/api/numbers", json=PAYLOAD, headers=AUTH)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert 1_000_000 < body["data"] < 100_000_000

    records, stats = flask_app.get_dashboard_data(limit=10)
    assert stats["total"] == 1 and stats["ok_count"] == 1
    assert records[0]["raw_input"]["area"] == 56.0
    assert records[0]["latency_ms"] is not None

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "ci_ridge_model" in dash.get_data(as_text=True)


def test_api_bad_input_is_logged_as_error(client):
    resp = client.post("/api/numbers", json={"area": "abc"}, headers=AUTH)
    assert resp.status_code == 400
    assert resp.get_json()["status"] == "error"
    _, stats = flask_app.get_dashboard_data()
    assert stats["total"] == 1 and stats["ok_count"] == 0
    assert stats["error_rate"] == 1.0


def test_api_not_trained_model_returns_501(client):
    flask_app.app.config["predictor"] = prediction_models.get_predictor("lin_reg")
    resp = client.post("/api/numbers", json=PAYLOAD, headers=AUTH)
    assert resp.status_code == 501


def test_index_page(client):
    assert client.get("/").status_code == 200


# ----------------------------- Данные и обучение -----------------------------
def test_preprocess_features():
    import preprocess

    raw = pd.DataFrame({
        "id": ["1", "1", "2", "3", None],
        "rooms": [1, 1, 3, 2, 1],
        "area": [35.0, 35.0, 80.0, 50.0, 30.0],
        "floor": [1, 1, 9, 12, 2],
        "total_floors": [9, 9, 9, 9, 5],   # у id=3 этаж больше этажности
        "price": [9e6, 9e6, 2e7, 1.5e7, 8e6],
        "source_file": "x.csv",
    })
    clean = preprocess.clean(raw)
    assert list(clean["id"]) == ["1", "2"]

    feats = preprocess.make_features(clean)
    assert list(feats.columns) == preprocess.FEATURE_COLS + ["price"]
    assert feats.loc[0, "first_floor"] and feats.loc[1, "last_floor"]
    assert preprocess.FEATURE_COLS == list(prediction_models.FEATURES)


def test_extract_id_from_url():
    import preprocess

    assert preprocess.extract_id_from_url("https://domclick.ru/card/sale__flat__2081417569") == "2081417569"
    assert preprocess.extract_id_from_url(None) is None


def test_train_model_beats_constant():
    import train

    rng = np.random.default_rng(0)
    n = 200
    rooms = rng.integers(1, 4, n)
    area = 20 + rooms * 18 + rng.normal(0, 5, n)
    fc = rng.integers(5, 25, n)
    floor = np.minimum(rng.integers(1, 25, n), fc)
    X = pd.DataFrame({
        "total_meters": area, "floors_count": fc,
        "rooms_1": (rooms == 1).astype(int), "rooms_2": (rooms == 2).astype(int),
        "rooms_3": (rooms == 3).astype(int),
        "first_floor": floor == 1, "last_floor": floor == fc,
    })
    y = area * 300_000 * rng.normal(1, 0.1, n)

    model = train.build_model({"model": "ridge", "alpha": 1.0, "log_target": True})
    model.fit(X, y)
    metrics = train.evaluate(y, model.predict(X))
    baseline = train.evaluate(y, np.full(n, np.median(y)))
    assert set(metrics) == {"mae", "mape", "rmse", "r2"}
    assert metrics["mae"] < baseline["mae"]
