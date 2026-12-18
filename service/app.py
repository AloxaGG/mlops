import argparse
import json
import os
import sqlite3
import time
from datetime import datetime
from logging.config import dictConfig

from flask import Flask, render_template, request

dictConfig(
    {
        "version": 1,
        "formatters": {
            "default": {
                "format": "[%(asctime)s] %(levelname)s in %(module)s: %(message)s",
            }
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "stream": "ext://sys.stdout",
                "formatter": "default",
            },
            "file": {
                "class": "logging.FileHandler",
                "filename": "service/flask.log",
                "encoding": "utf-8",
                "formatter": "default",
            },
        },
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }
)

app = Flask(__name__)

import dotenv
config = {
    **dotenv.dotenv_values('.env.example'),
    **{k: v for k, v in dotenv.dotenv_values('.env').items() if v is not None},
    **{k: os.environ[k] for k in ("APP_TOKEN", "MODEL_NAME") if k in os.environ},
}

from flask_cors import CORS
cors = CORS(app, resources={r"/api/*": {"origins": config.get("ORIGIN", "http://localhost:5500")}})

from flask_httpauth import HTTPTokenAuth
auth = HTTPTokenAuth(scheme='Bearer')
tokens = {config['APP_TOKEN']: "user1"}


@auth.verify_token
def verify_token(token):
    if token in tokens:
        return tokens[token]


try:
    from . import predict as prediction_models
    from . import rag_chat
except ImportError:
    import predict as prediction_models
    import rag_chat

MODEL_NAME = config.get("MODEL_NAME", "baseline_const")
DB_PATH = "service/predictions.db"
TRAIN_FEATURES_PATH = "features/train_features.csv"

app.config["model_name"] = MODEL_NAME
app.config["predictor"] = None  # загружается при первом запросе или при старте
app.config["rag"] = None        # RAG-пайплайн, собирается при первом вопросе в чат


# ----------------------------- SQLite -----------------------------
def get_db_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Создаёт таблицу логов предсказаний, если её ещё нет."""
    with get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                raw_input TEXT NOT NULL,
                features TEXT,
                prediction INTEGER,
                latency_ms REAL,
                error TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT,
                sources TEXT,
                latency_ms REAL,
                error TEXT
            )
            """
        )


def log_prediction(raw_input, features=None, prediction=None, status="success",
                   latency_ms=None, error=None):
    """Записывает вход, выход и время ответа модели в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs
                (timestamp, model, status, raw_input, features, prediction, latency_ms, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                app.config["model_name"],
                status,
                json.dumps(raw_input, ensure_ascii=False),
                json.dumps(features, ensure_ascii=False) if features else None,
                prediction,
                latency_ms,
                error,
            ),
        )


def log_chat(question, answer=None, sources=None, status="success", latency_ms=None, error=None):
    """Записывает вопрос в чат, ответ LLM и найденные объявления в SQLite."""
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO chat_logs (timestamp, status, question, answer, sources, latency_ms, error)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                status,
                question,
                answer,
                json.dumps(sources, ensure_ascii=False) if sources else None,
                latency_ms,
                error,
            ),
        )


def get_chat_data(limit: int = 20) -> tuple[list[dict], dict]:
    """Последние вопросы в чат и статистика для /dashboard."""
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM chat_logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        agg = conn.execute(
            "SELECT COUNT(*) AS total, SUM(status = 'success') AS ok_count FROM chat_logs"
        ).fetchone()
        latencies = [r[0] for r in conn.execute(
            "SELECT latency_ms FROM chat_logs WHERE latency_ms IS NOT NULL"
        )]
    records = [{**dict(r), "sources": json.loads(r["sources"]) if r["sources"] else []} for r in rows]
    total, ok_count = agg["total"] or 0, agg["ok_count"] or 0
    stats = {
        "total": total,
        "ok_count": ok_count,
        "error_rate": (total - ok_count) / total if total else 0.0,
        "latency_p50": percentile(latencies, 50),
        "latency_p95": percentile(latencies, 95),
    }
    return records, stats


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, int(round(q / 100 * (len(values) - 1))))
    return values[idx]


def train_reference() -> dict | None:
    """Средние признаки обучающей выборки — эталон для контроля дрифта."""
    if not os.path.exists(TRAIN_FEATURES_PATH):
        return None
    import pandas as pd

    df = pd.read_csv(TRAIN_FEATURES_PATH)
    rooms = df["rooms_1"] * 1 + df["rooms_2"] * 2 + df["rooms_3"] * 3
    return {"area": float(df["total_meters"].mean()), "rooms": float(rooms.mean())}


def get_dashboard_data(limit: int = 100) -> tuple[list[dict], dict]:
    """Последние записи и агрегированная статистика для /dashboard."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        agg = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(status = 'success') AS ok_count,
                   AVG(CASE WHEN status = 'success' THEN prediction END) AS avg_price
            FROM prediction_logs
            """
        ).fetchone()
        latencies = [r[0] for r in conn.execute(
            "SELECT latency_ms FROM prediction_logs WHERE latency_ms IS NOT NULL"
        )]

    records = [
        {
            **dict(r),
            "raw_input": json.loads(r["raw_input"]) if r["raw_input"] else {},
            "features": json.loads(r["features"]) if r["features"] else None,
        }
        for r in rows
    ]

    total = agg["total"] or 0
    ok_count = agg["ok_count"] or 0
    ok_inputs = [r["raw_input"] for r in records if r["status"] == "success"]

    def mean_of(key):
        vals = [float(x[key]) for x in ok_inputs if key in x]
        return sum(vals) / len(vals) if vals else None

    stats = {
        "total": total,
        "ok_count": ok_count,
        "error_rate": (total - ok_count) / total if total else 0.0,
        "avg_price": agg["avg_price"] or 0,
        "latency_p50": percentile(latencies, 50),
        "latency_p95": percentile(latencies, 95),
        "req_area": mean_of("area"),
        "req_rooms": mean_of("rooms"),
        "train": train_reference(),
    }
    return records, stats


init_db()


# ----------------------------- Маршруты -----------------------------
def parse_features(data: dict) -> dict:
    area = float(data["area"])
    rooms = int(data["rooms"])
    floors_count = int(data["total_floors"])
    floor = int(data["floor"])
    if area <= 0 or rooms < 0 or floors_count < 1 or not 1 <= floor <= floors_count:
        raise ValueError("Некорректные значения признаков")
    return {
        "total_meters": area,
        "floors_count": floors_count,
        "rooms_1": rooms == 1,
        "rooms_2": rooms == 2,
        "rooms_3": rooms == 3,
        "first_floor": floor == 1,
        "last_floor": floor == floors_count,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/numbers", methods=["POST"])
@auth.login_required
def process_numbers():
    data = request.get_json(silent=True) or {}
    app.logger.info(f"Request data: {data}")

    try:
        features = parse_features(data)
    except (ValueError, KeyError, TypeError) as exc:
        log_prediction(data, status="error", error=str(exc))
        return {"status": "error", "data": "Ошибка парсинга данных"}, 400

    row = [features[name] for name in prediction_models.FEATURES]
    start = time.perf_counter()
    try:
        if app.config["predictor"] is None:
            app.config["predictor"] = prediction_models.get_predictor(app.config["model_name"])
        price = int(app.config["predictor"]([row])[0])
    except NotImplementedError as exc:
        app.logger.error(f"Model error: {exc}")
        log_prediction(data, features, status="error", error=str(exc))
        return {"status": "error", "data": str(exc)}, 501
    except Exception as exc:
        app.logger.exception("Model failure")
        log_prediction(data, features, status="error", error=str(exc))
        return {"status": "error", "data": "Модель недоступна"}, 503
    latency_ms = (time.perf_counter() - start) * 1000

    app.logger.info(f"Prediction: {price} | Features: {features}")
    log_prediction(data, features, price, latency_ms=latency_ms)
    return {"status": "success", "data": price}


@app.route("/api/chat", methods=["POST"])
@auth.login_required
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question or len(question) > 1000:
        return {"status": "error", "data": "Вопрос должен быть от 1 до 1000 символов"}, 400

    start = time.perf_counter()
    try:
        if app.config["rag"] is None:
            app.config["rag"] = rag_chat.build_pipeline(rag_chat.load_store())
        result = rag_chat.ask(app.config["rag"], question)
    except rag_chat.RagNotReady as exc:
        log_chat(question, status="error", error=str(exc))
        return {"status": "error", "data": str(exc)}, 503
    except Exception as exc:
        app.logger.exception("RAG failure")
        log_chat(question, status="error", error=str(exc))
        return {"status": "error", "data": "LLM недоступна: проверьте сервер Ollama (OLLAMA_URL)"}, 503
    latency_ms = (time.perf_counter() - start) * 1000

    app.logger.info(f"Chat: {question!r} -> {[s['id'] for s in result['sources']]} за {latency_ms:.0f} мс")
    log_chat(question, result["answer"], result["sources"], latency_ms=latency_ms)
    return {"status": "success", "data": result}


@app.route("/dashboard")
def dashboard():
    records, stats = get_dashboard_data(limit=100)
    chat_records, chat_stats = get_chat_data(limit=20)
    return render_template(
        "dash.html",
        records=records,
        stats=stats,
        chat_records=chat_records,
        chat_stats=chat_stats,
        db_path=DB_PATH,
        active_model=app.config["model_name"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        help="Имя модели из service/predict.py (baseline_const, lin_reg, mlflow_champion)",
        default=MODEL_NAME,
    )
    args = parser.parse_args()

    app.config["model_name"] = args.model
    app.config["predictor"] = prediction_models.get_predictor(args.model)
    app.logger.info(f"Use model: {args.model}")
    app.run(debug=True, port=5500)
