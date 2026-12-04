"""Модели предсказания стоимости квартиры.

Каждая запись в MODELS — функция-загрузчик без аргументов, которая возвращает
предиктор: функцию, принимающую матрицу признаков X (список строк в порядке
FEATURES) и возвращающую последовательность цен.

Чтобы добавить новую модель, объявите загрузчик и зарегистрируйте его в MODELS —
она сразу станет доступна через `--model` и `MODEL_NAME`.

`mlflow_champion` загружает из MLflow Model Registry версию модели
MLFLOW_MODEL_NAME с алиасом @champion (назначается в train.py).
"""
import logging
import os

import dotenv
import pandas as pd

dotenv.load_dotenv(".env")
dotenv.load_dotenv(".env.example")
logger = logging.getLogger(__name__)

FEATURES = (
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "LinReg")
CHAMPION_ALIAS = os.getenv("CHAMPION_ALIAS", "champion")


def to_frame(X) -> pd.DataFrame:
    """Матрица признаков -> DataFrame с типами, как при обучении в train.py."""
    df = pd.DataFrame(X, columns=FEATURES)
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for col in ("rooms_1", "rooms_2", "rooms_3"):
        df[col] = df[col].astype("int64")
    for col in ("first_floor", "last_floor"):
        df[col] = df[col].astype(bool)
    return df


def baseline_const():
    def predictor(X):
        return [10_000_000 for _ in X]
    return predictor


def lin_reg():
    def predictor(X):
        raise NotImplementedError("lin_reg ещё не обучена")
    return predictor


def mlflow_champion():
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{MLFLOW_MODEL_NAME}@{CHAMPION_ALIAS}"
    logger.info("Загружаем модель %s из %s", model_uri, MLFLOW_TRACKING_URI)
    model = mlflow.pyfunc.load_model(model_uri)

    def predictor(X):
        return model.predict(to_frame(X))
    return predictor


MODELS = {
    "baseline_const": baseline_const,
    "lin_reg": lin_reg,
    "mlflow_champion": mlflow_champion,
}


def get_predictor(name):
    """Возвращает предиктор по имени модели из MODELS."""
    if name not in MODELS:
        raise ValueError(f"Неизвестная модель '{name}'. Доступны: {', '.join(MODELS)}")
    return MODELS[name]()
