"""
train.py — обучение линейной модели на 7 признаках из features/train_features.csv
с трекингом экспериментов в MLflow и регистрацией модели в Model Registry.

Каждый запуск логирует параметры, метрики (train / CV / holdout), коэффициенты,
предсказания на holdout, хэш git-коммита и версию данных DVC.
Если модель лучше текущего champion по holdout MAE — ей назначается алиас @champion.

Запуск:
    python train.py --model ridge --alpha 100
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
"""

import argparse
import os
import subprocess
import tempfile

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------- Конфигурация -----------------------------
DATA_PATH = os.getenv("DATA_PATH", "features/train_features.csv")
TARGET_COL = "price"

# Порядок строго как в service/predict.py
FEATURE_COLS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]

EXPERIMENT_NAME = "domclick_price_regression"
REGISTERED_MODEL_NAME = "LinReg"
CHAMPION_ALIAS = "champion"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


# ----------------------------- Данные -----------------------------
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Не найден файл с фичами: {path}. Запустите preprocess.py")

    df = pd.read_csv(path)
    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют колонки: {missing}")

    df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    before = len(df)

    # Отсекаем выбросы по цене (1%–99% квантили)
    q_low, q_high = df[TARGET_COL].quantile([0.01, 0.99])
    df = df[(df[TARGET_COL] >= q_low) & (df[TARGET_COL] <= q_high)].copy()
    print(f"Загружено строк: {before}, после удаления выбросов: {len(df)}")

    if len(df) < 50:
        raise ValueError("Слишком мало данных для обучения (<50 строк).")

    # Типы такие же, как присылает Flask-сервис
    df["total_meters"] = df["total_meters"].astype("float64")
    df["floors_count"] = df["floors_count"].astype("int64")
    for col in ("rooms_1", "rooms_2", "rooms_3"):
        df[col] = df[col].astype("int64")
    for col in ("first_floor", "last_floor"):
        df[col] = df[col].astype(bool)
    df[TARGET_COL] = df[TARGET_COL].astype("float64")
    return df


# ----------------------------- Модель -----------------------------
def build_model(params: dict):
    if params["model"] == "ridge":
        reg = Ridge(alpha=params["alpha"])
    else:
        reg = LinearRegression()

    pipe = Pipeline([("scaler", StandardScaler()), ("regressor", reg)])

    if params["log_target"]:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def evaluate(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ----------------------------- Версии кода и данных -----------------------------
def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dvc_data_hash(dvc_file: str = "data.dvc") -> str:
    if not os.path.exists(dvc_file):
        return "unknown"
    with open(dvc_file, encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    return meta["outs"][0]["md5"]


# ----------------------------- Champion -----------------------------
def champion_mae(client: MlflowClient, X_test: pd.DataFrame, y_test: pd.Series) -> float | None:
    """MAE текущей champion-модели на ТОЙ ЖЕ holdout-выборке, что и у новой модели.

    Метрика из старого запуска не годится: она посчитана на другом test-наборе
    (например, на прошлой версии данных), и сравнение было бы нечестным.
    """
    try:
        client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    except MlflowException:
        return None
    champion = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")
    return float(mean_absolute_error(y_test, champion.predict(X_test)))


# ----------------------------- Обучение -----------------------------
def train(params: dict):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data(DATA_PATH)
    X, y = df[FEATURE_COLS], df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["test_size"], random_state=params["random_state"]
    )

    model = build_model(params)
    run_name = f"{params['model']}_alpha={params['alpha']}" if params["model"] == "ridge" else "linear"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"git_commit": git_commit(), "dvc_data_md5": dvc_data_hash()})
        mlflow.log_params({
            **params,
            "n_samples": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "features": ",".join(FEATURE_COLS),
        })

        # 5-fold CV на train-части
        cv = cross_validate(
            build_model(params), X_train, y_train,
            cv=KFold(n_splits=5, shuffle=True, random_state=params["random_state"]),
            scoring={"mae": "neg_mean_absolute_error", "mape": "neg_mean_absolute_percentage_error"},
        )
        cv_metrics = {f"cv_{k}": float(-cv[f"test_{k}"].mean()) for k in ("mae", "mape")}

        model.fit(X_train, y_train)
        train_metrics = evaluate(y_train, model.predict(X_train))
        y_pred_test = model.predict(X_test)
        test_metrics = evaluate(y_test, y_pred_test)

        # Baseline — константа (медиана train), модель обязана его побить
        baseline_metrics = evaluate(y_test, np.full(len(y_test), y_train.median()))

        mlflow.log_metrics({
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
            **{f"baseline_{k}": v for k, v in baseline_metrics.items()},
            **cv_metrics,
        })
        print("train:   ", train_metrics)
        print("cv:      ", cv_metrics)
        print("test:    ", test_metrics)
        print("baseline:", baseline_metrics)

        # Текущий champion, переоценённый на этой же holdout-выборке (до регистрации новой версии)
        client = MlflowClient()
        best_mae = champion_mae(client, X_test, y_test)
        if best_mae is not None:
            mlflow.log_metric("champion_test_mae", best_mae)
            print(f"champion on this test: MAE {best_mae:,.0f}")

        fitted_pipe = model.regressor_ if params["log_target"] else model
        reg = fitted_pipe.named_steps["regressor"]
        mlflow.log_dict(dict(zip(FEATURE_COLS, map(float, reg.coef_), strict=True)), "coefficients.json")

        with tempfile.TemporaryDirectory() as tmp:
            pred_path = os.path.join(tmp, "test_predictions.csv")
            X_test.assign(
                y_true=y_test.values,
                y_pred=y_pred_test,
                abs_error=np.abs(y_test.values - y_pred_test),
            ).to_csv(pred_path, index=False)
            mlflow.log_artifact(pred_path, artifact_path="predictions")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        version = model_info.registered_model_version

        # Назначаем champion, только если модель лучше текущего чемпиона и baseline
        is_better = test_metrics["mae"] < baseline_metrics["mae"] and (
            best_mae is None or test_metrics["mae"] < best_mae
        )
        if is_better:
            client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, version)
            client.set_model_version_tag(REGISTERED_MODEL_NAME, version, "stage", CHAMPION_ALIAS)
            print(f"\n{REGISTERED_MODEL_NAME} v{version} -> @{CHAMPION_ALIAS} (test MAE {test_metrics['mae']:,.0f})")
        else:
            print(f"\n{REGISTERED_MODEL_NAME} v{version} зарегистрирована, champion не изменён "
                  f"(MAE {test_metrics['mae']:,.0f}, "
                  f"champion {'нет' if best_mae is None else f'{best_mae:,.0f}'}, "
                  f"baseline {baseline_metrics['mae']:,.0f})")
        print(f"MLflow run_id: {run.info.run_id}")


def parse_args() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["linear", "ridge"], default="ridge")
    parser.add_argument("--alpha", type=float, default=100.0)
    parser.add_argument("--no-log-target", action="store_true", help="Обучать на цене без log1p")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    return {
        "model": args.model,
        "alpha": args.alpha,
        "log_target": not args.no_log_target,
        "test_size": args.test_size,
        "random_state": args.random_state,
    }


if __name__ == "__main__":
    train(parse_args())
