"""
preprocess.py — подготовка признаков из сырых выгрузок ЦИАН.

data/*.csv  ->  features/raw_features.csv    (id, rooms, area, floor, total_floors, price, source_file)
            ->  features/train_features.csv  (7 признаков модели + price)

Признаки модели строятся так же, как в service/app.py.
"""

import glob
import os
import re

import pandas as pd

RAW_COLS = ["id", "rooms", "area", "floor", "total_floors", "price", "source_file"]
FEATURE_COLS = [
    "total_meters",
    "floors_count",
    "rooms_1",
    "rooms_2",
    "rooms_3",
    "first_floor",
    "last_floor",
]
TARGET_COL = "price"


def extract_id_from_url(url) -> str | None:
    """Достаёт числовой id из ссылки вида https://www.cian.ru/sale/flat/123456789/."""
    if not isinstance(url, str):
        return None
    m = re.search(r"/flat/(\d+)", url)
    return m.group(1) if m else None


def read_cian_csv(path: str) -> pd.DataFrame:
    """Читает выгрузку cianparser и приводит колонки к единому виду."""
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "id": df["url"].map(extract_id_from_url),
        "rooms": pd.to_numeric(df["rooms_count"], errors="coerce"),
        "area": pd.to_numeric(df["total_meters"], errors="coerce"),
        "floor": pd.to_numeric(df["floor"], errors="coerce"),
        "total_floors": pd.to_numeric(df["floors_count"], errors="coerce"),
        "price": pd.to_numeric(df["price"], errors="coerce"),
    })
    out["source_file"] = os.path.basename(path)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет дубли и некорректные строки (cianparser пишет -1 вместо пропуска)."""
    before = len(df)
    df = df.dropna(subset=["id"]).drop_duplicates(subset=["id"], keep="first")
    print(f"Удалено дублей / строк без id: {before - len(df)}")

    df = df.dropna(subset=["rooms", "area", "floor", "total_floors", "price"])
    df = df[
        (df["area"] > 0)
        & (df["rooms"] >= 0)
        & (df["floor"] >= 1)
        & (df["total_floors"] >= 1)
        & (df["floor"] <= df["total_floors"])
        & (df["price"] > 0)
    ]
    return df.reset_index(drop=True)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Строит 7 признаков модели (идентично service/app.py)."""
    return pd.DataFrame({
        "total_meters": df["area"].astype("float64"),
        "floors_count": df["total_floors"].astype("int64"),
        "rooms_1": (df["rooms"] == 1).astype("int64"),
        "rooms_2": (df["rooms"] == 2).astype("int64"),
        "rooms_3": (df["rooms"] == 3).astype("int64"),
        "first_floor": df["floor"] == 1,
        "last_floor": df["floor"] == df["total_floors"],
        TARGET_COL: df["price"].astype("float64"),
    })


def main(folder: str = "data", out_dir: str = "features"):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"В папке '{folder}' нет CSV-файлов. Сначала запустите collect_data.py или dvc pull.")
        return

    frames = []
    for f in files:
        df = read_cian_csv(f)
        print(f"Обработка: {f} -> {len(df)} записей")
        frames.append(df)

    raw = clean(pd.concat(frames, ignore_index=True))[RAW_COLS]
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "raw_features.csv")
    raw.to_csv(raw_path, index=False)
    print(f"Сохранено {len(raw)} строк в '{raw_path}'")

    train = make_features(raw)
    train_path = os.path.join(out_dir, "train_features.csv")
    train.to_csv(train_path, index=False)
    print(f"Сохранено {len(train)} строк в '{train_path}'")


if __name__ == "__main__":
    main()
