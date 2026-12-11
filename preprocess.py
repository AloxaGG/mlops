"""
preprocess.py — подготовка признаков из выгрузок domclick (Instant Data Scraper).

data/*.xlsx, data/*.csv  ->  features/raw_features.csv    (id, rooms, area, floor, total_floors, price, source_file)
                         ->  features/train_features.csv  (7 признаков модели + price)

Имена колонок в выгрузке — CSS-классы сайта и меняются, поэтому каждая ячейка
разбирается по своему содержимому («2-комн. квартира», «49,3 м²», «3/14 эт.», «23 500 000 ₽»).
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

SPACES = r"[\s  ]"
ID_RE = re.compile(r"domclick\.ru/card/[a-z_]+__(\d+)")
ROOMS_RE = re.compile(r"^(\d+)-комн\.")
STUDIO_RE = re.compile(r"^студия", re.IGNORECASE)
AREA_RE = re.compile(rf"^(\d+(?:[.,]\d+)?){SPACES}*м²$")
FLOOR_RE = re.compile(r"^(\d+)/(\d+)" + SPACES + r"*эт\.?$")
PRICE_RE = re.compile(rf"^(\d[\d{SPACES[1:-1]}]*)₽$")


def extract_id_from_url(url) -> str | None:
    """Достаёт id из ссылки вида https://domclick.ru/card/sale__flat__2081417569."""
    if not isinstance(url, str):
        return None
    m = ID_RE.search(url)
    return m.group(1) if m else None


def parse_row(cells) -> dict:
    """Разбирает одну строку выгрузки: каждое поле ищется в отдельной ячейке."""
    result = {"id": None, "rooms": None, "area": None, "floor": None, "total_floors": None, "price": None}
    for cell in cells:
        if not isinstance(cell, str):
            continue
        text = cell.strip()
        if result["id"] is None and (id_ := extract_id_from_url(text)):
            result["id"] = id_
        elif result["rooms"] is None and (m := ROOMS_RE.match(text)):
            result["rooms"] = int(m.group(1))
        elif result["rooms"] is None and STUDIO_RE.match(text):
            result["rooms"] = 0
        elif result["area"] is None and (m := AREA_RE.match(text)):
            result["area"] = float(m.group(1).replace(",", "."))
        elif result["floor"] is None and (m := FLOOR_RE.match(text)):
            result["floor"], result["total_floors"] = int(m.group(1)), int(m.group(2))
        elif result["price"] is None and (m := PRICE_RE.match(text)):
            result["price"] = int(re.sub(SPACES, "", m.group(1)))
    return result


def read_export(path: str) -> pd.DataFrame:
    """Читает выгрузку Instant Data Scraper (xlsx или csv)."""
    if path.endswith(".csv"):
        df = pd.read_csv(path, dtype=str)
    else:
        df = pd.read_excel(path, dtype=str)
    out = pd.DataFrame([parse_row(row) for row in df.itertuples(index=False)], columns=RAW_COLS[:-1])
    out["source_file"] = os.path.basename(path)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляет дубли по id и строки с пропусками или некорректными значениями."""
    before = len(df)
    df = df.dropna(subset=["id"]).drop_duplicates(subset=["id"], keep="first")
    print(f"Удалено дублей / строк без id: {before - len(df)}")

    before = len(df)
    df = df.dropna(subset=["rooms", "area", "floor", "total_floors", "price"])
    df = df[
        (df["area"] > 0)
        & (df["rooms"] >= 0)
        & (df["floor"] >= 1)
        & (df["total_floors"] >= 1)
        & (df["floor"] <= df["total_floors"])
        & (df["price"] > 0)
    ]
    print(f"Удалено строк с пропусками / некорректных: {before - len(df)}")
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
    files = sorted(glob.glob(os.path.join(folder, "*.xls*")) + glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"В папке '{folder}' нет выгрузок (xlsx/csv). Выполните dvc pull.")
        return

    frames = []
    for f in files:
        df = read_export(f)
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
