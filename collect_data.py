"""
collect_data.py — сбор объявлений о продаже квартир в Москве с ЦИАН.

Каждый запуск сохраняет отдельный CSV в папку data/:
    data/cian_<rooms>k_<YYYY-MM-DD>.csv

Папка data/ версионируется через DVC (см. data.dvc), в git не попадает.

Пример:
    python collect_data.py --rooms 1 2 3 --pages 5
"""

import argparse
import datetime
import os
import time

import cianparser
import pandas as pd

DATA_DIR = "data"


def collect(n_rooms: int, start_page: int, end_page: int) -> pd.DataFrame:
    moscow_parser = cianparser.CianParser(location="Москва")
    offers = moscow_parser.get_flats(
        deal_type="sale",
        rooms=(n_rooms,),
        with_saving_csv=False,
        additional_settings={
            "start_page": start_page,
            "end_page": end_page,
            "object_type": "secondary",
        },
    )
    return pd.DataFrame(offers)


def main():
    parser = argparse.ArgumentParser(description="Сбор объявлений с ЦИАН")
    parser.add_argument("--rooms", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--pages", type=int, default=5, help="Сколько страниц выдачи собрать")
    parser.add_argument("--pause", type=float, default=30, help="Пауза между запросами разных комнат, сек")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    today = datetime.date.today().isoformat()

    for i, n_rooms in enumerate(args.rooms):
        if i > 0:
            time.sleep(args.pause)
        df = collect(n_rooms, args.start_page, args.start_page + args.pages - 1)
        if df.empty:
            print(f"{n_rooms}-комн.: ничего не собрано")
            continue
        path = os.path.join(DATA_DIR, f"cian_{n_rooms}k_{today}.csv")
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"{n_rooms}-комн.: сохранено {len(df)} объявлений в {path}")


if __name__ == "__main__":
    main()
