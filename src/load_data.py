from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List

import pandas as pd


@dataclass(frozen=True)
class Dataset:
    df: pd.DataFrame
    date_col: str
    x_col: str
    y_col: str
    lag_cols: List[str]


def _find_col(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    raise KeyError(f"Не найден столбец. Искомые варианты: {candidates}. Доступные: {columns}")


def load_excel_dataset(path, sheet: str = "Данные", max_lag: int = 6):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_excel(path, sheet_name=sheet)

    cols = df.columns.tolist()
    date_col = _find_col(cols, ["Дата (1-е число месяца)", "Дата", "date"])
    x_col = _find_col(cols, ["Нагрузка x", "Нагрузка", "x"])
    y_col = _find_col(cols, ["Срок y (дней)", "Срок y", "Срок", "y"])
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    lag_cols = []
    for k in range(1, max_lag + 1):
        name = f"Лаг {k}: x(t-{k})"
        if name in cols:
            lag_cols.append(name)
        else:
            lag_name = name
            df[lag_name] = df[x_col].shift(k).fillna(0.0)
            lag_cols.append(lag_name)

    return Dataset(df=df, date_col=date_col, x_col=x_col, y_col=y_col, lag_cols=lag_cols)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Загрузка Excel-данных для distributed lag кейса.")
    p.add_argument("--input", required=True, help="Путь к Excel (.xlsx)")
    p.add_argument("--sheet", default="Данные", help="Название листа с данными")
    p.add_argument("--max-lag", type=int, default=6, help="Максимальный лаг K")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = load_excel_dataset(args.input, sheet=args.sheet, max_lag=args.max_lag)
    print("OK")
    print("Rows:", len(ds.df))
    print("Columns:", [ds.date_col, ds.x_col, ds.y_col, *ds.lag_cols])


if __name__ == "__main__":
    main()
