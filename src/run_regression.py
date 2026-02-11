from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

from load_data import load_excel_dataset


def fit_distributed_lag(df: pd.DataFrame, y_col: str, lag_cols: list[str]):

    X = df[lag_cols].copy()
    X = sm.add_constant(X, has_constant="add")
    y = df[y_col].astype(float)
    model = sm.OLS(y, X)
    res = model.fit()
    return res


def save_results(res: sm.regression.linear_model.RegressionResultsWrapper, out_csv: Path):

    table = pd.DataFrame({
        "параметр": res.params.index,
        "коэф": res.params.values,
        "стд_ошибка": res.bse.values,
        "t_стат": res.tvalues.values,
        "p_value": res.pvalues.values,
    })
    table.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return table


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Регрессия распределенного лага (OLS) по Excel-данным.")
    p.add_argument("--input", required=True, help="Путь к Excel (.xlsx)")
    p.add_argument("--sheet", default="Данные", help="Лист с данными")
    p.add_argument("--max-lag", type=int, default=6, help="K (макс. лаг)")
    p.add_argument("--out", default="outputs/tables/regression_results.csv", help="Куда сохранить CSV")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = load_excel_dataset(args.input, sheet=args.sheet, max_lag=args.max_lag)
    df = ds.df.copy()
    df = df.iloc[ds.df.index >= args.max_lag].copy()

    res = fit_distributed_lag(df, ds.y_col, ds.lag_cols)
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    table = save_results(res, out_csv)

    print("Сохранено:", out_csv)
    print("R^2:", float(res.rsquared))
    print("F:", float(res.fvalue))
    print("df_resid:", int(res.df_resid))
    print("\nКоэффициенты (первые строки):")
    print(table.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
