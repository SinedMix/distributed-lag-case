from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from load_data import load_excel_dataset
from run_regression import fit_distributed_lag


def plot_timeseries(df: pd.DataFrame, date_col: str, x_col: str, y_col: str, out_path: Path):
    plt.figure()
    ax = plt.gca()
    ax.plot(df[date_col], df[x_col], marker="o", linewidth=1)
    ax.set_xlabel("Дата")
    ax.set_ylabel("Нагрузка x")

    ax2 = ax.twinx()
    ax2.plot(df[date_col], df[y_col], marker="s", linewidth=1)
    ax2.set_ylabel("Срок y (дней)")

    plt.title("Динамика нагрузки и срока")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_beta_profile(res: sm.regression.linear_model.RegressionResultsWrapper, lag_cols: list[str], out_path: Path, alpha: float = 0.05):
    params = res.params
    bse = res.bse
    pvals = res.pvalues

    # keep lag order
    betas = np.array([params[c] for c in ["const", *lag_cols]])
    ses = np.array([bse[c] for c in ["const", *lag_cols]])
    ps = np.array([pvals[c] for c in ["const", *lag_cols]])

    lags = np.arange(1, len(lag_cols) + 1)
    beta_lags = betas[1:]
    se_lags = ses[1:]
    p_lags = ps[1:]

    sig = p_lags < alpha

    plt.figure()
    ax = plt.gca()
    ax.bar(lags, beta_lags)
    ax.errorbar(lags, beta_lags, yerr=se_lags, fmt="none", capsize=4)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Лаг (месяцы)")
    ax.set_ylabel("Коэффициент β_k")
    ax.set_title("Профиль распределенного лага (β по лагам)")

    for k, b, s in zip(lags, beta_lags, sig):
        if s:
            ax.text(k, b + (0.02 if b >= 0 else -0.02), "*",
                    ha="center",
                    va="bottom" if b >= 0 else "top",
                    fontsize=14)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args():
    p = argparse.ArgumentParser(description="Графики для distributed lag кейса.")
    p.add_argument("--input", required=True, help="Путь к Excel (.xlsx)")
    p.add_argument("--sheet", default="Данные", help="Лист с данными")
    p.add_argument("--max-lag", type=int, default=6, help="K (макс. лаг)")
    p.add_argument("--outdir", default="outputs/figures", help="Папка для PNG")
    return p.parse_args()


def main():
    args = parse_args()
    ds = load_excel_dataset(args.input, sheet=args.sheet, max_lag=args.max_lag)

    outdir = Path(args.outdir)
    out1 = outdir / "01_timeseries_load_vs_leadtime.png"
    out2 = outdir / "02_beta_profile.png"

    plot_timeseries(ds.df, ds.date_col, ds.x_col, ds.y_col, out1)

    df = ds.df.copy()
    df = df.iloc[df.index >= args.max_lag].copy()
    res = fit_distributed_lag(df, ds.y_col, ds.lag_cols)
    plot_beta_profile(res, ds.lag_cols, out2)

    print("Сохранено:")
    print("-", out1)
    print("-", out2)


if __name__ == "__main__":
    main()
