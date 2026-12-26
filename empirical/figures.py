"""Recreate the chapter 6 plots from model outputs or the CoVaR benchmark."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from matplotlib.ticker import FormatStrFormatter
from .common import panel, ROOT, CONFIG
from .annual import MODELS, constants, path_nll
from .diagnostics import EVENTS

NAMES = dict(
    zip(
        [
            "CAC_40",
            "DAX_30",
            "DJIA",
            "FTSE_100",
            "Hang_Seng",
            "IBOVESPA",
            "NASDAQ_Composite",
            "Nikkei_225",
            "S&P_500",
            "S&P_TSX_Composite",
            "SSE_Composite",
            "South_Africa_Top_40",
        ],
        [
            "CAC 40",
            "DAX",
            "道琼斯",
            "富时 100",
            "恒生指数",
            "IBOVESPA",
            "纳斯达克",
            "日经 225",
            "标普 500",
            "S&P/TSX",
            "上证综指",
            "南非 Top 40",
        ],
        strict=True,
    )
)
COLORS = ["#D87900", "#913282", "#1A8869", "#424D57", "#236CAA", "#BD3546"]
LABELS = ["GARCH", "GJR-GARCH", "EGARCH", "标准 GAS", "对称 GAS-Adam", "非对称 GAS-Adam"]
PIVOT = pd.Timestamp("2018-05-17")


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def covar(source, out):
    models = ["gas", "gas_adam_relax", "gas_adam_downside_relax"]
    families = ["gaussian", "clayton"] + [f"student_t_df_{n}" for n in (4, 6, 8, 12, 20, 30)]
    labels = ["Gaussian", "Clayton"] + [f"Student-t({n})" for n in (4, 6, 8, 12, 20, 30)]
    data = pd.read_csv(source)
    for relative in [False, True]:
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.9), layout="constrained")
        for ax, prob, panel_id in zip(axes, ["05", "01"], ["a", "b"]):
            d = data.pivot(index="family", columns="model", values="covar_" + prob).loc[
                families, models
            ]
            if relative:
                d = d.subtract(d.gas, axis=0)
            names = ["标准 GAS-Copula", "GAS-Adam-Copula", "非对称 GAS-Adam-Copula"]
            y = np.arange(len(d))
            indices = [1, 2] if relative else [0, 1, 2]
            for j, i in enumerate(indices):
                ax.barh(
                    y + (j - (len(indices) - 1) / 2) * 0.26,
                    d.iloc[:, i],
                    0.22,
                    label=names[i],
                    color=COLORS[i + 3],
                )
            ax.set_yticks(y, labels)
            ax.set_ylim(7.8, -3.3)
            ax.set_xlim((-0.003, 0.053) if relative else (-2.5, 0))
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f" if relative else "%.1f"))
            ax.axvline(0, color="0.45", lw=0.7, ls=":")
            ax.legend(loc="upper left", frameon=False)
            title = "相对标准 GAS-Copula 的差值" if relative else "标准化 CoVaR 差值"
            ax.set_xlabel(f"{title}\n({panel_id}) {int(prob)}% 分位设定", linespacing=1.8)
        save(fig, out, "covar_relative" if relative else "covar")


def returns_figure(folder, out):
    fig, axes = plt.subplots(4, 3, figsize=(9, 9.5), layout="constrained", sharey=True)
    for i, (key, label) in enumerate(NAMES.items()):
        ax = axes.flat[i]
        f = panel(folder, key)
        ax.axvspan(PIVOT, f.date.max(), color="#EEF4FC")
        ax.plot(f.date, f.returns, color="#25516E", lw=0.36)
        ax.axvline(PIVOT, color="0.25", ls="--", lw=0.8)
        ax.set_ylim(-25, 25)
        ax.set_title(f"({chr(97+i)}) {label}")
        if i % 3 == 0:
            ax.set_ylabel("收益率 (%)")
    save(fig, out, "returns")


def annual_plots(folder, annual, out):
    def read(m, i):
        return pd.read_csv(annual / f"{m}__{MODELS[i]}.csv.gz", parse_dates=["date"])

    def variance(ax, m, start, end, models, train=False):
        for i in models:
            df = read(m, i)
            if train:
                c = fitted[m, MODELS[i]]
                y = panel(folder, m)
                y = y[y.date < PIVOT]
                if c["window"]:
                    y = y.tail(int(c["window"]))
                f, _ = path_nll(
                    MODELS[i],
                    c,
                    np.array(json.loads(c["params"])),
                    y.returns.to_numpy(),
                    constants(c),
                )
                df = pd.concat([y.assign(forecast_variance=np.exp(f)), df])
            d = df[df.date.between(start, end)]
            if i == models[0]:
                ax.plot(d.date, d.returns**2, lw=0.6, color=".75", label="收益平方")
            ax.plot(
                d.date,
                d.forecast_variance,
                label=LABELS[i],
                color=COLORS[i],
                lw=0.95,
                ls=["--", "-.", ":", "-", "--", "-."][i],
            )
        ax.set_ylabel("方差 (%²)")
        ax.set_title(NAMES[m])
        ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)

    params = pd.read_csv(CONFIG / "annual.csv", float_precision="round_trip")
    fitted = {(c["market"], c["model"]): c for c in params[params.year == 2018].to_dict("records")}
    for train in [True, False]:
        fig, axes = plt.subplots(2, 1, figsize=(9, 6.3), layout="constrained")
        for m, ax in zip(["S&P_500", "SSE_Composite"], axes):
            if train:
                ax.axvspan(PIVOT, pd.Timestamp("2018-12-31"), color="#EEF4FC")
                ax.axvline(PIVOT, ls="--", color=".25", lw=0.8)
                variance(ax, m, "2017-01-01", "2018-12-31", [3, 4, 5], True)
            else:
                ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-06-30"), color="#F1F1F1")
                variance(ax, m, PIVOT, "2025-04-30", list(range(6)))
        save(fig, out, "train_test" if train else "full_evaluation")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.3), layout="constrained")
    for m, ax in zip(["S&P_500", "SSE_Composite"], axes):
        variance(ax, m, "2020-02-01", "2020-06-30", list(range(6)))
        ax.xaxis.set_major_formatter(DateFormatter("%m-%d"))
    save(fig, out, "event_2020")
    for date, markets in EVENTS.items():
        t = pd.Timestamp(date)
        fig, axes = plt.subplots(
            len(markets), 1, figsize=(9, 2.9 * len(markets)), layout="constrained"
        )
        for m, ax in zip(markets, axes):
            variance(ax, m, t - pd.Timedelta(days=30), t + pd.Timedelta(days=60), list(range(6)))
            ax.axvline(t, ls="--", color=".25", lw=0.8)
            ax.xaxis.set_major_formatter(DateFormatter("%m-%d"))
        save(fig, out, "event_" + date)
    for m in ["S&P_500", "SSE_Composite"]:
        fig, axes = plt.subplots(2, 1, figsize=(9, 5.8), layout="constrained")
        for tag, ax in zip(["05", "01"], axes):
            for i in (3, 4, 5):
                d = read(m, i)
                if i == 3:
                    ax.plot(d.date, d.returns, lw=0.5, color=".7", label="收益率")
                ax.plot(d.date, d["VaR_" + tag], color=COLORS[i], label=LABELS[i], lw=0.85)
            breaches = d[d.returns <= d["VaR_" + tag]]
            ax.scatter(
                breaches.date, breaches.returns, s=8, color=COLORS[5], label="非对称模型超限"
            )
            ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=8)
            ax.set_title(f"{NAMES[m]}  {int(tag)}% VaR")
            ax.set_ylabel("收益率 (%)")
        save(fig, out, "var_" + m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--annual", type=Path)
    ap.add_argument("--local", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/figures"))
    args = ap.parse_args()
    if args.annual and not args.data:
        ap.error("--annual requires --data")
    args.out.mkdir(parents=True, exist_ok=True)
    from matplotlib.font_manager import fontManager

    fonts = {item.name for item in fontManager.ttflist}
    cjk = next(
        (
            item
            for item in ["SimSun", "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei"]
            if item in fonts
        ),
        "DejaVu Serif",
    )
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Serif", cjk],
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
        }
    )
    covar(args.local / "by_family.csv" if args.local else ROOT / "benchmarks/local.csv", args.out)
    if args.data:
        returns_figure(args.data, args.out)
    if args.annual:
        annual_plots(args.data, args.annual, args.out)
