"""第五章图件：拟合曲线、极端冲击对比。

风格按期刊惯例：无上右边框、细线、收敛配色、图例置于图外或空白处。
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if not __package__:
    sys.path.insert(0, os.path.dirname(HERE))
ROOT = os.environ.get(
    "GAS_SIM_OUTPUT", os.path.join(os.path.dirname(HERE), "outputs", "simulation")
)
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 0.9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

C_TRUE = "#000000"
C_GAS = "#7f7f7f"
C_ADAM = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"

TRUE = dict(omega=-0.06, beta=0.97, gamma=0.12, delta=0.08)
SHAPES = {"normal": None, "student_t8": 8.0, "ged": 1.5}
LABEL = {"normal": "(a) 正态分布", "student_t8": "(b) Student-$t$(8)", "ged": "(c) GED(1.5)"}


def _save(fig, stem):
    """文件被占用时自动换名保存。"""
    import time

    for ext in ("png", "pdf"):
        target = os.path.join(FIG, f"{stem}.{ext}")
        try:
            fig.savefig(target, bbox_inches="tight")
        except OSError:
            alt = os.path.join(FIG, f"{stem}_v2.{ext}")
            fig.savefig(alt, bbox_inches="tight")
            print("locked, wrote", alt)


def _clean(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.9", linewidth=0.5)
    ax.set_axisbelow(True)


def fig_fit():
    from simulation import core
    from simulation import estimation
    from simulation.core import Parameters, Settings, path

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, dist in zip(axes, ["normal", "student_t8", "ged"]):
        family = "student_t" if dist.startswith("student") else dist
        seed = (20261020, 21, ["normal", "student_t8", "ged"].index(dist), 8, 1500, 0, 0)
        ret, f0, _ = core.simulate(
            1500, Parameters(**TRUE), family, SHAPES[dist], seed, Settings(kappa=0.0), burn=500
        )
        truth = path(
            ret,
            Parameters(**TRUE),
            family,
            SHAPES[dist],
            Settings(kappa=0.0),
            initial_f=f0,
            initial_m=0.0,
            initial_v=0.0,
            elapsed=0,
        )
        h_true = truth[:, 2]
        ax.plot(h_true, color=C_TRUE, lw=0.7, label="真实条件方差")
        for name, adam, fix_delta, col, ls in (
            ("标准 GAS", False, True, C_GAS, "--"),
            ("非对称 GAS-Adam", True, False, C_ADAM, "-"),
        ):
            fit = estimation.fit(ret, family, kappa=0.0, adam=adam, fix_delta=fix_delta)
            if fit["status"] != "OK":
                continue
            nat = fit["selected"]["natural"]
            p = Parameters(nat["omega"], nat["beta"], nat["gamma"], nat["delta"])
            h_hat = path(
                ret,
                p,
                family,
                nat.get("shape"),
                Settings(adam=adam),
                initial_f=nat["f_init"],
                initial_m=0.0,
                initial_v=0.0,
                elapsed=0,
            )[:, 2]
            ax.plot(h_hat, color=col, lw=0.9, ls=ls, label=name)
        ax.set_title(LABEL[dist])
        ax.set_xlabel("交易日")
        ax.set_ylim(0, np.percentile(h_true, 99.5) * 1.08)
        ax.set_xlim(0, 1500)
        _clean(ax)
    axes[0].set_ylabel("条件方差")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "fig5-1_fit")
    plt.close(fig)


def fig_shock():
    rows = [
        json.loads(l)
        for l in open(os.path.join(ROOT, "extreme_sim/detail.jsonl"), encoding="utf-8")
    ]
    models = [
        ("GAS", "标准 GAS"),
        ("GAS+下行", "GAS + 下行"),
        ("对称GAS-Adam", "对称 GAS-Adam"),
        ("非对称GAS-Adam", "非对称 GAS-Adam"),
    ]
    jump, calm = [], []
    for key, _ in models:
        s = [r for r in rows if r["model"] == key and r["status"] == "OK"]
        if not any(r.get("rel_post") is not None for r in s) or not any(
            r.get("rel_other") is not None for r in s
        ):
            print("Skipping the shock plot until all models have valid observations")
            return
        jump.append(np.mean([r["rel_post"] for r in s if r.get("rel_post") is not None]) * 100)
        calm.append(np.mean([r["rel_other"] for r in s if r.get("rel_other") is not None]) * 100)
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(5.8, 2.7))
    ax.bar(x - 0.19, jump, width=0.36, label="冲击后五个观测日", color=C_BLUE)
    ax.bar(
        x + 0.19,
        calm,
        width=0.36,
        label="其余日期",
        color="#EAF1F6",
        edgecolor="#30596E",
        hatch="//",
    )
    for i, (a, b) in enumerate(zip(jump, calm)):
        ax.text(i - 0.19, a + 0.4, f"{a:.2f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + 0.19, b + 0.4, f"{b:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in models])
    ax.set_ylabel("条件方差的相对误差（%）")
    ax.set_ylim(0, max(jump) * 1.22)
    ax.legend(frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.02))
    _clean(ax)
    fig.tight_layout()
    _save(fig, "fig5-2_shock")
    plt.close(fig)


if __name__ == "__main__":
    fig_fit()
    if os.path.exists(os.path.join(ROOT, "extreme_sim/detail.jsonl")):
        fig_shock()
