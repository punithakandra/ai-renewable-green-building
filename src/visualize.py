"""STEP 6 - Turn results into clear charts (saved in outputs/)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import CEILING_NAME

GREEN, BLUE, ORANGE, GREY = "#2e8b57", "#1f77b4", "#ff9f1c", "#888888"


def _save(fig, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _week_slice(index):
    """A full Monday-to-Sunday week from the middle of the data (shows the weekend dip)."""
    mid = index[len(index) // 2].normalize()
    start = mid - pd.Timedelta(days=mid.dayofweek)
    return slice(start, start + pd.Timedelta(days=7) - pd.Timedelta(hours=1))


def plot_solar(y, pred, outdir):
    """`pred` holds out-of-fold predictions: every hour was predicted by a model that never saw its month."""
    week = _week_slice(y.index)
    y_w, p_w = y.loc[week], pd.Series(pred, index=y.index).loc[week]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_w.index, y_w.values, label="Actual", color=ORANGE, lw=2)
    ax.plot(p_w.index, p_w.values, label="AI prediction (month unseen)", color=BLUE, ls="--", lw=2)
    ax.set_title("Solar Power: Actual vs AI Prediction (one week)")
    ax.set_ylabel("Power (kW)")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "1_solar_forecast.png", outdir)


def plot_building(y, pred, importance, outdir):
    week = _week_slice(y.index)
    y_w, p_w = y.loc[week], pd.Series(pred, index=y.index).loc[week]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(y_w.index, y_w.values, label="Actual", color=GREY, lw=2)
    axes[0].plot(p_w.index, p_w.values, label="AI prediction (month unseen)", color=GREEN, ls="--", lw=2)
    axes[0].set_title("Building Energy: Actual vs AI (one week)")
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].tick_params(axis="x", rotation=25)

    items = sorted(importance.items(), key=lambda x: x[1])
    bars = axes[1].barh([k for k, _ in items], [v * 100 for _, v in items], color=GREEN)
    axes[1].bar_label(bars, fmt="%.0f%%", padding=3)
    axes[1].set_title("What does the model rely on?")
    axes[1].set_xlabel("Share of the model's accuracy (%)")
    axes[1].set_xlim(0, 100)
    return _save(fig, "2_building_energy.png", outdir)


def plot_daily_balance(solar, demand, outdir):
    """Average 24-hour profile: solar vs building demand."""
    hours = np.arange(24)
    s = solar.groupby(solar.index.hour).mean()
    d = demand.groupby(demand.index.hour).mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(hours, s.values, color=ORANGE, alpha=0.4, label="Solar generation")
    ax.plot(hours, d.values, color=GREEN, lw=3, label="Building demand")
    ax.set_title("Average Day: Solar Generation vs Building Demand")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Power (kW)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "3_daily_energy_balance.png", outdir)


def plot_scenarios(df, outdir):
    """Bars = assumed savings. Whiskers = what if every saving is half / 1.5 times as large."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    colors = [GREY] + [BLUE] * (len(df) - 2) + [GREEN]
    share = df["Solar share %"].to_numpy()
    low, high = df["Solar share % (savings x0.5)"].to_numpy(), df["Solar share % (savings x1.5)"].to_numpy()
    ax.bar(df["Scenario"], share, color=colors)
    ax.errorbar(df["Scenario"], share, yerr=[share - low, high - share], fmt="none", ecolor="black", capsize=5, lw=1.3)
    for i, (s, h) in enumerate(zip(share, high)):
        ax.text(i, h + 1.0, f"{s:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Green Upgrades: Share of Energy Covered by Solar\n(whiskers: if the assumed savings are half / 1.5 times as large)")
    ax.set_ylabel("Solar share (%)")
    ax.set_ylim(0, max(high) * 1.2)
    ax.tick_params(axis="x", rotation=15)
    return _save(fig, "4_green_upgrades.png", outdir)


def plot_accuracy(solar_table, building_table, outdir):
    """R2 of each model against simple baselines. Dots, not bars: the axis does not start at zero,
    and bar lengths would exaggerate tiny differences. Dashed line = best possible score
    (simulated data only)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, table, title, color in [
        (axes[0], solar_table, "Solar model", BLUE),
        (axes[1], building_table, "Building model", GREEN),
    ]:
        t = table.drop(index=["Baseline (always the average)", CEILING_NAME], errors="ignore")
        labels = [n.replace("Baseline ", "").strip("()").capitalize() if n.startswith("Baseline") else n for n in t.index]
        r2 = t["R2"].to_numpy()
        ceiling = table.loc[CEILING_NAME, "R2"] if CEILING_NAME in table.index else None
        lo = min(r2.min(), ceiling if ceiling is not None else 1) - 0.08
        y = np.arange(len(t))
        for yi, v, name in zip(y, r2, t.index):
            c = GREY if name.startswith("Baseline") else color
            ax.plot(v, yi, "o", color=c, ms=11, zorder=3)
            ax.annotate(f"{v:.3f}", (v, yi), xytext=(-10, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=10)
        if ceiling is not None:
            ax.axvline(ceiling, color="black", ls="--", lw=1.2, zorder=2)
            ax.annotate("best possible on this data", xy=(ceiling, 1), xycoords=("data", "axes fraction"),
                        xytext=(-6, -5), textcoords="offset points", ha="right", va="top", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(lo, 1.0 + (1.0 - lo) * 0.03)
        ax.set_ylim(len(t) - 0.4, -0.9)
        ax.set_title(f"{title}: accuracy vs baselines")
        ax.set_xlabel("R2 on unseen months (higher = better; axis does not start at 0)")
        ax.grid(axis="x", alpha=0.3)
    return _save(fig, "5_accuracy_vs_baselines.png", outdir)
