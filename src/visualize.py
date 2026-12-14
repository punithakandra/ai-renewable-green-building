"""STEP 5 - Turn results into clear charts (saved in outputs/)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GREEN, BLUE, ORANGE, GREY = "#2e8b57", "#1f77b4", "#ff9f1c", "#888888"


def _save(fig, name, outdir):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_solar(y_te, pred, outdir):
    n = 24 * 5
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_te.index[:n], y_te.values[:n], label="Actual", color=ORANGE, lw=2)
    ax.plot(y_te.index[:n], pred[:n], label="AI prediction", color=BLUE, ls="--", lw=2)
    ax.set_title("Solar Power: Actual vs AI Prediction (5 days)")
    ax.set_ylabel("Power (kW)")
    ax.legend()
    ax.grid(alpha=0.3)
    return _save(fig, "1_solar_forecast.png", outdir)


def plot_building(y_te, pred, importance, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    n = 24 * 5
    axes[0].plot(y_te.index[:n], y_te.values[:n], label="Actual", color=GREY, lw=2)
    axes[0].plot(y_te.index[:n], pred[:n], label="AI prediction", color=GREEN, ls="--", lw=2)
    axes[0].set_title("Building Energy: Actual vs AI (5 days)")
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].tick_params(axis="x", rotation=25)

    items = sorted(importance.items(), key=lambda x: x[1])
    axes[1].barh([k for k, _ in items], [v for _, v in items], color=GREEN)
    axes[1].set_title("What drives building energy use?")
    axes[1].set_xlabel("Importance")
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
    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = [GREY] + [BLUE] * (len(df) - 2) + [GREEN]
    bars = ax.bar(df["Scenario"], df["Solar share %"], color=colors)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_title("Green Upgrades: Share of Energy Covered by Solar")
    ax.set_ylabel("Solar share (%)")
    ax.set_ylim(0, max(df["Solar share %"]) * 1.2)
    ax.tick_params(axis="x", rotation=15)
    return _save(fig, "4_green_upgrades.png", outdir)
