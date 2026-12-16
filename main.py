"""AI-Powered Renewable Energy & Green Building - run everything.

Usage:  python main.py                 # simulated year of data
        python main.py --data my.csv   # your own hourly data (see src/data_generator.py: load_csv)
"""
import argparse
import json
import os

import pandas as pd

from src import building_energy, solar_forecast
from src.data_generator import generate_dataset, load_csv
from src.evaluation import CEILING_NAME, N_FOLDS, cross_validate, grouped_importance
from src.green_optimizer import energy_balance, savings, upgrade_scenarios
from src.visualize import plot_accuracy, plot_building, plot_daily_balance, plot_scenarios, plot_solar

OUT = "outputs"


def line(title):
    print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)


def run_model(module, df, simulated, months):
    """Cross-validate one model module. Returns (table, out-of-fold predictions of the main model)."""
    X, y = df[module.FEATURES], df[module.TARGET]
    best_possible = df[module.TARGET + "_best_possible"] if simulated else None
    table, oof = cross_validate(module.get_models(), X, y, months, ceiling=best_possible)
    print(table.round(4).to_string())
    return table, oof[module.MODEL]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="CSV with your own hourly data instead of the simulated year")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)

    line("STEP 1: Get one year of hourly data")
    simulated = args.data is None
    df = generate_dataset() if simulated else load_csv(args.data)
    source = "simulated" if simulated else args.data
    months = (df.index.year * 100 + df.index.month).to_numpy()  # test whole months at a time
    if len(set(months)) < N_FOLDS:
        raise SystemExit(
            f"Need at least {N_FOLDS} different calendar months of data to test on unseen months, "
            f"but {source} has {len(set(months))}."
        )
    print(f"Data            : {source}")
    print(f"Rows            : {len(df)} hours ({len(df) / 24:.0f} days, {len(set(months))} calendar months)")
    print(df[["temperature_c", "irradiance_wm2", "solar_kw", "building_kw"]].describe().round(1).loc[["mean", "max"]])
    if not simulated:
        print("Note: real data has no 'best possible' yardstick, so compare models with the baselines.")

    line("STEP 2: AI model - solar generation forecast (tested on months it has not seen)")
    solar_table, s_pred = run_model(solar_forecast, df, simulated, months)
    plot_solar(df["solar_kw"], s_pred, OUT)

    line("STEP 3: AI model - building energy forecast (tested on months it has not seen)")
    building_table, b_pred = run_model(building_energy, df, simulated, months)
    importance = grouped_importance(
        building_energy.get_models()[building_energy.MODEL],
        df[building_energy.FEATURES], df[building_energy.TARGET], months, building_energy.GROUPS,
    )
    print("\nWhat the model relies on:", ", ".join(f"{k} ({v:.0%})" for k, v in sorted(importance.items(), key=lambda x: -x[1])))
    plot_building(df["building_kw"], b_pred, importance, OUT)
    plot_accuracy(solar_table, building_table, OUT)

    line("STEP 4: Energy balance over the whole period")
    solar_series = pd.Series(s_pred, index=df.index)
    demand_series = pd.Series(b_pred, index=df.index)
    bal_ai = energy_balance(solar_series.values, demand_series.values)
    bal_true = energy_balance(df["solar_kw"].values, df["building_kw"].values)
    sav_ai, sav_true = savings(bal_ai), savings(bal_true)
    print(f"Period               : {len(df) / 24:.0f} days")
    print(f"{'':22s}{'from AI forecasts':>20s}{'from actual data':>20s}")
    for label, key, src_ai, src_true in [
        ("Building demand kWh", "demand_kwh", bal_ai, bal_true),
        ("Covered by solar kWh", "solar_used_kwh", bal_ai, bal_true),
        ("Bought from grid kWh", "grid_kwh", bal_ai, bal_true),
        ("Solar share %", "solar_share_pct", bal_ai, bal_true),
    ]:
        print(f"{label:22s}{src_ai[key]:>20,.1f}{src_true[key]:>20,.1f}")
    print(f"{'Money saved (INR)':22s}{sav_ai['money_saved_inr']:>20,.0f}{sav_true['money_saved_inr']:>20,.0f}")
    print(f"{'CO2 avoided (kg)':22s}{sav_ai['co2_avoided_kg']:>20,.0f}{sav_true['co2_avoided_kg']:>20,.0f}")
    plot_daily_balance(solar_series, demand_series, OUT)

    line("STEP 5: What if we make the building greener? (assumed savings, not learned)")
    scen = upgrade_scenarios(solar_series.values, demand_series.values)
    print(scen.to_string(index=False))
    plot_scenarios(scen, OUT)

    # Hourly forecasts (each predicted while its month was unseen). The dashboard (app.py)
    # reads this file, so it opens instantly and needs no model training.
    pd.DataFrame(
        {
            "solar_actual": df["solar_kw"],
            "solar_forecast": s_pred,
            "building_actual": df["building_kw"],
            "building_forecast": b_pred,
        },
        index=df.index,
    ).rename_axis("time").round(3).to_csv(f"{OUT}/hourly_forecasts.csv")
    solar_table.round(4).to_csv(f"{OUT}/solar_model_scores.csv")
    building_table.round(4).to_csv(f"{OUT}/building_model_scores.csv")
    scen.to_csv(f"{OUT}/upgrade_scenarios.csv", index=False)
    with open(f"{OUT}/results_summary.json", "w") as f:
        json.dump(
            {
                "data": source,
                "days": round(len(df) / 24),
                "solar_model": solar_table.loc[solar_forecast.MODEL].round(4).to_dict(),
                "solar_best_possible": solar_table.loc[CEILING_NAME].round(4).to_dict() if simulated else None,
                "building_model": building_table.loc[building_energy.MODEL].round(4).to_dict(),
                "building_best_possible": building_table.loc[CEILING_NAME].round(4).to_dict() if simulated else None,
                "building_importance": {k: round(v, 4) for k, v in importance.items()},
                "energy_balance_from_ai_forecasts": {k: round(float(v), 2) for k, v in bal_ai.items()},
                "energy_balance_from_actual_data": {k: round(float(v), 2) for k, v in bal_true.items()},
                "savings_from_ai_forecasts": {k: round(float(v), 2) for k, v in sav_ai.items()},
                "savings_from_actual_data": {k: round(float(v), 2) for k, v in sav_true.items()},
            },
            f, indent=2,
        )
    print(f"\nDone. Charts and results saved in the '{OUT}/' folder.")


if __name__ == "__main__":
    main()
