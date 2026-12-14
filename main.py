"""AI-Powered Renewable Energy & Green Building - run everything.

Usage:  python main.py
"""
import json
import os

from src.building_energy import train_building_model
from src.data_generator import add_solar_output, generate_building_data, generate_weather
from src.green_optimizer import energy_balance, savings, upgrade_scenarios
from src.solar_forecast import train_solar_model
from src.visualize import plot_building, plot_daily_balance, plot_scenarios, plot_solar

OUT = "outputs"


def line(title):
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)


def main():
    line("STEP 1: Creating one year of hourly data")
    weather = generate_weather()
    df = add_solar_output(generate_building_data(weather))
    print(f"Rows: {len(df)} hours ({len(df)//24} days)")
    print(df[["temperature_c", "irradiance_wm2", "solar_kw", "building_kw"]].describe().round(1).loc[["mean", "max"]])

    line("STEP 2: AI model - solar generation forecast")
    s_model, s_X, s_y, s_pred, s_met = train_solar_model(df)
    print(f"Average error : {s_met['MAE_kW']:.2f} kW")
    print(f"Accuracy (R2) : {s_met['R2']:.3f}  (1.0 = perfect)")
    plot_solar(s_y, s_pred, OUT)

    line("STEP 3: AI model - building energy forecast")
    b_model, b_X, b_y, b_pred, b_met, imp = train_building_model(df)
    print(f"Average error : {b_met['MAE_kW']:.2f} kW")
    print(f"Accuracy (R2) : {b_met['R2']:.3f}")
    print("Top drivers   :", ", ".join(f"{k} ({v:.0%})" for k, v in sorted(imp.items(), key=lambda x: -x[1])[:3]))
    plot_building(b_y, b_pred, imp, OUT)

    line("STEP 4: Green building optimizer (test period)")
    import pandas as pd

    solar_series = pd.Series(s_pred, index=s_y.index)
    demand_series = pd.Series(b_pred, index=b_y.index)
    bal = energy_balance(solar_series.values, demand_series.values)
    sav = savings(bal)
    days = len(solar_series) / 24
    print(f"Test period          : {days:.0f} days")
    print(f"Building demand      : {bal['demand_kwh']:,.0f} kWh")
    print(f"Covered by solar     : {bal['solar_used_kwh']:,.0f} kWh ({bal['solar_share_pct']:.1f}%)")
    print(f"Bought from grid     : {bal['grid_kwh']:,.0f} kWh")
    print(f"Money saved          : INR {sav['money_saved_inr']:,.0f}")
    print(f"CO2 avoided          : {sav['co2_avoided_kg']:,.0f} kg")
    plot_daily_balance(solar_series, demand_series, OUT)

    line("STEP 5: What if we make the building greener?")
    scen = upgrade_scenarios(solar_series.values, demand_series.values)
    print(scen.to_string(index=False))
    plot_scenarios(scen, OUT)

    os.makedirs(OUT, exist_ok=True)
    scen.to_csv(f"{OUT}/upgrade_scenarios.csv", index=False)
    with open(f"{OUT}/results_summary.json", "w") as f:
        json.dump(
            {
                "solar_model": {k: round(v, 4) for k, v in s_met.items()},
                "building_model": {k: round(v, 4) for k, v in b_met.items()},
                "energy_balance": {k: round(float(v), 2) for k, v in bal.items()},
                "savings": {k: round(float(v), 2) for k, v in sav.items()},
            },
            f, indent=2,
        )
    print(f"\nDone. Charts and results saved in the '{OUT}/' folder.")


if __name__ == "__main__":
    main()
