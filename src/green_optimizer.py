"""STEP 4 - Green building optimizer.

Combines both AI predictions to answer:
  * How much of the building's energy can the solar plant cover?
  * How much money and CO2 does that save?
  * What happens if we apply green-building upgrades?
"""
import numpy as np
import pandas as pd

GRID_PRICE_PER_KWH = 8.0       # INR per kWh (change for your region)
GRID_CO2_KG_PER_KWH = 0.71     # India grid average, kg CO2 per kWh

# Upgrade name -> fraction of building energy it saves
UPGRADES = {
    "LED lighting": 0.08,
    "Smart AI thermostat": 0.12,
    "Better insulation": 0.10,
    "Cool reflective roof": 0.05,
}


def energy_balance(solar_pred_kw, building_pred_kw) -> dict:
    """All inputs are hourly kW arrays of the same length (1 hour = kW -> kWh)."""
    solar = np.asarray(solar_pred_kw)
    demand = np.asarray(building_pred_kw)
    used_solar = np.minimum(solar, demand)
    grid = demand - used_solar
    return {
        "demand_kwh": demand.sum(),
        "solar_used_kwh": used_solar.sum(),
        "grid_kwh": grid.sum(),
        "solar_share_pct": 100 * used_solar.sum() / demand.sum(),
        "surplus_kwh": (solar - used_solar).sum(),
    }


def savings(bal: dict) -> dict:
    return {
        "money_saved_inr": bal["solar_used_kwh"] * GRID_PRICE_PER_KWH,
        "co2_avoided_kg": bal["solar_used_kwh"] * GRID_CO2_KG_PER_KWH,
    }


def upgrade_scenarios(solar_pred_kw, building_pred_kw) -> pd.DataFrame:
    """Compare solar share for: none, each single upgrade, and all upgrades."""
    rows = []
    scenarios = {"Current building": 0.0}
    scenarios.update({k: v for k, v in UPGRADES.items()})
    total = 1 - np.prod([1 - v for v in UPGRADES.values()])
    scenarios["All upgrades"] = total

    base_grid = energy_balance(solar_pred_kw, building_pred_kw)["grid_kwh"]
    for name, cut in scenarios.items():
        demand = np.asarray(building_pred_kw) * (1 - cut)
        bal = energy_balance(solar_pred_kw, demand)
        rows.append(
            {
                "Scenario": name,
                "Energy cut %": round(cut * 100, 1),
                "Demand kWh": round(bal["demand_kwh"]),
                "Grid kWh": round(bal["grid_kwh"]),
                "Solar share %": round(bal["solar_share_pct"], 1),
                "Grid saved vs now kWh": round(base_grid - bal["grid_kwh"]),
            }
        )
    return pd.DataFrame(rows)
