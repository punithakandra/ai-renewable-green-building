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


def _scenario_cuts(scale: float = 1.0) -> dict:
    """Energy cut per scenario. `scale` multiplies every assumed saving."""
    cuts = {k: v * scale for k, v in UPGRADES.items()}
    cuts["All upgrades"] = 1 - np.prod([1 - v for v in cuts.values()])
    return {"Current building": 0.0, **cuts}


def upgrade_scenarios(solar_pred_kw, building_pred_kw, low_scale=0.5, high_scale=1.5) -> pd.DataFrame:
    """Compare solar share for: none, each single upgrade, and all upgrades.

    The saving of each upgrade is an ASSUMPTION (see UPGRADES), not something the
    AI learned: the models were never trained on a building before and after an
    upgrade. So every scenario is also run with the assumed savings cut to half
    (`low_scale`) and raised to 1.5 times (`high_scale`), to show how much the
    answer depends on them.
    """
    solar = np.asarray(solar_pred_kw)
    building = np.asarray(building_pred_kw)
    base_grid = energy_balance(solar, building)["grid_kwh"]
    cuts, low, high = _scenario_cuts(), _scenario_cuts(low_scale), _scenario_cuts(high_scale)
    rows = []
    for name, cut in cuts.items():
        bal = energy_balance(solar, building * (1 - cut))
        share_low = energy_balance(solar, building * (1 - low[name]))["solar_share_pct"]
        share_high = energy_balance(solar, building * (1 - high[name]))["solar_share_pct"]
        rows.append(
            {
                "Scenario": name,
                "Energy cut %": round(cut * 100, 1),
                "Demand kWh": round(bal["demand_kwh"]),
                "Grid kWh": round(bal["grid_kwh"]),
                "Solar share %": round(bal["solar_share_pct"], 1),
                "Solar share % (savings x0.5)": round(share_low, 1),
                "Solar share % (savings x1.5)": round(share_high, 1),
                "Grid saved vs now kWh": round(base_grid - bal["grid_kwh"]),
            }
        )
    return pd.DataFrame(rows)
