"""STEP 1 - Create realistic sample data.

Real sensor data is not always available, so we simulate one year of
hourly weather, solar-panel output and building energy use.
You can replace these functions with your own CSV data later.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)


def generate_weather(days: int = 365) -> pd.DataFrame:
    """Hourly weather: temperature, cloud cover, sunlight (irradiance)."""
    idx = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    hour = idx.hour.values
    doy = idx.dayofyear.values

    # Sun strength: zero at night, peak at noon, stronger in summer
    daylight = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
    season = 0.75 + 0.25 * np.sin((doy - 80) / 365 * 2 * np.pi)
    cloud = np.clip(RNG.normal(0.35, 0.25, len(idx)), 0, 1)
    irradiance = 1000 * daylight * season * (1 - 0.75 * cloud)

    temp = (
        25 + 8 * np.sin((doy - 100) / 365 * 2 * np.pi)
        + 5 * np.sin((hour - 9) / 24 * 2 * np.pi)
        + RNG.normal(0, 1.5, len(idx))
    )
    return pd.DataFrame(
        {
            "hour": hour,
            "day_of_year": doy,
            "month": idx.month,
            "temperature_c": temp,
            "cloud_cover": cloud,
            "irradiance_wm2": irradiance,
        },
        index=idx,
    )


def add_solar_output(df: pd.DataFrame, panel_kw: float = 50.0) -> pd.DataFrame:
    """Solar plant output (kW). Panels lose efficiency when very hot."""
    eff = 1 - 0.004 * np.clip(df["temperature_c"] - 25, 0, None)
    out = panel_kw * (df["irradiance_wm2"] / 1000) * eff
    out = out + RNG.normal(0, 0.8, len(df))
    df = df.copy()
    df["solar_kw"] = np.clip(out, 0, None)
    return df


def generate_building_data(weather: pd.DataFrame) -> pd.DataFrame:
    """Building energy use (kW): cooling when hot, more use in office hours."""
    df = weather.copy()
    weekday = df.index.dayofweek.values
    office_hours = ((df["hour"] >= 8) & (df["hour"] <= 18) & (weekday < 5)).astype(int)
    cooling = np.clip(df["temperature_c"] - 24, 0, None) * 2.2
    base = 12 + 18 * office_hours
    sun_heat = df["irradiance_wm2"] / 1000 * 6
    df["occupancy"] = office_hours
    df["weekday"] = weekday
    df["building_kw"] = np.clip(
        base + cooling * (0.4 + 0.6 * office_hours) + sun_heat + RNG.normal(0, 1.5, len(df)),
        3, None,
    )
    return df
