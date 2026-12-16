"""STEP 1 - Get the data: simulated by default, or your own CSV.

Real sensor data is not always available, so by default we simulate one year
of hourly weather, solar-panel output and building energy use.

Because we wrote the formulas, we also know the BEST any model could possibly
do: the formula's own prediction, with only the random noise left over. That
is saved in the `*_best_possible` columns and used as a yardstick in the
evaluation. Real data has no such columns (see `load_csv`).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

RNG = np.random.default_rng(42)

SOLAR_NOISE_KW = 0.8       # random scatter added to solar output
BUILDING_NOISE_KW = 1.5    # random scatter added to building use
OFFICE_START, OFFICE_END = 8, 18   # office hours, Monday to Friday

# Columns a real CSV needs. The other columns the models use are derived from `time`.
REAL_DATA_COLUMNS = ["time", "temperature_c", "cloud_cover", "irradiance_wm2", "solar_kw", "building_kw"]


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
    mean_kw = panel_kw * (df["irradiance_wm2"] / 1000) * eff
    out = mean_kw + RNG.normal(0, SOLAR_NOISE_KW, len(df))
    df = df.copy()
    df["solar_kw"] = np.clip(out, 0, None)
    # Best possible prediction: the average of the noisy output, which is cut off
    # at zero (a panel cannot produce negative power).
    z = mean_kw / SOLAR_NOISE_KW
    df["solar_kw_best_possible"] = mean_kw * norm.cdf(z) + SOLAR_NOISE_KW * norm.pdf(z)
    return df


def generate_building_data(weather: pd.DataFrame) -> pd.DataFrame:
    """Building energy use (kW): cooling when hot, more use in office hours."""
    df = weather.copy()
    weekday = df.index.dayofweek.values
    office_hours = (
        (df["hour"] >= OFFICE_START) & (df["hour"] <= OFFICE_END) & (weekday < 5)
    ).astype(int)
    cooling = np.clip(df["temperature_c"] - 24, 0, None) * 2.2
    base = 12 + 18 * office_hours
    sun_heat = df["irradiance_wm2"] / 1000 * 6
    mean_kw = base + cooling * (0.4 + 0.6 * office_hours) + sun_heat
    df["office_hours"] = office_hours   # a schedule flag (Mon-Fri 8-18), not measured occupancy
    df["weekday"] = weekday
    df["building_kw_best_possible"] = mean_kw
    df["building_kw"] = np.clip(mean_kw + RNG.normal(0, BUILDING_NOISE_KW, len(df)), 3, None)
    return df


def generate_dataset() -> pd.DataFrame:
    """The full simulated year used by main.py."""
    return add_solar_output(generate_building_data(generate_weather()))


def load_csv(path: str) -> pd.DataFrame:
    """Load your own hourly data (real weather, solar plant and building meter).

    The CSV needs the columns listed in REAL_DATA_COLUMNS:
      time (e.g. 2025-03-01 14:00), temperature_c, cloud_cover (0-1),
      irradiance_wm2, solar_kw and building_kw.
    Add an `office_hours` column (1 during working hours, else 0) if you have
    real occupancy or schedule data; otherwise Mon-Fri 8-18 is assumed.
    """
    df = pd.read_csv(path)
    missing = [c for c in REAL_DATA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s): {', '.join(missing)}. Needed: {', '.join(REAL_DATA_COLUMNS)}")
    df["time"] = pd.to_datetime(df["time"])
    df = df.dropna(subset=REAL_DATA_COLUMNS).sort_values("time")
    if df["time"].duplicated().any():
        raise ValueError(f"{path} has duplicate timestamps; keep one row per hour.")
    df = df.set_index("time")
    df["hour"] = df.index.hour
    df["weekday"] = df.index.dayofweek
    df["day_of_year"] = df.index.dayofyear
    df["month"] = df.index.month
    if "office_hours" not in df.columns:
        df["office_hours"] = (
            (df["hour"] >= OFFICE_START) & (df["hour"] <= OFFICE_END) & (df["weekday"] < 5)
        ).astype(int)
    return df
