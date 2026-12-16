"""STEP 2 - AI model that predicts solar energy generation.

Inputs: hour, temperature, cloud cover and sunlight. Calendar columns such as
day of year were dropped: sunlight already carries the season, and removing
them changed no score.
"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

FEATURES = ["hour", "temperature_c", "cloud_cover", "irradiance_wm2"]
TARGET = "solar_kw"
MODEL = "Random Forest"

# Inputs that carry the same information are scrambled together (see grouped_importance)
GROUPS = {
    "Sunlight and clouds": ["irradiance_wm2", "cloud_cover"],
    "Temperature": ["temperature_c"],
    "Time of day": ["hour"],
}


def get_models() -> dict:
    return {
        "Baseline (always the average)": DummyRegressor(strategy="mean"),
        # One input only: a straight line through the amount of sunlight
        "Baseline (straight line on sunlight)": make_pipeline(
            ColumnTransformer([("sun", "passthrough", ["irradiance_wm2"])]),
            LinearRegression(),
        ),
        MODEL: RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1),
    }
