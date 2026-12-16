"""STEP 3 - AI model that predicts building energy consumption.

`office_hours` is a schedule flag (Monday to Friday, 8 to 18), computed from
`hour` and `weekday`. It is not measured occupancy. With real data you can
supply a real occupancy column under the same name.
"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from src.evaluation import HourOfWeekAverage

FEATURES = ["hour", "weekday", "temperature_c", "irradiance_wm2", "office_hours"]
TARGET = "building_kw"
MODEL = "Gradient Boosting"

# hour, weekday and office_hours describe the same thing (the weekly schedule), so
# they are judged together. Judged one by one, each looks unimportant because the
# model can read the schedule from the others.
GROUPS = {
    "Weekly schedule (hour, weekday, office hours)": ["hour", "weekday", "office_hours"],
    "Temperature (air conditioning)": ["temperature_c"],
    "Sunlight (heat through windows)": ["irradiance_wm2"],
}


def get_models() -> dict:
    return {
        "Baseline (always the average)": DummyRegressor(strategy="mean"),
        "Baseline (average for each hour of the week)": HourOfWeekAverage(),
        # Two inputs only: the schedule flag and the temperature, as a straight line
        "Baseline (straight line on schedule + temperature)": make_pipeline(
            ColumnTransformer([("in", "passthrough", ["office_hours", "temperature_c"])]),
            LinearRegression(),
        ),
        MODEL: GradientBoostingRegressor(n_estimators=250, max_depth=4, random_state=42),
    }
