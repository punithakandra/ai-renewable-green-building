"""STEP 2 - AI model that predicts solar energy generation."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["hour", "day_of_year", "temperature_c", "cloud_cover", "irradiance_wm2"]


def train_solar_model(df):
    X, y = df[FEATURES], df["solar_kw"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    pred = np.clip(model.predict(X_te), 0, None)
    metrics = {
        "MAE_kW": mean_absolute_error(y_te, pred),
        "R2": r2_score(y_te, pred),
    }
    return model, X_te, y_te, pred, metrics
