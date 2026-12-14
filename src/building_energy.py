"""STEP 3 - AI model that predicts building energy consumption."""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["hour", "weekday", "month", "temperature_c", "irradiance_wm2", "occupancy"]


def train_building_model(df):
    X, y = df[FEATURES], df["building_kw"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)
    model = GradientBoostingRegressor(n_estimators=250, max_depth=4, random_state=42)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "MAE_kW": mean_absolute_error(y_te, pred),
        "R2": r2_score(y_te, pred),
    }
    importance = dict(zip(FEATURES, model.feature_importances_))
    return model, X_te, y_te, pred, metrics, importance
