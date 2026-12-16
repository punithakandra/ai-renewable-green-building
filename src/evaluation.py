"""Fair testing for both AI models.

Three things make a score believable:

1. Month-blocked cross-validation. Every month of the year is predicted by a
   model that never saw that month (6 folds of 2 months). Every hour of the
   year is tested, so results are not limited to one season.
2. Baselines. A score only means something next to simple alternatives, such
   as "always guess the average" or a straight line through one input.
3. A ceiling (simulated data only). The simulator adds random noise that no
   model can predict. Knowing the formula gives the best possible score. A
   model close to it has learned everything there is to learn.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

N_FOLDS = 6
CEILING_NAME = "Best possible (knows the simulator's formula)"


class HourOfWeekAverage(BaseEstimator, RegressorMixin):
    """Baseline: predict the average seen in the same hour of the same weekday."""

    def fit(self, X, y):
        key = (X["weekday"].astype(int) * 24 + X["hour"].astype(int)).to_numpy()
        self.table_ = pd.Series(np.asarray(y, float)).groupby(key).mean()
        self.default_ = float(np.mean(y))
        return self

    def predict(self, X):
        key = (X["weekday"].astype(int) * 24 + X["hour"].astype(int)).to_numpy()
        return pd.Series(key).map(self.table_).fillna(self.default_).to_numpy()


def score(y_true, y_pred) -> dict:
    return {"R2": r2_score(y_true, y_pred), "MAE": mean_absolute_error(y_true, y_pred)}


def cross_validate(models: dict, X, y, months, ceiling=None):
    """Return (score table, out-of-fold predictions per model).

    `ceiling` is an optional array: the best possible prediction (simulated data).
    """
    y_arr = np.asarray(y, float)
    splits = list(GroupKFold(n_splits=N_FOLDS).split(X, y, groups=months))
    oof_all, rows = {}, []
    for name, est in models.items():
        oof = np.zeros(len(y_arr))
        for tr, te in splits:
            m = clone(est).fit(X.iloc[tr], y.iloc[tr])
            oof[te] = np.clip(m.predict(X.iloc[te]), 0, None)  # power use is never negative
        oof_all[name] = oof
        s = score(y_arr, oof)
        s["R2 spread (+/-)"] = float(np.std([r2_score(y_arr[te], oof[te]) for _, te in splits]))
        rows.append({"Model": name, **s})
    if ceiling is not None:
        c = np.asarray(ceiling, float)
        s = score(y_arr, c)
        s["R2 spread (+/-)"] = float(np.std([r2_score(y_arr[te], c[te]) for _, te in splits]))
        rows.append({"Model": CEILING_NAME, **s})
    return pd.DataFrame(rows).set_index("Model"), oof_all


def grouped_importance(estimator, X, y, months, groups: dict, n_repeats: int = 3, seed: int = 0) -> dict:
    """What does the model rely on? Share of lost accuracy when a group of inputs is scrambled.

    Inputs that carry the same information (e.g. hour, weekday and office hours)
    must be scrambled together, otherwise the model just reads the information
    from the copy that is left and every copy looks unimportant. Measured on
    months the model has not seen. Shares add up to 1.
    """
    rng = np.random.default_rng(seed)
    drops = {g: 0.0 for g in groups}
    splits = list(GroupKFold(n_splits=N_FOLDS).split(X, y, groups=months))
    for tr, te in splits:
        m = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        X_te, y_te = X.iloc[te], y.iloc[te]
        base = r2_score(y_te, m.predict(X_te))
        for g, cols in groups.items():
            for _ in range(n_repeats):
                X_perm = X_te.copy()
                X_perm[cols] = X_te[cols].to_numpy()[rng.permutation(len(X_te))]
                drops[g] += (base - r2_score(y_te, m.predict(X_perm))) / (n_repeats * len(splits))
    drops = {g: max(v, 0.0) for g, v in drops.items()}
    total = sum(drops.values()) or 1.0
    return {g: v / total for g, v in drops.items()}
