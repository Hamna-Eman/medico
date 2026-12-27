"""Forecast next month and suggest an order."""
import math
import pandas as pd
from data import FEATURES, make_features
from evaluate import MODELS

def forecast_next(m, code, model_name):
    s = m[code]
    nxt = s.index[-1] + pd.offsets.MonthBegin()
    t = make_features(s.reindex(s.index.append(pd.DatetimeIndex([nxt]))))
    train = t.dropna()
    model = MODELS[model_name]().fit(train[FEATURES], train.target)
    return float(model.predict(t[FEATURES].tail(1))[0] * t.base.iloc[-1])

def recommend(stock, predicted, minimum):
    need = max(predicted, minimum)
    if stock <= 0:
        status = "Out of stock"
    elif stock < need:
        status = "Low stock"
    else:
        status = "Sufficient"
    return status, max(0, math.ceil(need - stock))
