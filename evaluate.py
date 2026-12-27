"""Choose the model on validation months, then score it on the final 36 unseen months."""
import pandas as pd
from data import FEATURES, NAMES, load, make_features
from linear_model import build_linear
from knn_model import build_knn

MODELS = {"Linear": build_linear, "KNN k=3": lambda: build_knn(3),
          "KNN k=7": lambda: build_knn(7)}

def predict(t, train, test, name):
    a, b = t.iloc[train], t.iloc[test]
    return MODELS[name]().fit(a[FEATURES], a.target).predict(b[FEATURES]) * b.base

def evaluate(m, period="test"):
    rows = []
    for c in NAMES:
        t = make_features(m[c]).dropna()
        end = len(t) if period == "test" else len(t) - 36
        train, test = slice(0, end - 36), slice(end - 36, end)
        actual = t.actual.iloc[test]
        preds = {n: predict(t, train, test, n) for n in MODELS}
        preds["Baseline (last year)"] = m[c].shift(12).loc[actual.index]
        for n, p in preds.items():
            err = p - actual
            rows.append({"group": NAMES[c], "model": n, "MAE": err.abs().mean(),
                         "RMSE": (err ** 2).mean() ** 0.5,
                         "Accuracy_%": 100 - 100 * err.abs().mean() / actual.mean()})
    return pd.DataFrame(rows)

def best_model(m):
    v = evaluate(m, "validation")
    return v[v.model.isin(MODELS)].groupby("model")["Accuracy_%"].mean().idxmax()

if __name__ == "__main__":
    m = load()
    r = evaluate(m)
    print("Chosen on validation:", best_model(m))
    print(r.groupby("model")[["MAE", "RMSE", "Accuracy_%"]].mean().round(1))
    print(r.pivot(index="group", columns="model", values="Accuracy_%").round(1).to_string())
