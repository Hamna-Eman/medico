"""Data module: load, clean, make features, draw charts."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NAMES = {"N02": "Pain relievers", "J01": "Antibiotics", "A02": "Antacids", "R06": "Antihistamines",
         "R05": "Cough and cold", "R03": "Asthma", "M01": "Anti-inflammatory", "A07": "Anti-diarrhoeal"}
FEATURES = ["lag1", "lag2", "lag3", "lag12", "lag13", "sin", "cos"]

def load():
    """Long table -> one row per month, one column per medicine group."""
    df = pd.read_csv("medicines.csv", parse_dates=["Month"]).drop_duplicates(["Month", "ATC2"])
    return df.pivot(index="Month", columns="ATC2", values="Scripts").asfreq("MS").interpolate()

def make_features(s):
    """Past months divided by the previous year's average, so growth does not confuse the models."""
    base = s.shift(1).rolling(12).mean()          # earlier months only
    t = pd.DataFrame({f"lag{i}": s.shift(i) / base for i in (1, 2, 3, 12, 13)})
    t["sin"] = np.sin(2 * np.pi * s.index.month / 12)
    t["cos"] = np.cos(2 * np.pi * s.index.month / 12)
    return t.assign(target=s / base, base=base, actual=s)

def charts(m):
    figs = []
    season = m.groupby(m.index.month).mean()
    for title, data, kind in [("Monthly prescriptions", m[["N02", "J01", "A02", "R03"]], "line"),
                              ("Total by group", m.sum(), "bar"),
                              ("Average by month (season)", season[["J01", "R05", "R06"]] / season[["J01", "R05", "R06"]].mean(), "line"),
                              ("Spread of monthly demand", m, "box")]:
        fig, ax = plt.subplots(figsize=(9, 4))
        data.plot(kind=kind, ax=ax, title=title)
        fig.tight_layout()
        figs.append(fig)
    return figs

if __name__ == "__main__":
    for i, f in enumerate(charts(load()), 1):
        f.savefig(f"chart{i}.png")
