"""Offline calibration audit. Bands include the left edge and exclude the right,
except the last band includes 1. Wilson intervals are pointwise under independent
games within each cell. Minutes are never pooled; n < 100 flags sparse cells.
"""
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
models = ["gold_plus_proxy", "proxy"]
edges = [0, .05, .15, .25, .40, .60, .75, .85, .95, 1]
bands = [f"{round(100*a)}-{round(100*b)}%" for a, b in zip(edges, edges[1:])]
pred = pd.read_csv(folder / "live_paired_predictions.csv")
meta = pd.read_csv(folder / "matches.csv", usecols=["match_id", "winning_team", "average_rank"]).drop_duplicates()
data = pred.merge(meta, on="match_id", validate="many_to_one", how="left", indicator=True)
if (not data["_merge"].eq("both").all() or data.match_id.isna().any()
        or data.duplicated(["match_id", "minute"]).any()
        or set(data.minute) != {5, 10, 15, 20, 25}
        or not data.winning_team.isin([100, 200]).all()
        or not data.blue_win.eq(data.winning_team.eq(100)).all()
        or not data.game_duration.gt(60 * data.minute).all()):
    raise ValueError("Invalid snapshot key, minute, duration or outcome")
data["rank"] = data.average_rank.str.strip().str.upper().replace("", pd.NA).fillna("MISSING")
long = data.melt(id_vars=["minute", "rank", "blue_win"], value_vars=models,
                 var_name="model", value_name="prediction")
if not long.prediction.between(0, 1).all():
    raise ValueError("Invalid probability")
long["error2"] = (long.prediction - long.blue_win) ** 2
long["band"] = pd.cut(long.prediction, edges[:-1] + [np.nextafter(1., 2.)],
                      labels=bands, right=False)
tables = []
for with_rank in [False, True]:
    for with_band in [False, True]:
        keys = ["minute", "model"]
        if with_rank:
            keys.append("rank")
        if with_band:
            keys.append("band")
        table = long.groupby(keys, observed=True).agg(
            games=("blue_win", "size"), wins=("blue_win", "sum"),
            mean_prediction=("prediction", "mean"), observed=("blue_win", "mean"),
            brier=("error2", "mean")).reset_index()
        if not with_rank:
            table["rank"] = "ALL"
        if not with_band:
            table["band"] = "ALL"
        tables.append(table)
out = pd.concat(tables, ignore_index=True)
z = NormalDist().inv_cdf(.975)
n, p = out.games, out.observed
center = (p + z*z/(2*n)) / (1 + z*z/n)
radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
out["wilson95_low"] = (center - radius).clip(0, 1)
out["wilson95_high"] = (center + radius).clip(0, 1)
out["sparse_n_lt_100"] = n.lt(100)
out.to_csv(folder / "live_calibration_by_rank.csv", index=False)
print(len(data), "snapshots;", data.match_id.nunique(), "games")
print(data.drop_duplicates("match_id")["rank"].value_counts().to_string())
focus = out[out.band.eq("75-85%")]
print(focus[focus["rank"].eq("ALL")].round(4).to_string(index=False))
print(focus[focus.minute.eq(25) & focus.games.ge(100)].round(4).to_string(index=False))
