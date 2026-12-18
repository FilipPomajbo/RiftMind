"""Evaluate the existing live models on paired and common-minute cohorts."""
from pathlib import Path
import runpy

import pandas as pd

folder = Path(__file__).resolve().parent
state = runpy.run_path(str(folder / "train_live_curve.py"))
out = state["out"].copy()
minutes = state["minutes"]
gold, proxy, combined = state["variants"]
out = out.rename(columns={gold: "gold", proxy: "proxy", combined: "gold_plus_proxy"})
out["fixed_50"] = 0.5
out = out.drop(columns=["Baseline"])
meta = pd.read_csv(folder / "matches.csv", usecols=["match_id", "game_duration"]).drop_duplicates()
meta = meta.set_index("match_id", verify_integrity=True)
duration = meta["game_duration"].reindex(state["snapshots"]["match_id"])
if not duration.between(1, 86400).all():
    raise ValueError("Check match durations before relying on the one-day training gap.")
out = out.join(meta, on="match_id", validate="many_to_one")
out = out.loc[out["game_duration"] > 60 * out["minute"]].copy()
if out.duplicated(["match_id", "minute"]).any():
    raise ValueError("Duplicate held-out snapshot")
counts = out.groupby("match_id")["minute"].transform("size")
out["common_cohort"] = counts.eq(len(minutes))
rows = []
for cohort, frame in [("available", out), ("all_five", out[out.common_cohort])]:
    for minute, group in frame.groupby("minute"):
        scores = group[["fixed_50", "gold", "proxy", "gold_plus_proxy"]].sub(group.blue_win, axis=0).pow(2).mean()
        rows.append(dict(cohort=cohort, minute=minute, games=len(group), **scores))
summary = pd.DataFrame(rows)
print(summary.round(5).to_string(index=False))
out.to_csv(folder / "live_paired_predictions.csv", index=False)
summary.to_csv(folder / "live_paired_brier.csv", index=False)
