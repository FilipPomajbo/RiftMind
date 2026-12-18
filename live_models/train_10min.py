from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "matches_10min.csv")
data["game_date"] = pd.to_datetime(data["game_date"], utc=True, errors="raise")

if data["match_id"].duplicated().any():
    raise ValueError("Jeden zápas je v dátach viackrát.")
if data["game_date"].isna().any():
    raise ValueError("Niektorým zápasom chýba dátum.")

# Trénujeme na starších hrách. Najnovších približne 20 % necháme na test.
data = data.sort_values("game_date")
cutoff = data["game_date"].iloc[int(len(data) * 0.8)]
train = data.loc[data["game_date"] < cutoff].copy()
test = data.loc[data["game_date"] >= cutoff].copy()

print(f"Tréning: {len(train)} hier | Test: {len(test)} hier")
print(f"Test od: {cutoff:%Y-%m-%d %H:%M} UTC")
print(f"Blue winrate: tréning {train['blue_win'].mean():.1%}"
      f" | test {test['blue_win'].mean():.1%}")

# Baseline dá každej testovacej hre rovnakú pravdepodobnosť:
# podiel výhier Blue v tréningových hrách.
baseline = pd.Series(train["blue_win"].mean(), index=test.index)
baseline_brier = brier_score_loss(test["blue_win"], baseline)

print("\nBrier skóre na rovnakých testovacích hrách (nižšie je lepšie)")
print(f"Baseline:         {baseline_brier:.5f}")

variants = {
    "Iba gold": ["gold_diff"],
    "Gold + CS + kills": ["gold_diff", "cs_diff", "kills_diff"],
}

models = {}
for name, features in variants.items():
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[features], train["blue_win"])
    probability = model.predict_proba(test[features])[:, 1]
    score = brier_score_loss(test["blue_win"], probability)
    print(f"{name:17} {score:.5f}")
    models[name] = model

# Konkrétne situácie v 10. minúte, vždy z pohľadu Blue.
examples = pd.DataFrame({"gold_diff": [-2000, -1000, 0, 1000, 1350, 2000]})
examples["p_blue"] = models["Iba gold"].predict_proba(examples[["gold_diff"]])[:, 1]

print("\nGold náskok Blue | Odhad výhry Blue v 10. minúte")
for row in examples.itertuples(index=False):
    print(f"{row.gold_diff:+7d}          | {row.p_blue:.1%}")

# Kalibrácia modelu na novších testovacích hrách
name = "Gold + CS + kills"
check = test[["blue_win"]].copy()
check["prediction"] = models[name].predict_proba(test[variants[name]])[:, 1]

# Skupiny 0–10 %, 10–20 %, ..., 90–100 %
check["p_group"] = pd.cut(
    check["prediction"],
    bins=[i / 10 for i in range(11)],
    include_lowest=True,
    labels=[f"{i}–{i + 10} %" for i in range(0, 100, 10)],
)

calibration = check.groupby("p_group", observed=True).agg(
    games=("blue_win", "size"),
    predicted=("prediction", "mean"),
    observed=("blue_win", "mean"),
)

calibration["gap_pp"] = 100 * (calibration["observed"] - calibration["predicted"])
calibration["predicted"] *= 100
calibration["observed"] *= 100
calibration.columns = ["Počet hier", "Odhad (%)", "Výhry Blue (%)", "Rozdiel (p. b.)"]

print("\nKalibrácia v 10. minúte — Gold + CS + kills")
print(calibration.round(1).to_string())