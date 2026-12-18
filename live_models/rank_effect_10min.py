from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


folder = Path(__file__).resolve().parent
games = pd.read_csv(folder / "matches_10min.csv")
games["game_date"] = pd.to_datetime(games["game_date"], utc=True, errors="raise")

if games["match_id"].duplicated().any():
    raise ValueError("Niektorý zápas je v súbore viackrát.")

# Hranicu určíme zo všetkých hier rovnako ako v train_10min.py.
# Až potom vyberieme Platinum a Master.
dates = games["game_date"].sort_values()
cutoff = dates.iloc[int(len(dates) * 0.8)]

ranks = ["PLATINUM", "MASTER"]
data = games.loc[games["average_rank"].isin(ranks)].copy()


def make_features(frame):
    features = pd.DataFrame(index=frame.index)
    features["gold_k"] = frame["gold_diff"] / 1000
    features["master"] = frame["average_rank"].eq("MASTER").astype(int)
    features["gold_x_master"] = features["gold_k"] * features["master"]
    return features


train = data.loc[data["game_date"] < cutoff].copy()
test = data.loc[data["game_date"] >= cutoff].copy()
x_train = make_features(train)
x_test = make_features(test)

print(f"10. minúta | Test od {cutoff:%Y-%m-%d %H:%M} UTC")
counts = pd.DataFrame({
    "Tréning": train["average_rank"].value_counts(),
    "Test": test["average_rank"].value_counts(),
}).reindex(ranks).fillna(0).astype(int)
print(counts.to_string())

variants = {
    "Gold": ["gold_k"],
    "Gold + rank": ["gold_k", "master"],
    "Gold × rank": ["gold_k", "master", "gold_x_master"],
}

models = {}
predictions = pd.DataFrame(index=test.index)

for name, columns in variants.items():
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(x_train[columns], train["blue_win"])
    predictions[name] = model.predict_proba(x_test[columns])[:, 1]
    models[name] = model

# Každý model hodnotíme na tých istých zápasoch v rámci daného ranku.
scores = []
for rank in ranks + ["SPOLU"]:
    subset = test if rank == "SPOLU" else test.loc[test["average_rank"].eq(rank)]
    if subset.empty:
        continue

    row = {"Rank": rank, "Hier": len(subset)}
    for name in variants:
        row[name] = brier_score_loss(
            subset["blue_win"], predictions.loc[subset.index, name]
        )

    # Kladná hodnota = interakcia znížila chybu oproti modelu Gold + rank.
    row["Prínos interakcie"] = row["Gold + rank"] - row["Gold × rank"]
    scores.append(row)

print("\nBrier skóre na novších hrách (nižšie je lepšie)")
print(pd.DataFrame(scores).set_index("Rank").round(5).to_string())

# Čo model s interakciou ukáže hráčovi v rovnakých situáciách?
examples = pd.DataFrame([
    {"average_rank": rank, "gold_diff": lead}
    for lead in [-2000, -1000, 0, 1000, 2000]
    for rank in ranks
])

columns = variants["Gold × rank"]
examples["p_blue"] = models["Gold × rank"].predict_proba(
    make_features(examples)[columns]
)[:, 1]

curve = examples.pivot(index="gold_diff", columns="average_rank", values="p_blue")
curve = 100 * curve[ranks]
curve["Master mínus Platinum (p. b.)"] = curve["MASTER"] - curve["PLATINUM"]

print("\nOdhad výhry Blue (%) v 10. minúte podľa modelu s interakciou")
print(curve.round(1).to_string())