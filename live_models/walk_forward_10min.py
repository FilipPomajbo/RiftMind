from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


folder = Path(__file__).resolve().parent

# Overený súbor: jeden riadok na zápas v 10. minúte.
games = pd.read_csv(folder / "matches_10min.csv").set_index(
    "match_id", verify_integrity=True
)
games["game_date"] = pd.to_datetime(games["game_date"], utc=True, errors="raise")
if games["game_date"].isna().any():
    raise ValueError("Niektorým zápasom chýba dátum.")

# Doplníme veže a drakov. Obe hodnoty sa opakujú pri každom hráčovi
# tímu, preto ich za päť hráčov nesčítavame.
players = pd.read_csv(
    folder / "processed_summoner_data.csv",
    usecols=["match_id", "participant_id", "team_id"],
).drop_duplicates()

columns = ["match_id", "player_id", "minute", "team_towers", "team_dragons"]
parts = []
for chunk in pd.read_csv(folder / "intervals.csv", usecols=columns, chunksize=150_000):
    keep = chunk["minute"].eq(10) & chunk["match_id"].isin(games.index)
    parts.append(chunk.loc[keep])

rows = pd.concat(parts, ignore_index=True).drop_duplicates()
rows["participant_id"] = (rows["player_id"] - 1) % 10 + 1
rows = rows.merge(
    players,
    on=["match_id", "participant_id"],
    how="left",
    validate="one_to_one",
)

# Ponecháme tímy, kde sa všetkých päť hráčskych riadkov zhoduje.
rows = rows.dropna(subset=["team_towers", "team_dragons", "team_id"])
teams = rows.groupby(["match_id", "team_id"]).agg(
    players=("participant_id", "size"),
    towers=("team_towers", "first"),
    dragons=("team_dragons", "first"),
    tower_values=("team_towers", "nunique"),
    dragon_values=("team_dragons", "nunique"),
)
valid = (
    teams["players"].eq(5)
    & teams["tower_values"].eq(1)
    & teams["dragon_values"].eq(1)
)
teams = teams.loc[valid, ["towers", "dragons"]]

blue = teams.xs(100, level="team_id")
red = teams.xs(200, level="team_id")
objective_diff = (blue - red).rename(
    columns={"towers": "tower_diff", "dragons": "dragon_diff"}
)

data = games.join(objective_diff)
required = [
    "gold_diff", "cs_diff", "kills_diff", "tower_diff", "dragon_diff", "blue_win",
]
data = data.dropna(subset=required).sort_values("game_date")
print(f"Spoločná vzorka pre všetky modely: {len(data)} / {len(games)} hier")

variants = {
    "Gold": ["gold_diff"],
    "CS + killy": ["cs_diff", "kills_diff"],
    "CS + killy + objekty": ["cs_diff", "kills_diff", "tower_diff", "dragon_diff"],
}

# Hranice podľa času: hry s rovnakým časom zostanú na rovnakej strane.
dates = data["game_date"]
boundaries = [dates.iloc[len(data) * i // 10] for i in range(5, 10)]
boundaries.append(dates.max() + pd.Timedelta(nanoseconds=1))

predictions = []
for block, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1):
    # Deň odstupu zabráni tomu, aby tesne pred hranicou vstúpil do
    # tréningu výsledok zápasu, ktorý vtedy ešte mohol prebiehať.
    train = data.loc[dates < start - pd.Timedelta(days=1)]
    test = data.loc[(dates >= start) & (dates < end)]

    if train["blue_win"].nunique() != 2 or test.empty:
        raise ValueError(f"Blok {block} nemá dostatok hier. Skontroluj dátumy.")

    result = test[["blue_win"]].copy()
    result["blok"] = block
    result["Baseline"] = train["blue_win"].mean()

    for name, features in variants.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(train[features], train["blue_win"])
        result[name] = model.predict_proba(test[features])[:, 1]

    predictions.append(result)
    print(
        f"Blok {block} | test {test['game_date'].min():%Y-%m-%d %H:%M}"
        f" až {test['game_date'].max():%Y-%m-%d %H:%M}"
        f" | tréning {len(train)} | test {len(test)}"
    )

# Každá hodnotená hra má práve jednu predikciu od každého modelu.
out = pd.concat(predictions, verify_integrity=True)
model_names = ["Baseline", *variants]


def score_row(label, frame):
    scores = {
        name: brier_score_loss(frame["blue_win"], frame[name])
        for name in model_names
    }
    return {
        "Blok": label,
        "Hier": len(frame),
        **scores,
        "Prínos objektov": scores["CS + killy"] - scores["CS + killy + objekty"],
        "Rozdiel oproti goldu": scores["CS + killy + objekty"] - scores["Gold"],
    }


summary = [
    score_row(str(block), frame)
    for block, frame in out.groupby("blok")
]
summary.append(score_row("SPOLU", out))

print("\nBrier skóre v 10. minúte — nižšie je lepšie")
print(pd.DataFrame(summary).set_index("Blok").round(5).to_string())