from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline


folder = Path(__file__).resolve().parent

# Ponecháme rovnaké overené zápasy a časovú hranicu ako pri 10-min modeli.
games = pd.read_csv(
    folder / "matches_10min.csv",
    usecols=["match_id", "game_date"],
).set_index("match_id", verify_integrity=True)

games["game_date"] = pd.to_datetime(games["game_date"], utc=True, errors="raise")
dates = games["game_date"].sort_values()
cutoff = dates.iloc[int(len(dates) * 0.8)]

players = pd.read_csv(
    folder / "processed_summoner_data.csv",
    usecols=["match_id", "participant_id", "team_id", "role", "champion"],
).drop_duplicates()

role = players["role"].astype("string").str.strip().str.upper()
mids = players.loc[
    role.isin(["MID", "MIDDLE"])
    & players["team_id"].isin([100, 200])
    & players["match_id"].isin(games.index)
].dropna(subset=["champion"]).copy()

# Presne jeden mid za každú stranu.
counts = mids.groupby(["match_id", "team_id"]).size().unstack(fill_value=0)
counts = counts.reindex(columns=[100, 200], fill_value=0)
valid_ids = counts.index[counts.eq(1).all(axis=1)]
mids = mids.loc[mids["match_id"].isin(valid_ids)]

# Gold v 10. minúte slúži ako cieľ, ktorý sa model snaží predpovedať.
parts = []
for chunk in pd.read_csv(
    folder / "intervals.csv",
    usecols=["match_id", "minute", "player_id", "total_gold"],
    chunksize=150_000,
):
    keep = chunk["minute"].eq(10) & chunk["match_id"].isin(valid_ids)
    parts.append(chunk.loc[keep])

gold = pd.concat(parts, ignore_index=True).drop_duplicates()
gold["participant_id"] = (gold["player_id"] - 1) % 10 + 1

mids = mids.merge(
    gold[["match_id", "participant_id", "total_gold"]],
    on=["match_id", "participant_id"],
    validate="one_to_one",
).dropna(subset=["total_gold"])

blue = mids.loc[mids["team_id"].eq(100)].set_index("match_id")
red = mids.loc[mids["team_id"].eq(200)].set_index("match_id")

data = blue[["champion", "total_gold"]].join(
    red[["champion", "total_gold"]],
    how="inner",
    lsuffix="_blue",
    rsuffix="_red",
).join(games)

data["gold_diff"] = data["total_gold_blue"] - data["total_gold_red"]

train = data.loc[data["game_date"] < cutoff - pd.Timedelta(days=1)]
test = data.loc[data["game_date"] >= cutoff]

if train.empty or test.empty:
    raise ValueError("Tréning alebo test je prázdny. Skontroluj dátumy a roly.")


def draft_features(blue_champ, red_champ, include_pair):
    if blue_champ == red_champ:
        return {}

    # Jeden spoločný efekt championa: plus pre Blue, mínus pre Red.
    features = {
        f"champ:{blue_champ}": 1,
        f"champ:{red_champ}": -1,
    }

    if include_pair:
        # Ekko vs. Katarina aj Katarina vs. Ekko učia ten istý
        # matchup efekt. Pri výmene strán sa otočí znamienko.
        first, second = sorted([blue_champ, red_champ])
        features[f"pair:{first}|{second}"] = 1 if blue_champ == first else -1

    return features


def draft_rows(frame, include_pair):
    return [
        draft_features(blue_champ, red_champ, include_pair)
        for blue_champ, red_champ in zip(
            frame["champion_blue"], frame["champion_red"]
        )
    ]


print(f"Tréning: {len(train)} hier | Test: {len(test)} hier")
print(f"Test od: {cutoff:%Y-%m-%d %H:%M} UTC")

# Medián tréningových hier je prirodzený konštantný baseline pre MAE.
baseline = pd.Series(train["gold_diff"].median(), index=test.index)
baseline_mae = mean_absolute_error(test["gold_diff"], baseline)
print(f"\nBaseline:              {baseline_mae:.2f} gold MAE")

models = {}
scores = {}

for name, include_pair in [("Championi", False), ("Championi + matchup", True)]:
    model = make_pipeline(
        DictVectorizer(sparse=True),
        Ridge(alpha=20.0, solver="lsqr"),
    )
    model.fit(draft_rows(train, include_pair), train["gold_diff"])
    prediction = model.predict(draft_rows(test, include_pair))
    scores[name] = mean_absolute_error(test["gold_diff"], prediction)
    models[name] = model
    print(f"{name:22} {scores[name]:.2f} gold MAE")

gain = scores["Championi"] - scores["Championi + matchup"]
print(f"Prínos dvojice:        {gain:+.2f} goldu na zápas")

# Ukážka predikcie dostupnej už pri drafte.
blue_champ, red_champ = "Ekko", "Katarina"
same_pair = (
    (train["champion_blue"].eq(blue_champ) & train["champion_red"].eq(red_champ))
    | (train["champion_blue"].eq(red_champ) & train["champion_red"].eq(blue_champ))
)

print(f"\nBlue {blue_champ} vs. Red {red_champ}")
print(f"Tréningové hry tejto dvojice na oboch stranách: {same_pair.sum()}")

for name, include_pair in [("Championi", False), ("Championi + matchup", True)]:
    features = draft_features(blue_champ, red_champ, include_pair)
    estimate = models[name].predict([features])[0]
    print(f"{name:22} odhad gold rozdielu v 10. minúte: {estimate:+.0f}")