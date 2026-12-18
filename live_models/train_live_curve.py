from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


folder = Path(__file__).resolve().parent
minutes = [5, 10, 15, 20, 25]
live_features = ["cs_diff", "kills_diff", "towers_diff", "dragons_diff"]

# Časové hranice preberieme z rovnakých hier ako v 10-minútovom experimente.
reference = pd.read_csv(folder / "matches_10min.csv", usecols=["game_date"])
dates = pd.to_datetime(reference["game_date"], utc=True).sort_values()
starts = [dates.iloc[len(dates) * i // 10] for i in range(5, 10)]
test_end = dates.max() + pd.Timedelta(nanoseconds=1)

matches = pd.read_csv(
    folder / "matches.csv",
    usecols=["match_id", "queue_id", "winning_team", "game_date", "game_duration"],
).drop_duplicates()

matches = matches.loc[
    matches["queue_id"].eq(420) & matches["winning_team"].isin([100, 200])
].set_index("match_id", verify_integrity=True)
matches["game_date"] = pd.to_datetime(matches["game_date"], utc=True)
matches["blue_win"] = matches["winning_team"].eq(100).astype(int)

players = pd.read_csv(
    folder / "processed_summoner_data.csv",
    usecols=["match_id", "participant_id", "team_id"],
).drop_duplicates()

columns = [
    "match_id", "minute", "player_id", "cs", "jungle_cs", "kills",
    "team_towers", "team_dragons", "total_gold", "team_gold_diff",
]
parts = []
for chunk in pd.read_csv(folder / "intervals.csv", usecols=columns, chunksize=150_000):
    keep = chunk["minute"].isin(minutes) & chunk["match_id"].isin(matches.index)
    parts.append(chunk.loc[keep])

rows = pd.concat(parts, ignore_index=True).drop_duplicates()
rows["participant_id"] = (rows["player_id"] - 1) % 10 + 1

if rows.duplicated(["match_id", "minute", "participant_id"]).any():
    raise ValueError("Jeden hráč má v rovnakej minúte dva rôzne záznamy.")

rows = rows.merge(
    players, on=["match_id", "participant_id"], how="left", validate="many_to_one"
)
rows = rows.dropna(subset=[
    "team_id", "cs", "jungle_cs", "kills", "team_towers",
    "team_dragons", "total_gold", "team_gold_diff",
])
rows["total_cs"] = rows["cs"] + rows["jungle_cs"]

# CS, killy a gold sčítame za hráčov. Veže a draci už sú tímové údaje.
teams = rows.groupby(["match_id", "minute", "team_id"]).agg(
    players=("participant_id", "size"),
    cs=("total_cs", "sum"),
    kills=("kills", "sum"),
    gold=("total_gold", "sum"),
    towers=("team_towers", "first"),
    dragons=("team_dragons", "first"),
    reported_lead=("team_gold_diff", "first"),
    tower_values=("team_towers", "nunique"),
    dragon_values=("team_dragons", "nunique"),
    lead_values=("team_gold_diff", "nunique"),
)
valid = (
    teams["players"].eq(5)
    & teams["tower_values"].eq(1)
    & teams["dragon_values"].eq(1)
    & teams["lead_values"].eq(1)
)
teams = teams.loc[valid]

blue = teams.xs(100, level="team_id")
red = teams.xs(200, level="team_id")
stats = ["cs", "kills", "towers", "dragons", "gold"]
diff = (blue[stats] - red[stats]).add_suffix("_diff").dropna()

gold_ok = (
    diff["gold_diff"].eq(blue["reported_lead"].reindex(diff.index))
    & diff["gold_diff"].eq(-red["reported_lead"].reindex(diff.index))
)
snapshots = diff.loc[gold_ok].reset_index()
snapshots = snapshots.join(matches[["game_date", "blue_win", "game_duration"]], on="match_id")
# A live prediction is meaningful only while the match is still running.
snapshots = snapshots.loc[snapshots["game_duration"] > 60 * snapshots["minute"]].copy()

variants = {
    "Gold": ["gold_diff"],
    "Bez goldu": live_features,
    "Gold + štatistiky": ["gold_diff", *live_features],
}
predictions = []

for minute in minutes:
    sample = snapshots.loc[snapshots["minute"].eq(minute)]

    for start, end in zip(starts, starts[1:] + [test_end]):
        train = sample.loc[sample["game_date"] < start - pd.Timedelta(days=1)]
        test = sample.loc[sample["game_date"].between(start, end, inclusive="left")]

        if test.empty or train["blue_win"].nunique() != 2:
            raise ValueError(f"Nedostatok hier pre minútu {minute}, blok od {start}.")

        result = test[["match_id", "minute", "blue_win", *live_features]].copy()
        result["Baseline"] = train["blue_win"].mean()

        for name, features in variants.items():
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(train[features], train["blue_win"])
            result[name] = model.predict_proba(test[features])[:, 1]

        predictions.append(result)

out = pd.concat(predictions, ignore_index=True)

print("\nVýsledky na časovo neskorších hrách — nižší Brier je lepší")
summary = []
for minute, group in out.groupby("minute"):
    row = {"Minúta": minute, "Test hier": len(group)}
    for name in ["Baseline", *variants]:
        row[name] = brier_score_loss(group["blue_win"], group[name])
    summary.append(row)

print(pd.DataFrame(summary).set_index("Minúta").round(5).to_string())

# Jeden náhodný testovací zápas, ktorý trval aspoň do 25. minúty.
# Vyberáme bez ohľadu na víťaza či predikovanú pravdepodobnosť.
counts = out.groupby("match_id")["minute"].nunique()
eligible = counts[counts.eq(len(minutes))]
if not eligible.empty:
    match_id = eligible.sample(n=1, random_state=42).index[0]
    replay = out.loc[out["match_id"].eq(match_id)].sort_values("minute").copy()
    replay["Blue (%)"] = (100 * replay["Bez goldu"]).round(1)

    print(f"\nPriebeh zápasu {match_id} | rozdiely sú Blue mínus Red")
    print(replay[["minute", *live_features, "Blue (%)"]].to_string(index=False))
    print("Skutočný víťaz:", "Blue" if replay["blue_win"].iloc[0] else "Red")


late = out.loc[out["minute"].eq(25), ["Bez goldu", "blue_win"]].copy()

# Na krajoch použijeme jemnejšie pásma, aby sme vedeli čítať aj odhady ako 3,3 %.
edges = [0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.90, 0.95, 1.0]
late["pásmo"] = pd.cut(late["Bez goldu"], bins=edges, include_lowest=True)

cal = late.groupby("pásmo", observed=True).agg(
    hry=("blue_win", "size"),
    výhry_blue=("blue_win", "sum"),
    odhad_pct=("Bez goldu", "mean"),
    skutočnosť_pct=("blue_win", "mean"),
)
cal[["odhad_pct", "skutočnosť_pct"]] *= 100
cal["rozdiel_pb"] = cal["skutočnosť_pct"] - cal["odhad_pct"]

print("\nKalibrácia modelu bez goldu v 25. minúte")
print(cal.round(1).to_string())

match_id = "EUW1_7706101711"
comparison = out.loc[
    out["match_id"].eq(match_id),
    ["minute", "Bez goldu", "Gold", "Gold + štatistiky"],
].copy()

gold_state = snapshots.loc[
    snapshots["match_id"].eq(match_id), ["minute", "gold_diff"]
]
comparison = comparison.merge(gold_state, on="minute", validate="one_to_one")
comparison = comparison.sort_values("minute")

model_cols = ["Bez goldu", "Gold", "Gold + štatistiky"]
comparison[model_cols] *= 100
comparison["Posun (p. b.)"] = comparison["Gold + štatistiky"] - comparison["Bez goldu"]

print(f"\n{match_id} | gold Blue mínus Red | odhady výhry Blue v %")
print(comparison[["minute", "gold_diff", *model_cols, "Posun (p. b.)"]]
      .round(1).to_string(index=False))

tower_check = snapshots.loc[
    snapshots["minute"].eq(25), ["towers_diff", "gold_diff", "blue_win"]
].copy()

tower_summary = tower_check.groupby("towers_diff").agg(
    hry=("blue_win", "size"),
    median_gold_blue=("gold_diff", "median"),
    winrate_blue=("blue_win", "mean"),
)
tower_summary["winrate_blue"] = (100 * tower_summary["winrate_blue"]).round(1)

print("\nVeže v 25. minúte | všetky rozdiely z pohľadu Blue")
print(tower_summary.to_string())