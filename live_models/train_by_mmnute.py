from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


folder = Path(__file__).resolve().parent
minutes = [5, 10, 15, 20, 25]

# Rovnaká časová hranica ako v train_10min.py.
reference = pd.read_csv(folder / "matches_10min.csv", usecols=["game_date"])
dates = pd.to_datetime(reference["game_date"], utc=True).sort_values()
cutoff = dates.iloc[int(len(dates) * 0.8)]

matches = pd.read_csv(
    folder / "matches.csv",
    usecols=["match_id", "queue_id", "winning_team", "game_date"],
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

cols = ["match_id", "minute", "player_id", "total_gold", "team_gold_diff"]
parts = []
for chunk in pd.read_csv(folder / "intervals.csv", usecols=cols, chunksize=150_000):
    keep = chunk["minute"].isin(minutes) & chunk["match_id"].isin(matches.index)
    parts.append(chunk.loc[keep])

rows = pd.concat(parts, ignore_index=True).drop_duplicates()
rows["participant_id"] = (rows["player_id"] - 1) % 10 + 1

key = ["match_id", "minute", "participant_id"]
if rows.duplicated(key).any():
    raise ValueError("Hráč má v jednej minúte viac rôznych záznamov.")

rows = rows.merge(players, on=["match_id", "participant_id"],
                  how="left", validate="many_to_one")
rows = rows.dropna(subset=["total_gold", "team_gold_diff"])
rows = rows.loc[rows["team_id"].isin([100, 200])]

# Za každý tím spočítame gold a overíme, že všetkých päť hráčov
# má v datasete rovnaký tímový náskok.
teams = rows.groupby(["match_id", "minute", "team_id"]).agg(
    players=("participant_id", "size"),
    gold=("total_gold", "sum"),
    lead_min=("team_gold_diff", "min"),
    lead_max=("team_gold_diff", "max"),
)
teams = teams.loc[teams["players"].eq(5) & teams["lead_min"].eq(teams["lead_max"])]

blue = teams.xs(100, level="team_id")
red = teams.xs(200, level="team_id")
snapshots = blue.join(red, how="inner", lsuffix="_blue", rsuffix="_red")
snapshots["gold_diff"] = snapshots["gold_blue"] - snapshots["gold_red"]

valid = (
    snapshots["gold_diff"].eq(snapshots["lead_min_blue"])
    & snapshots["gold_diff"].eq(-snapshots["lead_min_red"])
)
snapshots = snapshots.loc[valid, ["gold_diff"]].reset_index()
snapshots = snapshots.join(matches[["game_date", "blue_win"]], on="match_id")

# V každej minúte trénujeme len na hrách, ktoré do tej minúty došli.
examples = pd.DataFrame({"gold_diff": [0, 1000, 2000]})
results = []

for minute in minutes:
    sample = snapshots.loc[snapshots["minute"].eq(minute)]
    train = sample.loc[sample["game_date"] < cutoff]
    test = sample.loc[sample["game_date"] >= cutoff]

    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[["gold_diff"]], train["blue_win"])

    prediction = model.predict_proba(test[["gold_diff"]])[:, 1]
    baseline = pd.Series(train["blue_win"].mean(), index=test.index)
    p_zero, p_1000, p_2000 = model.predict_proba(examples)[:, 1]

    results.append({
        "Minúta": minute,
        "Tréning": len(train),
        "Test": len(test),
        "Brier baseline": round(brier_score_loss(test["blue_win"], baseline), 5),
        "Brier gold": round(brier_score_loss(test["blue_win"], prediction), 5),
        "Blue pri 0": f"{p_zero:.1%}",
        "Blue pri +1000": f"{p_1000:.1%}",
        "Blue pri +2000": f"{p_2000:.1%}",
    })

print(f"\nTest od {cutoff:%Y-%m-%d %H:%M} UTC")
print(pd.DataFrame(results).to_string(index=False))

print("\nAko často Blue vyhral pri podobnom náskoku na testovacích hrách?")
print("Minúta | Gold náskok  | Počet hier | Výhry Blue")

test_games = snapshots.loc[snapshots["game_date"] >= cutoff]

for minute in minutes:
    sample = test_games.loc[test_games["minute"].eq(minute)]

    for low, high in [(750, 1250), (1750, 2250)]:
        nearby = sample.loc[sample["gold_diff"].between(low, high)]
        winrate = f"{nearby['blue_win'].mean():.1%}" if len(nearby) else "—"
        print(f"{minute:>6} | {low:>4} až {high:<4} | {len(nearby):>10} | {winrate}")

from math import sqrt

games = pd.read_csv(folder / "matches_10min.csv")
games["game_date"] = pd.to_datetime(games["game_date"], utc=True)

sample = games.loc[
    games["game_date"].ge(cutoff)
    & games["average_rank"].isin(["DIAMOND", "MASTER"])
    & games["gold_diff"].abs().between(750, 1250)
].copy()

# Blue viedol a vyhral, alebo Red viedol a vyhral.
sample["leader_won"] = (
    (sample["gold_diff"] > 0) == (sample["blue_win"] == 1)
)

print("\n10. minúta | náskok 750 až 1 250 goldov | testovacie hry")
print("Rank    | Hier | Priem. náskok | Výhry lídra | 95 % interval")

for rank in ["DIAMOND", "MASTER"]:
    group = sample.loc[sample["average_rank"].eq(rank)]
    n = len(group)
    if n == 0:
        print(f"{rank:7} |    0 | —")
        continue

    p = group["leader_won"].mean()
    mean_lead = group["gold_diff"].abs().mean()

    # Wilsonov 95 % interval pre podiel výhier.
    z = 1.96
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom

    print(f"{rank:7} | {n:4} | {mean_lead:13.0f} | {p:10.1%} | "
          f"{center - margin:.1%} až {center + margin:.1%}")

from math import sqrt

games = pd.read_csv(folder / "matches_10min.csv")
sample = games.loc[
    games["average_rank"].isin(["PLATINUM", "MASTER"])
    & games["gold_diff"].abs().between(750, 1250)
].copy()

sample["lead"] = sample["gold_diff"].abs()
sample["leader_won"] = (sample["gold_diff"] > 0) == (sample["blue_win"] == 1)


def wilson(wins, n):
    p = wins / n
    z = 1.96
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - margin, center + margin


rates = {}
print("\n10. minúta | náskok 750 až 1 250 goldov | všetky dostupné hry")
print("Rank     | Výhry / hry | Priem. náskok | Winrate | 95 % interval")

for rank in ["PLATINUM", "MASTER"]:
    group = sample.loc[sample["average_rank"].eq(rank)]
    n = len(group)
    if n == 0:
        print(f"{rank:8} | 0 hier")
        continue

    wins = int(group["leader_won"].sum())
    p = wins / n
    low, high = wilson(wins, n)
    rates[rank] = (p, low, high)

    print(f"{rank:8} | {wins:4} / {n:<4} | {group['lead'].mean():13.0f} | "
          f"{p:6.1%} | {low:.1%} až {high:.1%}")

if len(rates) == 2:
    master, m_low, m_high = rates["MASTER"]
    plat, p_low, p_high = rates["PLATINUM"]
    diff = master - plat

    # Newcombov interval pre rozdiel dvoch nezávislých podielov.
    low = diff - sqrt((master - m_low)**2 + (p_high - plat)**2)
    high = diff + sqrt((m_high - master)**2 + (plat - p_low)**2)

    print(f"\nMaster mínus Platinum: {100 * diff:+.1f} p. b.")
    print(f"Približný 95 % interval: {100 * low:+.1f} až {100 * high:+.1f} p. b.")