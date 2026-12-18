from pathlib import Path

import pandas as pd


folder = Path(__file__).resolve().parent

# Výsledok zápasu a rank.
matches = pd.read_csv(
    folder / "matches.csv",
    usecols=["match_id", "queue_id", "winning_team", "average_rank", "game_date"],
).drop_duplicates()

matches = matches.loc[
    matches["queue_id"].eq(420) & matches["winning_team"].isin([100, 200])
].set_index("match_id", verify_integrity=True)

# Tím každého hráča. participant_id je číslo od 1 do 10 v rámci zápasu.
players = pd.read_csv(
    folder / "processed_summoner_data.csv",
    usecols=["match_id", "participant_id", "team_id"],
).drop_duplicates()

# Veľký CSV súbor čítame po častiach a ponecháme len 10. minútu.
columns = [
    "match_id", "minute", "player_id", "total_gold",
    "team_gold_diff", "cs", "jungle_cs", "kills",
]

parts = []
for chunk in pd.read_csv(folder / "intervals.csv", usecols=columns, chunksize=150_000):
    keep = chunk["minute"].eq(10) & chunk["match_id"].isin(matches.index)
    parts.append(chunk.loc[keep])

frames = pd.concat(parts, ignore_index=True).drop_duplicates()

# Oprava pôvodnej chyby: napr. player_id 11 patrí hráčovi 1 v jeho zápase.
frames["participant_id"] = (frames["player_id"] - 1) % 10 + 1

rows = frames.merge(
    players,
    on=["match_id", "participant_id"],
    how="left",
    validate="one_to_one",
)

print(f"SoloQ zápasy s výsledkom: {len(matches)}")
print(f"Zápasy s dátami v 10. minúte: {rows['match_id'].nunique()}")
print(f"Hráči s priradeným tímom: {rows['team_id'].notna().sum()} / {len(rows)}")

# Každý tím musí mať päť hráčov s kompletnými údajmi.
rows = rows.dropna(subset=["team_id", "total_gold", "team_gold_diff", "cs", "jungle_cs", "kills"])
rows = rows.loc[rows["team_id"].isin([100, 200])].copy()

counts = rows.groupby(["match_id", "team_id"]).size().unstack(fill_value=0)
counts = counts.reindex(columns=[100, 200], fill_value=0)
complete = counts.index[counts.eq(5).all(axis=1)]
rows = rows.loc[rows["match_id"].isin(complete)].copy()

if rows.empty:
    raise ValueError("V 10. minúte nezostal žiadny kompletný zápas 5v5.")

# Spočítame tímové štatistiky a vypočítame rozdiel Blue mínus Red.
rows["total_cs"] = rows["cs"] + rows["jungle_cs"]
teams = rows.groupby(["match_id", "team_id"])[["total_gold", "total_cs", "kills"]].sum()

blue = teams.xs(100, level="team_id")
red = teams.xs(200, level="team_id")
data = (blue - red).rename(columns={
    "total_gold": "gold_diff",
    "total_cs": "cs_diff",
    "kills": "kills_diff",
})

# Overíme gold náskok proti údaju uloženému v datasete.
# Každý tím vidí náskok zo svojej perspektívy, preto má Red opačné znamienko.
expected = rows["match_id"].map(data["gold_diff"]) * rows["team_id"].map({100: 1, 200: -1})
bad_ids = rows.loc[rows["team_gold_diff"].ne(expected), "match_id"].unique()
data = data.drop(index=bad_ids)

print(f"Kompletné zápasy 5v5: {len(complete)}")
print(f"Vyradené pre nezhodu goldu: {len(bad_ids)}")
print(f"Použité zápasy: {len(data)}")

if data.empty:
    raise ValueError("Žiadny zápas neprešiel kontrolou goldu.")

data = data.join(matches[["average_rank", "game_date", "winning_team"]])
data["blue_win"] = data.pop("winning_team").eq(100).astype(int)
data.to_csv(folder / "matches_10min.csv")

# Ako často Blue vyhral pri rôznych veľkostiach náskoku v 10. minúte?
edges = [float("-inf"), -2000, -1000, -500, 500, 1000, 2000, float("inf")]
bands = pd.cut(data["gold_diff"], bins=edges, right=False)
table = data.groupby(bands, observed=False)["blue_win"].agg(["size", "sum", "mean"])
table.columns = ["Zápasy", "Výhry Blue", "Winrate Blue (%)"]
table["Winrate Blue (%)"] = (100 * table["Winrate Blue (%)"]).round(1)

print()
print(table.to_string(na_rep="--"))