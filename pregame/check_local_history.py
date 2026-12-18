from pathlib import Path

import pandas as pd


folder = Path(__file__).resolve().parent
target_id = "NA1_5488537917"

pilot = pd.read_csv(folder / "gold_history_pilot.csv")
target = pilot.loc[
    pilot["game_id"].eq(target_id) & pilot["champion"].isin(["Warwick", "Ezreal"]),
    ["player_id", "champion", "start"],
].rename(columns={"start": "target_start"})

players = pd.read_csv(
    folder / "game_players_stats.csv",
    usecols=["game_id", "player_id", "champion", "role", "kills", "deaths", "assists"],
).drop_duplicates()

meta = pd.read_csv(
    folder / "game_metadata.csv",
    usecols=["game_id", "date", "game_duration", "tournament"],
).drop_duplicates()

meta["start"] = pd.to_datetime(meta["date"], errors="coerce", utc=True)
meta["game_duration"] = pd.to_numeric(meta["game_duration"], errors="coerce")
meta = meta.loc[
    meta["start"].ge(pd.Timestamp("2009-01-01", tz="UTC"))
    & meta["game_duration"].gt(0)
].copy()
meta["end"] = meta["start"] + pd.to_timedelta(meta["game_duration"], unit="s")

prior = players.merge(target, on=["player_id", "champion"], validate="many_to_one")
prior = prior.merge(meta, on="game_id", validate="many_to_one")
prior["target_start"] = pd.to_datetime(prior["target_start"], utc=True)

# Obe strany porovnania používajú časy z rovnakého lokálneho zdroja.
prior = prior.loc[
    prior["game_id"].ne(target_id) & prior["end"].lt(prior["target_start"])
].sort_values(["champion", "start"])

print(prior[
    ["champion", "game_id", "start", "tournament", "role", "kills", "deaths", "assists"]
].to_string(index=False))