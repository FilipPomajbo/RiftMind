from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent

players = pd.read_csv(
    folder / "game_players_stats.csv",
    usecols=["game_id", "player_id"],
).dropna().drop_duplicates()

drafts = pd.read_csv(folder / "drafts.csv", usecols=["game_id"])
meta = pd.read_csv(folder / "game_metadata.csv", usecols=["game_id", "date"])

# Počítame aj hráčove hry, ktoré vypadli pri filtrovaní rolí.
games_per_player = players.groupby("player_id")["game_id"].nunique()
appearances = players[players["game_id"].isin(drafts["game_id"])]
counts = appearances["player_id"].map(games_per_player)

print("Hráčske miesta v použitých draftoch:", len(appearances))
for minimum in [2, 5, 10]:
    print(f"Hráč má v datasete aspoň {minimum} hry: "
          f"{(counts >= minimum).mean():.1%} miest")

dates = pd.to_datetime(meta["date"], errors="coerce", utc=True)
valid_dates = dates.between(
    pd.Timestamp("2009-01-01", tz="UTC"),
    pd.Timestamp.now(tz="UTC"),
)
dated_ids = meta.loc[valid_dates, "game_id"]
has_date = drafts["game_id"].isin(dated_ids)

print(f"Drafty s rozumným dátumom: {has_date.sum()} / {len(drafts)}")