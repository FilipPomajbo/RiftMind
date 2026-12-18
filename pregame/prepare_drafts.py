from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent
players = pd.read_csv(
    folder / "game_players_stats.csv",
    usecols=["game_id", "team_id", "role", "champion", "win"],
)

# Najprv uvidíš, ako dataset označuje jednotlivé roly.
print("Roly v datasete:")
print(players["role"].value_counts(dropna=False))

roles = {
    "top": "top",
    "jungle": "jungle",
    "mid": "mid",
    "middle": "mid",
    "bot": "bot",
    "bottom": "bot",
    "adc": "bot",
    "support": "support",
    "utility": "support",
}

players["side"] = players["team_id"].map({100: "blue", 200: "red"})
players["position"] = players["role"].str.strip().str.lower().map(roles)
players["slot"] = players["side"] + "_" + players["position"]

# Pre prvý model chceme desať obsadených, rôznych pozícií.
games = players.groupby("game_id")
checks = games.agg(
    rows=("game_id", "size"),
    slots=("slot", "nunique"),
    champions=("champion", "count"),
)
valid_ids = checks.index[
    (checks["rows"] == 10)
    & (checks["slots"] == 10)
    & (checks["champions"] == 10)
]
complete = players[players["game_id"].isin(valid_ids)]

drafts = complete.pivot(index="game_id", columns="slot", values="champion")
positions = ["top", "jungle", "mid", "bot", "support"]
columns = [f"{side}_{pos}" for side in ["blue", "red"] for pos in positions]
drafts = drafts.reindex(columns=columns)

# Výsledok musia potvrdiť všetci piati hráči na každej strane.
wins = complete.groupby(["game_id", "side"])["win"].sum(min_count=5).unstack()
wins = wins.reindex(columns=["blue", "red"])
blue_won = (wins["blue"] == 5) & (wins["red"] == 0)
red_won = (wins["blue"] == 0) & (wins["red"] == 5)

drafts = drafts.loc[wins.index[blue_won | red_won]].copy()
drafts["blue_win"] = blue_won.loc[drafts.index].astype(int)

drafts.to_csv(folder / "drafts.csv")
print(f"\nPoužiteľné zápasy: {len(drafts)} z {len(checks)}")
print("\nPrvý draft:")
print(drafts.head(1).T)