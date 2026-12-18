from pathlib import Path

import pandas as pd


CHAMPION = "Ekko"
OPPONENT = "Katarina"
folder = Path(__file__).resolve().parent

# Použijeme zápasy, pri ktorých sme už overili kompletné dáta v 10. minúte.
games = pd.read_csv(
    folder / "matches_10min.csv",
    usecols=["match_id", "blue_win", "average_rank"],
).set_index("match_id", verify_integrity=True)

players = pd.read_csv(
    folder / "processed_summoner_data.csv",
    usecols=["match_id", "participant_id", "team_id", "champion", "role"],
).drop_duplicates()

role = players["role"].astype("string").str.strip().str.upper()
mids = players.loc[
    role.isin(["MID", "MIDDLE"])
    & players["match_id"].isin(games.index)
    & players["team_id"].isin([100, 200])
].dropna(subset=["champion"]).copy()

if mids.empty:
    raise ValueError(f"Nenašli sa midlaneri. Hodnoty role: {players['role'].unique()}")

# Na každej strane musí byť práve jeden midlaner.
counts = mids.groupby(["match_id", "team_id"]).size().unstack(fill_value=0)
counts = counts.reindex(columns=[100, 200], fill_value=0)
valid_ids = counts.index[counts.eq(1).all(axis=1)]
mids = mids.loc[mids["match_id"].isin(valid_ids)]

# Načítame iba hry vybraného championa, ale ponecháme oboch midlanerov.
champion_ids = mids.loc[
    mids["champion"].str.casefold().eq(CHAMPION.casefold()), "match_id"
].unique()
if len(champion_ids) == 0:
    raise ValueError(f"{CHAMPION} nemá v tejto vzorke žiadnu hru na mide.")

mids = mids.loc[mids["match_id"].isin(champion_ids)]
parts = []
for chunk in pd.read_csv(
    folder / "intervals.csv",
    usecols=["match_id", "minute", "player_id", "total_gold"],
    chunksize=150_000,
):
    keep = chunk["minute"].eq(10) & chunk["match_id"].isin(champion_ids)
    parts.append(chunk.loc[keep])

gold = pd.concat(parts, ignore_index=True).drop_duplicates()
gold["participant_id"] = (gold["player_id"] - 1) % 10 + 1

mids = mids.merge(
    gold[["match_id", "participant_id", "total_gold"]],
    on=["match_id", "participant_id"],
    validate="one_to_one",
)

# Otočíme každý zápas do perspektívy Ekka bez ohľadu na Blue/Red.
is_champion = mids["champion"].str.casefold().eq(CHAMPION.casefold())
ours = mids.loc[is_champion, ["match_id", "team_id", "total_gold"]]
enemy = mids.loc[~is_champion, ["match_id", "champion", "total_gold"]]

duels = ours.merge(
    enemy.rename(columns={"champion": "opponent", "total_gold": "enemy_gold"}),
    on="match_id",
    validate="one_to_one",
).join(games, on="match_id")

duels["gold_diff_10"] = duels["total_gold"] - duels["enemy_gold"]
duels["ahead_10"] = duels["gold_diff_10"] > 0
duels["won"] = duels["team_id"].eq(100) == duels["blue_win"].eq(1)

is_opponent = duels["opponent"].str.casefold().eq(OPPONENT.casefold())
groups = {
    f"vs. {OPPONENT}": duels.loc[is_opponent],
    "vs. ostatní midlaneri": duels.loc[~is_opponent],
}

summary = []
for label, group in groups.items():
    if group.empty:
        print(f"{label}: 0 hier")
        continue

    summary.append({
        "Matchup": label,
        "Hier": len(group),
        "Výhry": int(group["won"].sum()),
        "Winrate (%)": round(100 * group["won"].mean(), 1),
        "Medián gold diff @10": round(group["gold_diff_10"].median()),
        "Vpredu @10 (%)": round(100 * group["ahead_10"].mean(), 1),
    })

print(f"\n{CHAMPION} mid | výsledky z pohľadu hráča na {CHAMPION}")
if summary:
    print(pd.DataFrame(summary).set_index("Matchup").to_string())

print(f"\n{CHAMPION} vs. {OPPONENT} | počet hier podľa ranku")
print(duels.loc[is_opponent, "average_rank"].value_counts().to_string())

comparison = duels.copy()
comparison["matchup"] = "Ostatní midlaneri"
comparison.loc[is_opponent, "matchup"] = OPPONENT

comparison["stav_v_10"] = "rovnako"
comparison.loc[comparison["gold_diff_10"] > 0, "stav_v_10"] = "Ekko vpredu"
comparison.loc[comparison["gold_diff_10"] < 0, "stav_v_10"] = "Ekko pozadu"

result = comparison.groupby(["matchup", "stav_v_10"]).agg(
    hry=("won", "size"),
    výhry=("won", "sum"),
    medián_gold_diff=("gold_diff_10", "median"),
    winrate=("won", "mean"),
)
result["winrate"] = (100 * result["winrate"]).round(1)

print("\nAko dopadol zápas podľa Ekkovho gold rozdielu v 10. minúte?")
print(result.to_string())