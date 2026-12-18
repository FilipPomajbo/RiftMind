from collections import Counter
from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent

players = pd.read_csv(
    folder / "game_players_stats.csv",
    usecols=["game_id", "player_id", "team_id", "role", "champion", "win","gold_earned"],
)
meta = pd.read_csv(
    folder / "game_metadata.csv",
    usecols=["game_id", "date", "game_duration"],
)
draft_ids = pd.read_csv(folder / "drafts.csv", usecols=["game_id"])["game_id"]

meta["start"] = pd.to_datetime(meta["date"], errors="coerce", utc=True)
meta["game_duration"] = pd.to_numeric(meta["game_duration"], errors="coerce")

# Pred výpočtom skontroluj, či dátumy a jednotka trvania dávajú zmysel.
valid_start = meta["start"].between(
    pd.Timestamp("2009-01-01", tz="UTC"),
    pd.Timestamp.now(tz="UTC"),
)
meta = meta.loc[valid_start].copy()
print("Rozsah dátumov:", meta["start"].min(), "až", meta["start"].max())
print("Medián game_duration:", meta["game_duration"].median())

# Predpoklad: date je začiatok zápasu a game_duration je v sekundách.
# Pri typickom zápase čakáme rádovo tisíce sekúnd.
if not 600 <= meta["game_duration"].median() <= 3600:
    raise ValueError("Skontroluj jednotku game_duration pred výpočtom histórie.")

meta = meta.loc[meta["game_duration"] > 0].copy()
meta["end"] = meta["start"] + pd.to_timedelta(meta["game_duration"], unit="s")

players = players.drop_duplicates()
games = players.merge(
    meta[["game_id", "start", "end"]],
    on="game_id",
    validate="many_to_one",
).dropna(subset=["player_id", "champion", "win"])

if games.duplicated(["game_id", "player_id"]).any():
    raise ValueError("V jednom zápase je viac rôznych záznamov rovnakého hráča.")
# Porovnávame iba zápasy s jedným hráčom na danej role za každú stranu.
role_key = ["game_id", "role"]
candidate = games.loc[
    games["role"].isin(["Top", "Jungle", "Mid", "Bot", "Support"])
    & games["team_id"].isin([100, 200])
    & games["gold_earned"].notna()
].copy()

complete = (
    candidate.groupby(role_key)["team_id"].transform("size").eq(2)
    & candidate.groupby(role_key)["team_id"].transform("nunique").eq(2)
)
paired = candidate.loc[complete].copy()

# Pri dvoch hráčoch platí: 2 * vlastný gold - súčet = vlastný - súperov.
pair_gold = paired.groupby(role_key)["gold_earned"].transform("sum")
minutes = (paired["end"] - paired["start"]).dt.total_seconds() / 60
paired["gpm_diff"] = (2 * paired["gold_earned"] - pair_gold) / minutes

games = games.join(paired["gpm_diff"])
# Pri štarte hry čítame históriu. Až pri jej konci do nej zapíšeme výsledok.
starts = games.assign(event_time=games["start"], event="start")
ends = games.assign(event_time=games["end"], event="end")
events = pd.concat([starts, ends], ignore_index=True)
events = events.sort_values(["event_time", "event"])  # Pri zhode: end pred start.

played = Counter()
wins = Counter()
champ_played = Counter()
records = []
target_ids = set(draft_ids)
gpm_sum = Counter()
gpm_count = Counter()


for row in events.itertuples(index=False):
    player = row.player_id
    pick = (player, row.champion)

    if row.event == "end":
        if pd.notna(row.gpm_diff):
            player_role = (player, row.role)
            gpm_sum[player_role] += row.gpm_diff
            gpm_count[player_role] += 1
        played[player] += 1
        wins[player] += int(row.win)
        champ_played[pick] += 1
    elif row.game_id in target_ids:
        records.append({
            "game_id": row.game_id,
            "player_id": player,
            "team_id": row.team_id,
            "role": row.role,
            "champion": row.champion,
            "prior_games": played[player],
            "prior_champ_games": champ_played[pick],
            "prior_winrate": (wins[player] + 5) / (played[player] + 10),
            "prior_role_gpm_diff": (
                gpm_sum[(player, row.role)] / (gpm_count[(player, row.role)] + 5)
            ),
        })

history = pd.DataFrame(records)
if history.empty:
    raise ValueError("Po spojení s metadátami nezostal žiadny cieľový zápas.")

history.to_csv(folder / "player_history.csv", index=False)

known = history["prior_games"] > 0
known_pick = history["prior_champ_games"] > 0
known_per_match = known.groupby(history["game_id"]).sum()

names = pd.read_csv(
    folder / "game_players_stats.csv",
    usecols=["game_id", "player_id", "player_name"],
)

latest_names = (
    names.dropna(subset=["player_name"])
    .merge(meta[["game_id", "end"]], on="game_id", validate="many_to_one")
    .sort_values("end")
    .drop_duplicates("player_id", keep="last")
    .set_index("player_id")["player_name"]
)

profiles = []
for (player_id, role), count in gpm_count.items():
    profiles.append({
        "player_id": player_id,
        "player_name": latest_names.get(player_id, player_id),
        "role": role.lower(),
        "role_games": count,
        "role_form": gpm_sum[(player_id, role)] / (count + 5),
    })

latest_form = pd.DataFrame(profiles)
latest_form.to_csv(folder / "latest_player_form.csv", index=False)
print(f"Exportovaných profilov hráč–rola: {len(latest_form)}")

print(f"\nSpracované drafty: {history['game_id'].nunique()} / {len(target_ids)}")
print(f"Hráčske miesta so skoršou hrou: {known.mean():.1%}")
print(f"Hráčske miesta so skoršou hrou na rovnakom picku: {known_pick.mean():.1%}")
print(f"Priemerný počet známych hráčov na zápas: {known_per_match.mean():.2f}")
print(f"Zápasy bez jediného známeho hráča: {(known_per_match == 0).mean():.1%}")

print("\nHistorický rozdiel v gold/min na rovnakej role:")
print(history["prior_role_gpm_diff"].describe())