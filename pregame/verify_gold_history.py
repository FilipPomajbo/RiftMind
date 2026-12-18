from getpass import getpass
from pathlib import Path
import time
import os 
import pandas as pd
import requests


folder = Path(__file__).resolve().parent
pilot = pd.read_csv(folder / "gold_history_pilot.csv")
pilot["start"] = pd.to_datetime(pilot["start"], utc=True)

# Na prvý test vezmeme najnovší zápas z pilotu.
game_id = pilot.loc[pilot["start"].idxmax(), "game_id"]
target = pilot.loc[pilot["game_id"].eq(game_id)].copy()
import os
APIKEY = os.environ['RIOT_API_KEY']
session = requests.Session()
session.headers["X-Riot-Token"] = APIKEY.strip()
base = "https://americas.api.riotgames.com/lol/match/v5/matches"


def riot_get(path, params=None):
    for attempt in range(3):
        response = session.get(f"{base}/{path}", params=params, timeout=30)

        if response.status_code == 429 and attempt < 2:
            wait = int(response.headers.get("Retry-After", "120"))
            print(f"Limit požiadaviek. Čakám {wait} s.")
            time.sleep(wait + 1)
            continue

        if response.status_code == 404:
            return None
        if not response.ok:
            raise SystemExit(f"Riot HTTP {response.status_code}: {response.text[:200]}")
        return response.json()


match = riot_get(game_id)
if match is None:
    raise SystemExit(f"Riot nevrátil detail cieľového zápasu {game_id} (404).")

info = match["info"]
if info["queueId"] != 420:
    raise SystemExit(f"{game_id} má queueId={info['queueId']}. Očakávali sme 420.")

start_ms = info["gameStartTimestamp"]
api_start = pd.to_datetime(start_ms, unit="ms", utc=True)
print(f"\nZápas:     {game_id}")
print(f"Štart CSV: {target['start'].iloc[0]}")
print(f"Štart API: {api_start}")

# Lokálne player_id môže mať inú podobu než PUUID v odpovedi API.
# V rámci jedného draftu preto párujeme podľa tímu a championa
# a výslovne kontrolujeme, že párovanie je jednoznačné.
roster = pd.DataFrame(info["participants"])[["teamId", "championName", "puuid"]]
roster = roster.rename(columns={"teamId": "team_id", "championName": "api_champion"})

target["champ_key"] = target["champion"].str.casefold()
roster["champ_key"] = roster["api_champion"].str.casefold()
mapped = target.merge(
    roster,
    on=["team_id", "champ_key"],
    how="left",
    validate="one_to_one",
)

valid_ids = mapped["puuid"].fillna("").str.strip()
if len(mapped) != 10 or valid_ids.eq("").any() or valid_ids.nunique() != 10:
    print(mapped[["team_id", "champion", "api_champion"]].to_string(index=False))
    raise SystemExit("Nepodarilo sa jednoznačne spárovať všetkých 10 hráčov.")

print("Spárovaní hráči: 10 / 10\n")

details = {}
results = []

for row in mapped.itertuples(index=False):
    # endTime je v sekundách. Skutočný koniec hry následne
    # skontrolujeme v detaile s presnosťou na milisekundy.
    ids = riot_get(
        f"by-puuid/{row.puuid}/ids",
        params={"queue": 420, "endTime": start_ms // 1000, "count": 3},
    )

    result = {
        "rola": row.role,
        "pick": row.champion,
        "staršia_hra": "—",
        "starší_pick": "—",
        "K/D/A": "—",
        "stav": "bez overenej hry",
    }

    for prior_id in ids or []:
        if prior_id == game_id:
            continue
        if prior_id not in details:
            details[prior_id] = riot_get(prior_id)

        prior = details[prior_id]
        if prior is None:
            continue

        previous = prior["info"]
        end_ms = previous.get("gameEndTimestamp")
        if previous["queueId"] != 420 or end_ms is None or end_ms >= start_ms:
            continue

        player = next(
            (p for p in previous["participants"] if p["puuid"] == row.puuid),
            None,
        )
        if player is None:
            continue

        result.update({
            "staršia_hra": prior_id,
            "starší_pick": player["championName"],
            "K/D/A": f"{player['kills']}/{player['deaths']}/{player['assists']}",
            "stav": "OK",
        })
        break

    results.append(result)

report = pd.DataFrame(results)
print(report.to_string(index=False))
print(f"\nHráči s overenou staršou SoloQ hrou: {report['stav'].eq('OK').sum()} / 10")

game_starts = (
    pilot[["game_id", "start"]]
    .drop_duplicates()
    .sort_values("start")
    .reset_index(drop=True)
)

positions = sorted({round(i * (len(game_starts) - 1) / 4) for i in range(5)})

print("\nKontrola času v pilote | posun = API mínus CSV")
for pos in positions:
    sample = game_starts.iloc[pos]
    sample_id = sample["game_id"]
    detail = match if sample_id == game_id else riot_get(sample_id)

    if detail is None:
        print(f"{sample_id} | detail nedostupný")
        continue

    api_time = pd.to_datetime(
        detail["info"]["gameStartTimestamp"], unit="ms", utc=True
    )
    offset = api_time - sample["start"]
    print(f"{sample_id} | CSV {sample['start']} | posun {offset}")

game_starts = (
    pilot[["game_id", "start"]]
    .drop_duplicates()
    .sort_values("start")
    .reset_index(drop=True)
)

positions = sorted({round(i * (len(game_starts) - 1) / 4) for i in range(5)})

print("\nKontrola času v pilote | posun = API mínus CSV")
for pos in positions:
    sample = game_starts.iloc[pos]
    sample_id = sample["game_id"]
    detail = match if sample_id == game_id else riot_get(sample_id)

    if detail is None:
        print(f"{sample_id} | detail nedostupný")
        continue

    api_time = pd.to_datetime(
        detail["info"]["gameStartTimestamp"], unit="ms", utc=True
    )
    offset = api_time - sample["start"]
    print(f"{sample_id} | CSV {sample['start']} | posun {offset}")


role_codes = {
    "Top": "TOP",
    "Jungle": "JUNGLE",
    "Mid": "MIDDLE",
    "Bot": "BOTTOM",
    "Support": "UTILITY",
}

# Ak viacerí hráči hrali ten istý zápas, jeho detail stiahneme iba raz.
details = {}
profiles = []

for row in mapped.itertuples(index=False):
    side = "Blue" if row.team_id == 100 else "Red"
    print(f"Načítavam {side} {row.role} · {row.champion}", flush=True)

    verified = []
    seen = set()
    offset = 0
    page_size = 20

    while len(verified) < 20:
        ids = riot_get(
            f"by-puuid/{row.puuid}/ids",
            params={
                "queue": 420,
                "endTime": start_ms // 1000,
                "start": offset,
                "count": page_size,
            },
        )

        if not ids:
            break
        offset += len(ids)

        for prior_id in ids:
            if prior_id == game_id or prior_id in seen:
                continue
            seen.add(prior_id)

            if prior_id not in details:
                details[prior_id] = riot_get(prior_id)

            match_detail = details[prior_id]
            if match_detail is None:
                continue

            previous = match_detail["info"]
            ended = previous.get("gameEndTimestamp")
            if previous.get("queueId") != 420 or ended is None or ended >= start_ms:
                continue

            player = next(
                (p for p in previous["participants"] if p["puuid"] == row.puuid),
                None,
            )
            if player is None:
                continue

            verified.append(player)
            if len(verified) == 20:
                break

        if len(ids) < page_size:
            break

    same_role = [
        p for p in verified
        if p.get("teamPosition") == role_codes[row.role]
    ]
    same_pick = [
        p for p in verified
        if p["championName"].casefold() == row.champion.casefold()
    ]
    same_pick_role = [
        p for p in same_pick
        if p.get("teamPosition") == role_codes[row.role]
    ]

    profile = {
        "strana": side,
        "rola": row.role,
        "pick": row.champion,
        "overené_hry": len(verified),
        "na_role": len(same_role),
        "na_picku": len(same_pick),
        "pick_na_role": len(same_pick_role),
    }

    # Priemery počítame na dnešnom championovi a dnešnej role.
    # Ak taká hra chýba, výsledok ostane prázdny.
    for stat in ["kills", "deaths", "assists"]:
        profile[stat] = (
            round(sum(p[stat] for p in same_pick_role) / len(same_pick_role), 1)
            if same_pick_role else None
        )

    profiles.append(profile)

report = pd.DataFrame(profiles)
print(f"\nPredzápasové profily | {game_id}")
print(report.to_string(index=False, na_rep="—"))

output = folder / f"history_profiles_{game_id}.csv"
report.to_csv(output, index=False)
print(f"\nUložené do: {output}")
local = mapped[["team_id", "role", "champion", "local_prior_pick_games"]].copy()
local["strana"] = local["team_id"].map({100: "Blue", 200: "Red"})
local = local.rename(columns={"role": "rola", "champion": "pick"})

check = report.merge(
    local[["strana", "rola", "pick", "local_prior_pick_games"]],
    on=["strana", "rola", "pick"],
    validate="one_to_one",
)

# Lokálny počet aj API stĺpec „na_picku“ zahŕňajú všetky roly.
local_known = check["local_prior_pick_games"].gt(0)
api_known = check["na_picku"].gt(0)

print(f"\nHistória na dnešnom championovi | {game_id}")
print(f"Lokálne CSV: {local_known.sum()} / {len(check)} hráčov")
print(f"Posledných najviac 20 overených SoloQ hier: {api_known.sum()} / {len(check)}")
print(f"Hráči, ktorým prvú známu hru na picku doplnilo API: "
      f"{(~local_known & api_known).sum()}")
print(check[["strana", "rola", "pick", "local_prior_pick_games",
             "overené_hry", "na_picku"]].to_string(index=False))
