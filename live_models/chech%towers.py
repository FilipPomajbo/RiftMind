from getpass import getpass

import requests


match_id = "EUW1_7706101711"
csv_diff = {5: 0, 10: 0, 15: 0, 20: 3, 25: 5}

url = f"https://europe.api.riotgames.com/lol/match/v5/matches/{match_id}/timeline"
key = getpass("Riot API kľúč (skrytý vstup): ").strip()
response = requests.get(url, headers={"X-Riot-Token": key}, timeout=30)

if response.status_code != 200:
    raise SystemExit(f"Riot HTTP {response.status_code}: {response.text[:250]}")

timeline = response.json()
towers = [
    event
    for frame in timeline["info"]["frames"]
    for event in frame["events"]
    if event["type"] == "BUILDING_KILL"
    and event.get("buildingType") == "TOWER_BUILDING"
]

print("Minúta | Padnuté Blue | Padnuté Red | Blue − Red | CSV")
for minute, stored in csv_diff.items():
    cutoff_ms = minute * 60_000
    fallen = [e for e in towers if e["timestamp"] <= cutoff_ms]
    blue_lost = sum(e["teamId"] == 100 for e in fallen)
    red_lost = sum(e["teamId"] == 200 for e in fallen)
    print(f"{minute:6} | {blue_lost:12} | {red_lost:11} | "
          f"{blue_lost - red_lost:10} | {stored:3}")