"""Import posledného dostupného EUNE Ranked Solo/Duo draftu."""
import csv
import json
import os
from getpass import getpass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

BASE = "https://europe.api.riotgames.com"
ROLES = {"TOP": "top", "JUNGLE": "jungle", "MIDDLE": "mid",
         "BOTTOM": "bot", "UTILITY": "support"}


def get(path, key):
    req = Request(BASE + path, headers={"X-Riot-Token": key})
    try:
        with urlopen(req, timeout=20) as response:
            return json.load(response)
    except HTTPError as exc:
        print("Endpoint:", path.split("/by-puuid/")[0])
        print("Odpoveď Riotu:", exc.read().decode("utf-8", errors="replace"))
        hints = {401: "Skontroluj API kľúč.", 403: "Skontroluj platnosť API kľúča.",
                 404: "Skontroluj Riot ID vrátane tagu.",
                 429: "Skús znova po " + exc.headers.get("Retry-After", "120") + " s."}
        raise SystemExit(f"Riot HTTP {exc.code}. {hints.get(exc.code, 'Skús neskôr.')}") from None
    except (URLError, TimeoutError) as exc:
        raise SystemExit(f"Spojenie s Riot API zlyhalo: {exc}") from None


def main():
    key = (os.getenv("RIOT_API_KEY") or getpass("Riot API kľúč: ")).strip()
    name, sep, tag = input("Tvoje Riot ID (meno#tag): ").strip().rpartition("#")
    if not (key and name.strip() and sep and tag.strip()):
        raise SystemExit("Vyplň kľúč a celé Riot ID.")
    account = get("/riot/account/v1/accounts/by-riot-id/" +
                  quote(name.strip(), safe="") + "/" + quote(tag.strip(), safe=""), key)
    puuid = account["puuid"]
    root = "/lol/match/v5/matches"
    start = 0
    while True:
        ids = get(f"{root}/by-puuid/{puuid}/ids?queue=420&start={start}&count=100", key)
        match_id = next((i for i in ids if i.startswith("EUN1_")), None)
        if match_id:
            break
        if len(ids) < 100:
            raise SystemExit("V dostupnej histórii nie je EUNE Ranked Solo/Duo zápas.")
        start += len(ids)

    info = get(f"{root}/{match_id}", key)["info"]
    picks = {}
    my_side = None
    for p in info["participants"]:
        side = {100: "blue", 200: "red"}[p["teamId"]]
        role = ROLES.get(p.get("teamPosition"))
        champ = p["championName"]
        if p["puuid"] == puuid:
            my_side = side
        if role is None or (side, role) in picks:
            raise SystemExit(f"{match_id}: nejednoznačná rola pre {champ}. Draft vyžaduje ručnú kontrolu.")
        picks[side, role] = champ

    if len(picks) != 10 or my_side is None:
        raise SystemExit("Neúplný draft alebo chýbajúci hráč.")
    print(f"\n{match_id} | Tvoj tím: {my_side.upper()}")
    print(f"{'Rola':10} {'Blue':18} Red")
    row = {"game_id": match_id, "my_side": my_side}
    for role in ROLES.values():
        print(f"{role:10} {picks['blue', role]:18} {picks['red', role]}")
        for side in ("blue", "red"):
            row[f"{side}_{role}"] = picks[side, role]

    output = Path(__file__).with_name(f"{match_id}_draft.csv")
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"Uložené: {output.name}")


if __name__ == "__main__":
    main()
