"""Repesafa#EUNE: predzápasová forma na mide pre EUN1_4034172822."""
import csv
import json
import os
import re
import sys
import time
from getpass import getpass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "riot_cache"
TARGET = "EUN1_4034172822"
START_MS = 1795977350161
PLAYER = "eCEB9IQFWs6g0YWzy6-gkDUhjmRxLqlZRta6nrkgB-uDGCLYu6gE8hI5XMTU3KpTkswFjMBo15aEyg"
BASE = "https://europe.api.riotgames.com/lol/match/v5/matches/"
KEY = None


def load(name, path, valid):
    global KEY
    file = CACHE / name
    if file.exists():
        data = json.loads(file.read_text(encoding="utf-8-sig"))
        if not valid(data):
            raise ValueError(f"Skontroluj obsah {file}")
        return data
    if KEY is None:
        KEY = os.getenv("RIOT_API_KEY") or getpass("Riot API kľúč (skrytý vstup): ")
    req = Request(BASE + path, headers={
        "X-Riot-Token": KEY.strip(), "User-Agent": "RiftMind/0.1 (LoL match analytics)",
        "Accept": "application/json",
    })
    for attempt in range(2):
        try:
            with urlopen(req, timeout=25) as response:
                data = json.load(response)
            break
        except HTTPError as exc:
            if exc.code == 429 and attempt == 0:
                time.sleep(max(1, int(exc.headers.get("Retry-After", "120"))))
                continue
            detail = exc.read(500).decode(errors="replace")
            raise ValueError(f"HTTP {exc.code}: {detail}\nV Riot konzole (EUROPE) otvor "
                             f"MATCH-V5 /matches/{path}\nUlož iba Response Body do {file} "
                             "a spusti skript znova.") from None
    if not valid(data):
        raise ValueError(f"Neočakávaný formát odpovede pre {name}.")
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(file)
    return data


def score(match):
    info = match["info"]
    if info["queueId"] != 420 or not 0 < info["gameEndTimestamp"] < START_MS:
        return None
    duration = info["gameDuration"]
    if duration <= 0:
        return None
    mids = [p for p in info["participants"] if p.get("teamPosition") == "MIDDLE"]
    if len(mids) != 2 or {p["teamId"] for p in mids} != {100, 200}:
        return None
    me = next((p for p in mids if p["puuid"] == PLAYER), None)
    if me is None:
        return None
    opp = next(p for p in mids if p["teamId"] != me["teamId"])
    diff = (me["goldEarned"] - opp["goldEarned"]) * 60 / duration
    return match["metadata"]["matchId"], me["championName"], opp["championName"], diff


def main():
    CACHE.mkdir(exist_ok=True)
    path = f"by-puuid/{PLAYER}/ids?queue=420&endTime={(START_MS-1)//1000}&count=20"
    ids = load(f"{TARGET}_prior20.json", path,
               lambda v: isinstance(v, list) and len(v) <= 20 and
               all(isinstance(i, str) and re.fullmatch(r"[A-Z0-9]+_[0-9]+", i) for i in v))
    rows = []
    for mid in dict.fromkeys(ids):
        if not mid.startswith("EUN1_") or mid == TARGET:
            continue
        match = load(mid + ".json", mid, lambda v: isinstance(v, dict) and
                     v.get("metadata", {}).get("matchId") == mid and "info" in v)
        result = score(match)
        if result:
            rows.append(result)
            print(f"{mid}: {result[1]} vs {result[2]}, {result[3]:+.1f} gold/min")
    form = sum(row[3] for row in rows) / (len(rows) + 5)
    print(f"Repesafa#EUNE | mid | {len(rows)} použitých hier z {len(ids)} | forma {form:+.2f} gold/min")
    if not rows:
        print("Bez použiteľnej histórie: model dostane neutrálnu nulu.")
    output = ROOT / f"{TARGET}_mid_history.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["game_id", "champion", "opponent", "gpm_diff"])
        writer.writerows(rows)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, URLError) as exc:
        sys.exit(str(exc))
