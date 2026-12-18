"""Record scoreboard snapshots and timestamped objective events from the local game."""

import argparse
import json
import re
import ssl
import time
from datetime import datetime, timezone
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


URL = "https://127.0.0.1:2999/liveclientdata/allgamedata"
SIDES = {"ORDER": 1, "CHAOS": -1}
RECORDED = {"ChampionKill", "TurretKilled", "DragonKill", "GameStart", "GameEnd"}
TURRET = re.compile(r"^Turret_T([12])_")


def snapshot(payload):
    game = payload["gameData"]
    if game["mapNumber"] != 11 or game["gameMode"] != "CLASSIC":
        raise ValueError("This recorder expects a Summoner's Rift CLASSIC match")
    players = payload["allPlayers"]
    if any(sum(player["team"] == side for player in players) != 5 for side in SIDES):
        raise ValueError("Waiting for both five-player teams")
    player_sides = {}
    totals = dict(cs_diff=0, kills_diff=0, towers_diff=0, dragons_diff=0, level_diff=0)
    for player in players:
        side = SIDES[player["team"]]
        for field in ("riotId", "summonerName", "riotIdGameName"):
            if player.get(field):
                name = player[field]
                player_sides[name] = side if player_sides.get(name, side) == side else 0
        totals["cs_diff"] += side * player["scores"]["creepScore"]
        totals["kills_diff"] += side * player["scores"]["kills"]
        totals["level_diff"] += side * player["level"]

    events = {}
    winner = None
    for event in payload["events"]["Events"]:
        kind = event["EventName"]
        if kind not in RECORDED:
            continue
        side = player_sides.get(event.get("KillerName"), 0)
        if kind == "TurretKilled":
            turret = TURRET.match(event.get("TurretKilled", ""))
            if turret:
                side = -1 if turret[1] == "1" else 1
            totals["towers_diff"] += side if event["EventID"] not in events else 0
        if kind == "DragonKill":
            totals["dragons_diff"] += side if event["EventID"] not in events else 0
        if kind == "GameEnd":
            active = player_sides.get(payload["activePlayer"].get("riotId")) or player_sides.get(
                payload["activePlayer"].get("summonerName")
            )
            result = event.get("Result")
            if active and result in ("Win", "Lose"):
                winner = int((active == 1) == (result == "Win"))
        events[event["EventID"]] = {
            "id": event["EventID"], "kind": kind, "t": event["EventTime"], "side": side,
        }
    unmapped = sum(
        event["side"] == 0 and event["kind"] in ("TurretKilled", "DragonKill")
        for event in events.values()
    )
    state = {"t": game["gameTime"], **totals, "unmapped_objectives": unmapped, "blue_win": winner}
    return state, list(events.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--output", type=Path, default=Path("riftmind_live_capture"))
    parser.add_argument("--probe", action="store_true", help="Check once for an active match")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    # The Riot game client uses a self-signed certificate on this fixed loopback URL.
    context = ssl._create_unverified_context()
    output = None
    seen = set()
    last_time = -1
    waiting = False
    finished = False
    try:
        while True:
            try:
                with urlopen(URL, context=context, timeout=2) as response:
                    state, events = snapshot(json.load(response))
            except (URLError, TimeoutError, ConnectionError, IncompleteRead, ssl.SSLError, ValueError, KeyError) as exc:
                if args.probe:
                    print(f"No usable active game: {exc}")
                    return 1
                if not waiting:
                    print(f"Waiting for an active game: {exc}", flush=True)
                waiting = True
            else:
                waiting = False
                if args.probe:
                    print(json.dumps(state))
                    return 0
                if output is None or state["t"] < last_time:
                    if output:
                        output.close()
                    args.output.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    output = (args.output / f"{stamp}.jsonl").open("x", encoding="utf-8")
                    seen.clear()
                    finished = False
                    last_time = -1
                    print(f"Recording {output.name}", flush=True)
                if finished:
                    time.sleep(args.interval)
                    continue
                fresh = [event for event in events if event["id"] not in seen]
                if state["t"] > last_time or fresh:
                    output.write(json.dumps({**state, "events": fresh}) + "\n")
                    output.flush()
                    seen.update(event["id"] for event in fresh)
                    last_time = state["t"]
                if any(event["kind"] == "GameEnd" for event in fresh):
                    finished = True
                    print(f"Game ended; Blue win = {state['blue_win']}. Waiting for the next game.", flush=True)

            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0
    finally:
        if output:
            output.close()


if __name__ == "__main__":
    raise SystemExit(main())

