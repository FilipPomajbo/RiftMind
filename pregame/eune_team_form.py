"""Pregame rozbor EUN1_4034172822. Spusti vedľa eune_mid_form.py."""
import re
import sys

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import eune_mid_form as api

ROLES = {"TOP": "top", "JUNGLE": "jungle", "MIDDLE": "mid",
         "BOTTOM": "bot", "UTILITY": "support"}
SIDES = {100: "blue", 200: "red"}


def match(mid):
    return api.load(mid + ".json", mid, lambda v: isinstance(v, dict)
                    and v.get("metadata", {}).get("matchId") == mid and "info" in v)


def prior_form(player, start):
    uid, role = player["puuid"], player["teamPosition"]
    path = f"by-puuid/{uid}/ids?queue=420&endTime={(start-1)//1000}&count=20"
    suffix = "" if uid == api.PLAYER else "_" + uid
    ids = api.load(f"{api.TARGET}{suffix}_prior20.json", path,
                   lambda v: isinstance(v, list) and len(v) <= 20
                   and all(isinstance(x,str) and re.fullmatch(r"[A-Z0-9]+_[0-9]+",x) for x in v))
    diffs = []
    for mid in dict.fromkeys(ids):
        if mid == api.TARGET or not mid.startswith("EUN1_"):
            continue
        info = match(mid)["info"]
        if (info["queueId"] != 420 or not 0 < info["gameEndTimestamp"] < start
                or info["gameDuration"] <= 0):
            continue
        pair = [p for p in info["participants"] if p["teamPosition"] == role]
        if len(pair) != 2 or {p["teamId"] for p in pair} != set(SIDES):
            continue
        me = next((p for p in pair if p["puuid"] == uid), None)
        if me is not None:
            opp = next(p for p in pair if p["teamId"] != me["teamId"])
            diffs.append(60 * (me["goldEarned"] - opp["goldEarned"]) / info["gameDuration"])
    return len(diffs), sum(diffs) / (len(diffs) + 5)


def encode(row, form):
    features = {"form_diff": float(form)}
    for side, sign in (("blue", 1), ("red", -1)):
        for role in ROLES.values():
            key = f"{role}={row[f'{side}_{role}']}"
            features[key] = features.get(key, 0) + sign
    return features


def train():
    drafts = pd.read_csv(api.ROOT / "drafts.csv").set_index("game_id")
    h = pd.read_csv(api.ROOT / "player_history.csv")
    grouped = h.groupby(["game_id", "team_id"])["prior_role_gpm_diff"]
    counts = grouped.count().unstack().reindex(index=drafts.index, columns=[100,200])
    if not counts.eq(5).all().all():
        raise ValueError("Neúplné tréningové profily.")
    means = grouped.mean().unstack().loc[drafts.index]
    forms = (means[100] - means[200]) / 10
    model = make_pipeline(DictVectorizer(), LogisticRegression(C=0.001, max_iter=1000))
    return model.fit([encode(row, f) for row, f in zip(drafts.to_dict("records"), forms)],
                     drafts["blue_win"])


def main():
    model = train()
    api.CACHE.mkdir(exist_ok=True)
    info = match(api.TARGET)["info"]
    rows, picks = [], {}
    for p in info["participants"]:
        role, side = ROLES[p["teamPosition"]], SIDES[p["teamId"]]
        print(f"Načítavam: {side} {role} · {p['championName']}", flush=True)
        n, f = prior_form(p, info["gameStartTimestamp"])
        picks[f"{side}_{role}"] = p["championName"]
        rows.append(dict(side=side, role=role, champion=p["championName"],
                         player=p.get("riotIdGameName"), games=n, form=f))
    if len(picks) != 10:
        raise ValueError("Nejednoznačné roly cieľového draftu.")
    result = pd.DataFrame(rows)
    print(result.round(2).to_string(index=False))
    means = result.groupby("side")["form"].mean()
    diff = (means["blue"] - means["red"]) / 10
    for label, f in [("Draft", 0), ("Draft + forma", diff)]:
        blue = model.predict_proba([encode(picks, f)])[0, 1]
        print(f"{label}: Blue {blue:.2%} | Red (tvoj tím) {1-blue:.2%}")
    result.to_csv(api.ROOT / f"{api.TARGET}_team_form.csv", index=False)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
