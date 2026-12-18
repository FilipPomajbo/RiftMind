"""Spustenie: python -m streamlit run riftmind_live.py"""
import http.client
import itertools
import json
import math
import re
import ssl
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
ROLES = ("top", "jungle", "mid", "bot", "support")
SIDES = {"blue": "ORDER", "red": "CHAOS"}
POSITIONS = dict(TOP="top", JUNGLE="jungle", MIDDLE="mid", MID="mid",
                 BOTTOM="bot", BOT="bot", UTILITY="support", SUPPORT="support")


def encode(picks, form):
    features = {"form_diff": form}
    for side, sign in (("blue", 1), ("red", -1)):
        for role in ROLES:
            name = f"{role}={picks[f'{side}_{role}']}"
            features[name] = features.get(name, 0) + sign
    return features


def normalized(name):
    return re.sub("[^a-z0-9]", "", name.lower())


@st.cache_resource
def load_model(versions):
    drafts = pd.read_csv(ROOT / "drafts.csv").set_index("game_id")
    history = pd.read_csv(ROOT / "player_history.csv")
    grouped = history.groupby(["game_id", "team_id"])["prior_role_gpm_diff"]
    counts = grouped.count().unstack().reindex(index=drafts.index, columns=[100, 200])
    if not counts.eq(5).all().all():
        raise ValueError("Skontroluj zhodu drafts.csv a player_history.csv.")
    means = grouped.mean().unstack().reindex(drafts.index)
    form = (means[100] - means[200]) / 10
    rows = [encode(row, f) for row, f in zip(drafts.to_dict("records"), form)]
    model = make_pipeline(DictVectorizer(), LogisticRegression(C=0.001, max_iter=1000))
    model.fit(rows, drafts["blue_win"])
    freq = {}
    names = {}
    for role in ROLES:
        col = pd.concat([drafts[f"{s}_{role}"] for s in SIDES])
        freq[role] = col.value_counts().to_dict()
        names.update({normalized(n): n for n in freq[role]})
    return model, freq, names


def read_live():
    # Lokálny test: pevný loopback, bez proxy, presmerovaní a prihlasovacích údajov.
    conn = http.client.HTTPSConnection("127.0.0.1", 2999, timeout=2,
                                       context=ssl._create_unverified_context())
    try:
        conn.request("GET", "/liveclientdata/allgamedata")
        response = conn.getresponse()
        if response.status != 200:
            return {}
        return json.load(response)
    finally:
        conn.close()


def assign(players, freq, names):
    champs = []
    fixed = {}
    for i, p in enumerate(players):
        raw = p.get("rawChampionName", "").split("game_character_displayname_")[-1]
        display = p.get("championName", "")
        champ = names.get(normalized(raw)) or names.get(normalized(display)) or display
        champs.append(champ)
        role = POSITIONS.get(str(p.get("position", "")).upper())
        if role:
            fixed[i] = role
    reported = fixed.copy()
    fixed = {i: role for i, role in reported.items()
             if list(reported.values()).count(role) == 1}
    possible = (order for order in itertools.permutations(ROLES)
                if all(order[i] == r for i, r in fixed.items()))

    def score(order):
        agreements = sum(order[i] == role for i, role in reported.items())
        popularity = sum(math.log1p(freq[r].get(c, 0)) for r, c in zip(order, champs))
        return agreements, popularity

    order = max(possible, key=score)
    return dict(zip(order, champs)), [r for i, r in enumerate(order) if i not in fixed]


def main():
    st.set_page_config(page_title="RiftMind Live")
    st.title("RiftMind · Live draft")
    files = [ROOT / name for name in ("drafts.csv", "player_history.csv")]
    if any(not p.is_file() for p in files):
        st.error("Ulož skript vedľa drafts.csv a player_history.csv.")
        return
    model, freq, names = load_model(tuple(p.stat().st_mtime_ns for p in files))

    @st.fragment(run_every=5)
    def panel():
        try:
            data = read_live()
        except (OSError, http.client.HTTPException, ValueError):
            data = {}
        if not data:
            st.info("Čakám na načítanie zápasu na tomto PC…")
            return
        if data.get("gameData", {}).get("mapNumber") != 11:
            st.info("Model je určený pre Summoner’s Rift 5v5.")
            return
        picks, guessed, teams = {}, [], {}
        for side, label in SIDES.items():
            players = [p for p in data.get("allPlayers", []) if p.get("team") == label]
            if len(players) != 5 or any(not p.get("championName") for p in players):
                st.info("Čakám na všetkých desať championov.")
                return
            try:
                team, inferred = assign(players, freq, names)
            except ValueError as exc:
                st.info(str(exc))
                return
            teams[side] = team
            picks.update({f"{side}_{r}": c for r, c in team.items()})
            guessed.extend(f"{side} {r}" for r in inferred)
        prob = model.predict_proba([encode(picks, 0.0)])[0, 1]
        left, right = st.columns(2)
        left.metric("Blue", f"{prob:.1%}")
        right.metric("Red", f"{1-prob:.1%}")
        st.table(pd.DataFrame(teams).reindex(ROLES))
        st.caption("Predzápasový odhad z draftu · tréning NA Gold · forma hráčov neznáma.")
        if guessed:
            st.caption("Roly odhadnuté podľa tréningových hier: " + ", ".join(guessed))
        unseen = [f"{r}: {c}" for team in teams.values() for r,c in team.items() if c not in freq[r]]
        if unseen:
            st.caption("Picky bez tréningového príkladu na role: " + ", ".join(unseen))
    panel()


if __name__ == "__main__":
    main()
