from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


FOLDER = Path(__file__).resolve().parent
ROLES = ["top", "jungle", "mid", "bot", "support"]
SIDES = ["blue", "red"]
PICK_COLUMNS = [f"{side}_{role}" for side in SIDES for role in ROLES]
FILES = ["drafts.csv", "player_history.csv", "latest_player_form.csv"]


def encode(picks, form_diff):
    features = {"form_diff": float(form_diff)}
    for role in ROLES:
        for side, sign in [("blue", 1), ("red", -1)]:
            key = f"{role}={picks[f'{side}_{role}']}"
            features[key] = features.get(key, 0) + sign
    return features


@st.cache_resource
def load_client(file_versions):
    drafts = pd.read_csv(FOLDER / "drafts.csv", index_col="game_id")
    history = pd.read_csv(FOLDER / "player_history.csv")
    profiles = pd.read_csv(FOLDER / "latest_player_form.csv")

    # Rovnaký tréningový vstup ako v compare_history.py.
    grouped = history.groupby(["game_id", "team_id"])["prior_role_gpm_diff"]
    counts = grouped.count().unstack().reindex(index=drafts.index, columns=[100, 200])
    if not counts.eq(5).all().all():
        raise ValueError("V hráčskej histórii chýba niektorá z piatich hodnôt tímu.")

    team_form = grouped.mean().unstack().reindex(drafts.index)
    form_diff = (team_form[100] - team_form[200]) / 10

    picks = drafts[PICK_COLUMNS].to_dict("records")
    features = [encode(row, diff) for row, diff in zip(picks, form_diff)]

    model = Pipeline([
        ("vectorizer", DictVectorizer()),
        ("regression", LogisticRegression(C=0.001, max_iter=1000)),
    ])
    model.fit(features, drafts["blue_win"])

    champions = sorted(set(drafts[PICK_COLUMNS].stack()))
    return model, champions, profiles, len(drafts)


st.set_page_config(page_title="RiftMind · Pregame", layout="wide")
st.title("RiftMind · Pregame")
st.write("Vyber desať championov. Hráča môžeš doplniť, ak má v dátach históriu na danej role.")

missing = [name for name in FILES if not (FOLDER / name).is_file()]
if missing:
    st.error("Chýbajú súbory: " + ", ".join(missing))
    st.stop()

versions = tuple((FOLDER / name).stat().st_mtime_ns for name in FILES)
model, champions, profiles, game_count = load_client(versions)

# Každá rola ponúkne iba hráčov s použiteľným profilom na tejto role.
by_role = {
    role: group.sort_values("player_name").set_index("player_id", verify_integrity=True)
    for role, group in profiles.groupby("role")
}

with st.form("draft"):
    picks = {}
    player_ids = []
    form_sums = {"blue": 0.0, "red": 0.0}

    for side, column in zip(SIDES, st.columns(2)):
        with column:
            st.subheader(f"{side.title()} tím")

            for role in ROLES:
                slot = f"{side}_{role}"
                picks[slot] = st.selectbox(
                    f"{role.title()} · champion",
                    champions,
                    index=None,
                    placeholder="Vyber championa",
                    key=f"pick_{slot}",
                )

                roster = by_role[role]

                def player_label(player_id, table=roster):
                    player = table.loc[player_id]
                    return (
                        f"{player['player_name']} · {int(player['role_games'])} hier"
                        f" · {player_id[-6:]}"
                    )

                player_id = st.selectbox(
                    f"{role.title()} · hráč",
                    roster.index.tolist(),
                    index=None,
                    placeholder="Neznámy hráč",
                    format_func=player_label,
                    key=f"player_{slot}",
                )

                if player_id is not None:
                    player_ids.append(player_id)
                    form_sums[side] += float(roster.at[player_id, "role_form"])

    submitted = st.form_submit_button("Vypočítať šancu na výhru")

if submitted:
    if any(champion is None for champion in picks.values()):
        st.warning("Doplň všetkých desať championov.")
    elif len(set(picks.values())) != 10:
        st.warning("Každý champion môže byť v drafte iba raz.")
    elif len(set(player_ids)) != len(player_ids):
        st.warning("Jeden hráč je vybraný na viacerých pozíciách.")
    else:
        # Päť miest na tím. Každý neznámy hráč prispieva nulou.
        form_diff = (form_sums["blue"] / 5 - form_sums["red"] / 5) / 10
        p_blue = model.predict_proba([encode(picks, form_diff)])[0, 1]

        blue_col, red_col = st.columns(2)
        blue_col.metric("Blue tím", f"{p_blue:.1%}")
        red_col.metric("Red tím", f"{1 - p_blue:.1%}")
        st.caption(f"Hráči so známou formou na vybranej role: {len(player_ids)} z 10")

st.caption(f"Tréning: {game_count:,} draftov · NA Gold")