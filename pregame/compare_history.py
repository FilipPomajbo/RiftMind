from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

folder = Path(__file__).resolve().parent

drafts = pd.read_csv(folder / "drafts.csv", index_col="game_id")
history = pd.read_csv(folder / "player_history.csv")
meta = pd.read_csv(folder / "game_metadata.csv", usecols=["game_id", "date"])

# Jeden spoločný súbor hier pre všetky tri modely.
meta["date"] = pd.to_datetime(meta["date"], utc=True, errors="raise")
games = drafts.join(meta.set_index("game_id"), validate="one_to_one")
team_form = (
    history.groupby(["game_id", "team_id"])["prior_role_gpm_diff"]
    .mean()
    .unstack()
)

games["form_diff"] = (team_form[100] - team_form[200]) / 10
# Skontroluj, že obe strany majú históriu pre presne päť hráčskych miest.
team_sizes = history.groupby(["game_id", "team_id"]).size().unstack()
team_sizes = team_sizes.reindex(index=games.index, columns=[100, 200])
if not team_sizes.eq(5).all().all():
    raise ValueError("Niektorému draftu chýbajú hráčske miesta v histórii.")

history["known"] = (history["prior_games"] > 0).astype(int)
history["champ_experience"] = np.log1p(history["prior_champ_games"])

teams = history.groupby(["game_id", "team_id"]).agg(
    winrate=("prior_winrate", "mean"),
    champ_experience=("champ_experience", "mean"),
    known_players=("known", "sum"),
)

blue = teams.xs(100, level="team_id")
red = teams.xs(200, level="team_id")
diff = blue - red

# Rozdiel 0.05 vo winrate predstavuje 5 percentuálnych bodov.
games["winrate_diff_pp"] = 100 * diff["winrate"]
games["champ_experience_diff"] = diff["champ_experience"]
games["known_players_diff"] = diff["known_players"]

games = games.sort_values("date")
cutoff = games["date"].iloc[int(0.8 * len(games))]
train = games.loc[games["date"] < cutoff]
test = games.loc[games["date"] >= cutoff]

roles = ["top", "jungle", "mid", "bot", "support"]
history_cols = ["form_diff"]


def encode_games(frame, include_history):
    records = []
    for row in frame.to_dict("records"):
        features = {}
        for role in roles:
            for side, sign in [("blue", 1), ("red", -1)]:
                key = f"{role}={row[f'{side}_{role}']}"
                features[key] = features.get(key, 0) + sign

        if include_history:
            for col in history_cols:
                features[col] = row[col]

        records.append(features)
    return records


def predict(include_history):
    model = Pipeline([
        ("vectorizer", DictVectorizer()),
        ("regression", LogisticRegression(C=0.001, max_iter=1000)),
    ])
    model.fit(encode_games(train, include_history), train["blue_win"])
    return model.predict_proba(encode_games(test, include_history))[:, 1]


y = test["blue_win"].to_numpy()
p_base = np.full(len(test), train["blue_win"].mean())
p_draft = predict(include_history=False)
p_history = predict(include_history=True)

print(f"Tréning: {len(train)} | Test: {len(test)} | Test od: {cutoff.date()}")
print(f"Blue winrate: tréning {train['blue_win'].mean():.1%} | test {y.mean():.1%}")

for name, p in [
    ("Baseline", p_base),
    ("Draft", p_draft),
    ("Draft + história", p_history),
]:
    print(f"{name:18} Brier: {brier_score_loss(y, p):.5f}")

gain = brier_score_loss(y, p_draft) - brier_score_loss(y, p_history)
print(f"Zlepšenie pridaním histórie: {gain:+.5f}")

results = pd.DataFrame(index=test.index)
results["blue_win"] = y
results["p_draft"] = p_draft
results["p_history"] = p_history
results["known_players"] = (blue["known_players"] + red["known_players"])

print("\nRozdelenie predikcií modelu draft + história:")
for q in [0.05, 0.25, 0.50, 0.75, 0.95]:
    print(f"{q:>4.0%} percentil: {results['p_history'].quantile(q):.1%}")

change_pp = 100 * (results["p_history"] - results["p_draft"]).abs()
print(f"\nPriemerná zmena po pridaní histórie: {change_pp.mean():.2f} p. b.")

results["coverage"] = pd.cut(
    results["known_players"],
    bins=[-1, 0, 2, 4, 10],
    labels=["0", "1–2", "3–4", "5–10"],
)

print("\nZnámi hráči | Počet hier | Brier draft | Brier história | Zlepšenie")
for group, part in results.groupby("coverage", observed=True):
    draft_score = brier_score_loss(part["blue_win"], part["p_draft"])
    history_score = brier_score_loss(part["blue_win"], part["p_history"])
    print(
        f"{str(group):>11} | {len(part):>10} | {draft_score:.5f}     | "
        f"{history_score:.5f}       | {draft_score - history_score:+.5f}"
    )

def score_period(train_part, test_part, include_history):
    model = Pipeline([
        ("vectorizer", DictVectorizer()),
        ("regression", LogisticRegression(C=0.001, max_iter=1000)),
    ])
    model.fit(
        encode_games(train_part, include_history),
        train_part["blue_win"],
    )
    probabilities = model.predict_proba(
        encode_games(test_part, include_history)
    )[:, 1]
    return brier_score_loss(test_part["blue_win"], probabilities)


# Hranice podľa počtu hier. Zápasy s rovnakým časom zostanú spolu.
cutoffs = [games["date"].iloc[int(len(games) * q)] for q in (0.4, 0.6, 0.8)]
ends = [*cutoffs[1:], games["date"].max() + pd.Timedelta(seconds=1)]

print("\nObdobie | Iba forma | Draft + forma | Prínos draftu")

for start, end in zip(cutoffs, ends):
    earlier = games.loc[games["date"] < start]
    period = games.loc[(games["date"] >= start) & (games["date"] < end)]

    form_model = LogisticRegression(C=0.001, max_iter=1000)
    form_model.fit(earlier[["form_diff"]], earlier["blue_win"])

    p_form = form_model.predict_proba(period[["form_diff"]])[:, 1]
    form_score = brier_score_loss(period["blue_win"], p_form)
    combined_score = score_period(earlier, period, include_history=True)

    print(
        f"{start.date()} | {form_score:.6f} | {combined_score:.6f} | "
        f"{form_score - combined_score:+.6f}"
    )

print("\nObdobie | Hier | Baseline | Draft | Draft + história | Prínos histórie")

for start, end in zip(cutoffs, ends):
    earlier = games.loc[games["date"] < start]
    period = games.loc[(games["date"] >= start) & (games["date"] < end)]

    base_p = np.full(len(period), earlier["blue_win"].mean())
    base = brier_score_loss(period["blue_win"], base_p)
    draft = score_period(earlier, period, include_history=False)
    combined = score_period(earlier, period, include_history=True)

    first_day = period["date"].min().date()
    last_day = period["date"].max().date()
    print(
        f"{first_day} až {last_day} | {len(period)} | "
        f"{base:.5f} | {draft:.5f} | {combined:.5f} | {draft - combined:+.5f}"
    )

def encode_champions(frame, include_global):
    records = encode_games(frame, include_history=False)

    if include_global:
        for features, picks in zip(records, frame.to_dict("records")):
            for role in roles:
                for side, sign in [("blue", 1), ("red", -1)]:
                    key = f"champ={picks[f'{side}_{role}']}"
                    features[key] = features.get(key, 0) + sign

    return records


def evaluate_draft(train_part, eval_part, include_global, c):
    model = Pipeline([
        ("vectorizer", DictVectorizer()),
        ("regression", LogisticRegression(C=c, max_iter=1000)),
    ])
    model.fit(encode_champions(train_part, include_global),
              train_part["blue_win"])
    probabilities = model.predict_proba(
        encode_champions(eval_part, include_global)
    )[:, 1]
    return brier_score_loss(eval_part["blue_win"], probabilities)


# games už je zoradené podľa dátumu.
t40, t60, t80 = [
    games["date"].iloc[int(len(games) * fraction)]
    for fraction in (0.4, 0.6, 0.8)
]
validation_windows = [(t40, t60), (t60, t80)]
final_train = games.loc[games["date"] < t80]
final_test = games.loc[games["date"] >= t80]
c_values = [0.0001, 0.001, 0.01, 0.1]

base_rate = final_train["blue_win"].mean()
baseline = brier_score_loss(
    final_test["blue_win"], np.full(len(final_test), base_rate)
)

print(f"\nBaseline na poslednom bloku: {baseline:.6f}")
print("Model | Vybrané C | Validačný Brier | Posledný blok")

for label, include_global in [
    ("Champion na role", False),
    ("Champion + rola", True),
]:
    validation_scores = {}

    for c in c_values:
        losses = []
        weights = []

        for start, end in validation_windows:
            earlier = games.loc[games["date"] < start]
            window = games.loc[(games["date"] >= start) & (games["date"] < end)]
            losses.append(evaluate_draft(earlier, window, include_global, c))
            weights.append(len(window))

        validation_scores[c] = np.average(losses, weights=weights)

    best_c = min(validation_scores, key=validation_scores.get)
    final_score = evaluate_draft(final_train, final_test, include_global, best_c)

    print(f"{label} | {best_c:g} | "
          f"{validation_scores[best_c]:.6f} | {final_score:.6f}")