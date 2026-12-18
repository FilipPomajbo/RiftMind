from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

folder = Path(__file__).resolve().parent
drafts = pd.read_csv(folder / "drafts.csv", index_col="game_id")

roles = ["top", "jungle", "mid", "bot", "support"]
pick_columns = [f"{side}_{role}" for side in ["blue", "red"] for role in roles]

X = drafts[pick_columns]
y = drafts["blue_win"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("picks", ColumnTransformer([
        ("champions", OneHotEncoder(handle_unknown="ignore"), pick_columns)
    ])),
    ("regression", LogisticRegression(C=0.1, max_iter=1000)),
])

model.fit(X_train, y_train)

# Trieda 1 znamená výhru Blue.
p_blue = model.predict_proba(X_test)[:, 1]

# Baseline dá každej hre rovnakú šancu podľa výsledkov tréningových hier.
blue_base_rate = y_train.mean()
p_baseline = [blue_base_rate] * len(y_test)

print(f"Tréning: {len(X_train)} hier | Test: {len(X_test)} hier")
print(f"Blue winrate v tréningu: {blue_base_rate:.1%}")
print(f"Brier baseline:          {brier_score_loss(y_test, p_baseline):.4f}")
print(f"Brier draftového modelu: {brier_score_loss(y_test, p_blue):.4f}")
print(f"Accuracy modelu:         {accuracy_score(y_test, p_blue >= 0.5):.1%}")

example = X_test.iloc[0]
print(f"\nTestovací zápas: {example.name}")
for role in roles:
    print(f"{role:8} {example[f'blue_{role}']:15} vs {example[f'red_{role}']}")

print(f"\nOdhad: Blue {p_blue[0]:.1%} | Red {1 - p_blue[0]:.1%}")
print(f"Víťaz: {'Blue' if y_test.iloc[0] == 1 else 'Red'}")

from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold


def encode_draft(row):
    picks = {}

    for role in roles:
        blue_pick = f"{role}={row[f'blue_{role}']}"
        red_pick = f"{role}={row[f'red_{role}']}"

        picks[blue_pick] = picks.get(blue_pick, 0) + 1
        picks[red_pick] = picks.get(red_pick, 0) - 1

    return picks


train_picks = [encode_draft(row) for row in X_train.to_dict("records")]
test_picks = [encode_draft(row) for row in X_test.to_dict("records")]

shared_model = Pipeline([
    ("vectorizer", DictVectorizer()),
    ("regression", LogisticRegression(max_iter=1000)),
])

search = GridSearchCV(
    estimator=shared_model,
    param_grid={"regression__C": [0.001, 0.01, 0.1, 1.0]},
    scoring="neg_brier_score",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
)

search.fit(train_picks, y_train)
p_shared = search.predict_proba(test_picks)[:, 1]

print("\nPorovnanie na rovnakých testovacích hrách")
print(f"Vybrané C:       {search.best_params_['regression__C']}")
print(f"Baseline:        {brier_score_loss(y_test, p_baseline):.5f}")
print(f"Pôvodný model:   {brier_score_loss(y_test, p_blue):.5f}")
print(f"Spoločné picky:  {brier_score_loss(y_test, p_shared):.5f}")
print(f"Prvá hra:        Blue {p_shared[0]:.1%}")