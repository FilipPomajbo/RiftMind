from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


folder = Path(__file__).resolve().parent
roles = ["Top", "Jungle", "Mid", "Bot", "Support"]
stats = ["kills", "deaths", "assists"]

# 1. Načítame predzápasovú formu, ktorú sme už vypočítali.
history = pd.read_csv(
    folder / "player_history.csv",
    usecols=[
        "game_id", "player_id", "team_id", "role",
        "champion", "prior_role_gpm_diff",
    ],
).drop_duplicates()

drafts = pd.read_csv(
    folder / "drafts.csv", usecols=["game_id", "blue_win"]
).drop_duplicates().set_index("game_id", verify_integrity=True)

meta = pd.read_csv(
    folder / "game_metadata.csv",
    usecols=["game_id", "date", "game_duration"],
).drop_duplicates()

meta["start"] = pd.to_datetime(meta["date"], errors="coerce", utc=True)
meta["game_duration"] = pd.to_numeric(meta["game_duration"], errors="coerce")
valid = (
    meta["start"].between(
        pd.Timestamp("2009-01-01", tz="UTC"), pd.Timestamp.now(tz="UTC")
    )
    & meta["game_duration"].gt(0)
)
meta = meta.loc[valid].copy()
meta["end"] = meta["start"] + pd.to_timedelta(meta["game_duration"], unit="s")
times = meta.set_index("game_id", verify_integrity=True)[["start", "end"]]

players = pd.read_csv(
    folder / "game_players_stats.csv",
    usecols=["game_id", "player_id", "champion", *stats],
).drop_duplicates().dropna(subset=["player_id", "champion"])

if players.duplicated(["game_id", "player_id"]).any():
    raise ValueError("V jednom zápase má hráč viac rôznych záznamov.")

# 2. Pri štarte zápasu prečítame históriu.
# Výkon z daného zápasu zapíšeme až pri jeho konci.
players = players.join(times, on="game_id", how="inner")
starts = players.assign(event_time=players["start"], is_start=True)
ends = players.assign(event_time=players["end"], is_start=False)
events = pd.concat([starts, ends], ignore_index=True)
events = events.sort_values(["event_time", "is_start"])

target_ids = set(drafts.index)
# Pre každý pár hráč–champion držíme počet hier, počet kompletných
# K/D/A záznamov a súčty killov, úmrtí a asistencií.
past = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])
records = []

for row in events.itertuples(index=False):
    totals = past[(row.player_id, row.champion)]

    if row.is_start:
        if row.game_id in target_ids:
            records.append((
                row.game_id, row.player_id, row.champion, *totals
            ))
    else:
        totals[0] += 1
        if pd.notna(row.kills) and pd.notna(row.deaths) and pd.notna(row.assists):
            totals[1] += 1
            totals[2] += row.kills
            totals[3] += row.deaths
            totals[4] += row.assists

pick = pd.DataFrame(records, columns=[
    "game_id", "player_id", "champion", "pick_games", "kda_games",
    "sum_kills", "sum_deaths", "sum_assists",
])

slots = history.merge(
    pick, on=["game_id", "player_id", "champion"],
    how="inner", validate="one_to_one",
)
slots = slots.loc[
    slots["team_id"].isin([100, 200]) & slots["role"].isin(roles)
].copy()

# Vyžadujeme presne jednu obsadenú pozíciu na každej role a strane.
slots["side"] = slots["team_id"].map({100: "blue", 200: "red"})
slots["slot"] = slots["side"] + "_" + slots["role"]
if slots.duplicated(["game_id", "slot"]).any():
    raise ValueError("V drafte sa opakuje rovnaká rola na jednej strane.")

complete = slots.groupby("game_id")["slot"].transform("size").eq(10)
slots = slots.loc[complete].copy()

# 3. Vyrobíme jeden riadok na zápas.
# log1p dáva väčší význam rozdielu medzi 0 a 3 hrami než medzi 30 a 33.
slots["experience"] = np.log1p(slots["pick_games"])

# Priemer K/D/A rátame iba z hier so všetkými tromi údajmi.
# Pri malej histórii znížime váhu: 1 skoršia hra má váhu 1/6,
# 10 skorších hier má váhu 10/15.
for stat in stats:
    slots[f"past_{stat}"] = slots[f"sum_{stat}"] / (slots["kda_games"] + 5)

slots["has_kda"] = slots["kda_games"].gt(0)
data = slots.pivot(index="game_id", columns="slot", values="champion")
draft_cols = data.columns.tolist()

# Porovnáme tímy podľa priemeru za všetkých päť hráčov.
player_features = ["prior_role_gpm_diff", "experience", *[f"past_{s}" for s in stats]]
team = slots.groupby(["game_id", "team_id"])[player_features].mean()
diff = team.xs(100, level="team_id") - team.xs(200, level="team_id")
data = data.join(diff).join(drafts).join(times)
data["known_players"] = slots.groupby("game_id")["has_kda"].sum()
data = data.dropna(subset=draft_cols + player_features + ["blue_win", "start", "end"])
data = data.sort_values("start")

if len(data) < 2:
    raise ValueError("Po spojení CSV nezostalo dosť kompletných zápasov.")

# 4. Posledných približne 20 % hier necháme na časový test.
# Každý tréningový výsledok musí byť známy pred začiatkom testu.
cutoff = data["start"].iloc[int(len(data) * 0.8)]
train = data.loc[data["end"] < cutoff]
test = data.loc[data["start"] >= cutoff]

if train["blue_win"].nunique() != 2 or test.empty:
    raise ValueError("Skontroluj dátumy a výsledky v tréningu a teste.")

print(f"Kompletné drafty: {len(data)} / {len(drafts)}")
print(f"Tréning: {len(train)} | Test: {len(test)} | Test od: {cutoff:%Y-%m-%d %H:%M} UTC")
print(f"Testovacie hry s K/D/A históriou aspoň jedného hráča: "
      f"{test['known_players'].gt(0).sum()} / {len(test)}")
print(f"Priemer hráčov s K/D/A históriou na zápas: {test['known_players'].mean():.2f}")

# 5. Všetky tri modely dostanú rovnaký draft a rovnakú regularizáciu.
form = ["prior_role_gpm_diff"]
experience = form + ["experience"]
variants = {
    "Draft + forma": form,
    "+ skúsenosť": experience,
    "+ skúsenosť + K/D/A": experience + [f"past_{s}" for s in stats],
}

pred = pd.DataFrame(index=test.index)
pred["Baseline"] = train["blue_win"].mean()

for name, numeric_cols in variants.items():
    transform = ColumnTransformer([
        ("draft", OneHotEncoder(handle_unknown="ignore"), draft_cols),
        ("numeric", StandardScaler(), numeric_cols),
    ])
    model = make_pipeline(
        transform,
        LogisticRegression(C=0.001, max_iter=1000),
    )
    features = draft_cols + numeric_cols
    model.fit(train[features], train["blue_win"])
    pred[name] = model.predict_proba(test[features])[:, 1]


def report(label, sample):
    if sample.empty:
        print(f"\n{label}: 0 hier")
        return

    print(f"\n{label} | {len(sample)} hier | nižší Brier je lepší")
    scores = {}
    for name in pred.columns:
        scores[name] = brier_score_loss(sample["blue_win"], pred.loc[sample.index, name])
        print(f"{name:23} {scores[name]:.6f}")

    gain_exp = scores["Draft + forma"] - scores["+ skúsenosť"]
    gain_kda = scores["+ skúsenosť"] - scores["+ skúsenosť + K/D/A"]
    print(f"Prínos skúsenosti: {gain_exp:+.6f}")
    print(f"Prínos K/D/A:      {gain_kda:+.6f}")


report("Všetky testovacie hry", test)
report("Aspoň jeden hráč so známym K/D/A na picku", test.loc[test["known_players"] > 0])

# Každý riadok je tá istá hra pre oba porovnávané modely.
y = test["blue_win"].to_numpy()
rng = np.random.default_rng(42)

comparisons = [
    ("Skúsenosť", "Draft + forma", "+ skúsenosť"),
    ("K/D/A navyše", "+ skúsenosť", "+ skúsenosť + K/D/A"),
    ("Obe vlastnosti spolu", "Draft + forma", "+ skúsenosť + K/D/A"),
]

print("\nPrínos na všetkých testovacích hrách | kladné číslo = menšia chyba")
for label, before, after in comparisons:
    error_before = (pred[before].to_numpy() - y) ** 2
    error_after = (pred[after].to_numpy() - y) ** 2
    gain = error_before - error_after

    bootstrap = np.empty(5000)
    for i in range(len(bootstrap)):
        bootstrap[i] = rng.choice(gain, size=len(gain), replace=True).mean()

    low, high = np.quantile(bootstrap, [0.025, 0.975])
    print(f"{label:22} {gain.mean():+.6f}  |  95 % interval [{low:+.6f}, {high:+.6f}]")

# Skoršie obdobia: pôvodných 1 610 testovacích hier sem nevstupuje.
earlier = data.loc[data["end"] < cutoff].sort_values("start")
dates = earlier["start"]
bounds = [dates.iloc[len(dates) * i // 4] for i in (1, 2, 3)]
bounds.append(cutoff)

fold_results = []
for block, (start, end) in enumerate(zip(bounds, bounds[1:]), start=1):
    fit_games = earlier.loc[earlier["end"] < start]
    eval_games = earlier.loc[dates.ge(start) & dates.lt(end)]

    if eval_games.empty or fit_games["blue_win"].nunique() != 2:
        raise ValueError(f"Blok {block} má príliš málo hier. Skontroluj dátumy.")

    scores = {}
    for name, numeric_cols in variants.items():
        features = draft_cols + numeric_cols
        transform = ColumnTransformer([
            ("draft", OneHotEncoder(handle_unknown="ignore"), draft_cols),
            ("numeric", StandardScaler(), numeric_cols),
        ])
        model = make_pipeline(
            transform,
            LogisticRegression(C=0.001, max_iter=1000),
        )
        model.fit(fit_games[features], fit_games["blue_win"])
        p_blue = model.predict_proba(eval_games[features])[:, 1]
        scores[name] = brier_score_loss(eval_games["blue_win"], p_blue)

    fold_results.append({
        "Blok": block,
        "Test od": start.strftime("%d.%m. %H:%M"),
        "Tréning": len(fit_games),
        "Test": len(eval_games),
        "Známi na picku / hra": round(eval_games["known_players"].mean(), 2),
        "Prínos skúsenosti": scores["Draft + forma"] - scores["+ skúsenosť"],
        "Prínos K/D/A": scores["+ skúsenosť"] - scores["+ skúsenosť + K/D/A"],
        "Prínos spolu": scores["Draft + forma"] - scores["+ skúsenosť + K/D/A"],
    })

print("\nSkoršie časové bloky | kladný prínos = nižší Brier")
print(pd.DataFrame(fold_results).set_index("Blok").round(6).to_string())


test_slots = slots.loc[slots["game_id"].isin(test.index)].copy()

rows = []
for minimum in [1, 3, 5, 10, 20]:
    enough = test_slots["kda_games"].ge(minimum)
    per_match = enough.groupby(test_slots["game_id"]).sum()

    rows.append({
        "Min. skorších hier na picku": minimum,
        "Hráčske miesta (%)": round(100 * enough.mean(), 1),
        "Priemer hráčov na zápas": round(per_match.mean(), 2),
        "Zápasy s aspoň 1 hráčom": int(per_match.ge(1).sum()),
        "Zápasy s aspoň 1 hráčom (%)": round(100 * per_match.ge(1).mean(), 1),
    })

print("\nHĺbka K/D/A histórie pred štartom testovacích hier")
print(pd.DataFrame(rows).to_string(index=False))

pilot_games = data.sample(n=100, random_state=42)[["start"]]
pilot = (
    slots.loc[
        slots["game_id"].isin(pilot_games.index),
        ["game_id", "player_id", "team_id", "role", "champion", "kda_games"],
    ]
    .join(pilot_games, on="game_id", validate="many_to_one")
    .rename(columns={"kda_games": "local_prior_pick_games"})
    .sort_values(["start", "game_id", "team_id", "role"])
)

if not pilot.groupby("game_id").size().eq(10).all() or len(pilot) != 1000:
    raise ValueError("Pilot nemá presne 100 zápasov po 10 hráčov.")

path = folder / "gold_history_pilot.csv"
pilot.to_csv(path, index=False)

print(f"\nPilot: {pilot['game_id'].nunique()} NA Gold zápasov")
print(f"Hráčske miesta: {len(pilot)} | Unikátni hráči: {pilot['player_id'].nunique()}")
print(f"Obdobie: {pilot['start'].min()} až {pilot['start'].max()}")
print(f"Uložené do: {path}")