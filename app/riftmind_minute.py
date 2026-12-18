"""Train and evaluate a time-aware model on the public GPTilt minute frames."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


STATS = ["cs", "kills", "towers", "dragons", "level"]
DIFFS = [f"{stat}_diff" for stat in STATS]
CHANGES = [f"{feature}_change_5min" for feature in DIFFS]
FEATURES = [*DIFFS, *CHANGES, "has_prior"]
ANCHORS = [5, 10, 15, 20, 25]


def load_region(root, event_path, step_seconds=None, event_replay=False):
    name = event_path.name
    matches = pd.read_parquet(root / "matches" / name)
    fields = ["matchId", "gameDuration", "gameStartTimestamp"]
    if "queueId" in matches:
        matches = matches.loc[matches["queueId"].eq(420)]
    matches = matches[fields]
    players = pd.read_parquet(
        root / "participants" / name, columns=["matchId", "participantId", "teamId"]
    ).drop_duplicates()
    events = pd.read_parquet(event_path, columns=[
        "matchId", "eventId", "timestamp", "type", "participantId", "teamId",
        "killerTeamId", "buildingType", "monsterType", "minionsKilled",
        "jungleMinionsKilled", "level", "winningTeam",
    ])
    winners = events.loc[
        events["type"].eq("GAME_END") & events["winningTeam"].isin([100, 200]),
        ["matchId", "winningTeam"],
    ].drop_duplicates()
    matches = matches.merge(winners, on="matchId", validate="one_to_one")
    events = events.loc[events["matchId"].isin(matches["matchId"])]
    frames = events.loc[events["type"].eq("PARTICIPANT_FRAME"), [
        "matchId", "timestamp", "participantId", "minionsKilled", "jungleMinionsKilled", "level",
    ]].dropna().merge(players, on=["matchId", "participantId"], validate="many_to_one")
    frames["cs"] = frames["minionsKilled"] + frames["jungleMinionsKilled"]
    keys = ["matchId", "timestamp", "teamId"]
    teams = frames.groupby(keys, as_index=False).agg(
        count=("participantId", "size"), unique=("participantId", "nunique"),
        cs=("cs", "sum"), level=("level", "sum"),
    )
    teams = teams.loc[teams["count"].eq(5) & teams["unique"].eq(5)]
    totals = teams.pivot(index=["matchId", "timestamp"], columns="teamId", values=["cs", "level"])
    snapshots = pd.DataFrame({
        "cs_diff": totals["cs"][100] - totals["cs"][200],
        "level_diff": totals["level"][100] - totals["level"][200],
    }).dropna().reset_index()
    snapshots["timestamp"] = snapshots["timestamp"].astype("int64")
    snapshots = snapshots.sort_values("timestamp")

    kill = events["type"].eq("CHAMPION_KILL")
    tower = events["type"].eq("BUILDING_KILL") & events["buildingType"].eq("TOWER_BUILDING")
    dragon = events["type"].eq("ELITE_MONSTER_KILL") & events["monsterType"].eq("DRAGON")
    mapped_players = players.rename(columns={"teamId": "participant_team"})
    combat = events.loc[kill | tower | dragon].drop_duplicates(["matchId", "eventId"])
    combat = combat.merge(mapped_players, on=["matchId", "participantId"], how="left", validate="many_to_one")
    print(f"  event counts: {combat['type'].value_counts().to_dict()}", flush=True)
    kill = combat["type"].eq("CHAMPION_KILL")
    tower = combat["type"].eq("BUILDING_KILL")
    attacking = combat["participant_team"].fillna(combat["killerTeamId"])
    attacking = attacking.where(~tower, combat["teamId"].map({100: 200, 200: 100}).fillna(attacking))
    side = attacking.map({100: 1, 200: -1}).fillna(0).astype(int)
    event_diffs = ["kills_diff", "towers_diff", "dragons_diff"]
    combat["kills_diff"] = side.where(kill, 0)
    combat["towers_diff"] = side.where(tower, 0)
    combat["dragons_diff"] = side.where(~(kill | tower), 0)
    combat["timestamp"] = combat["timestamp"].astype("int64")
    combat = combat.sort_values(["timestamp", "eventId"])
    combat[event_diffs] = combat.groupby("matchId")[event_diffs].cumsum()
    snapshots = pd.merge_asof(
        snapshots, combat[["matchId", "timestamp", *event_diffs]], by="matchId", on="timestamp"
    )
    snapshots[event_diffs] = snapshots[event_diffs].fillna(0)
    if step_seconds is not None or event_replay:
        return resample_events(snapshots, events, combat, mapped_players, matches, step_seconds, event_replay)
    snapshots = snapshots.merge(matches, on="matchId", validate="many_to_one")
    snapshots = snapshots.loc[snapshots["timestamp"].lt(snapshots["gameDuration"] * 1000)].copy()
    snapshots["minute"] = (snapshots["timestamp"] / 60_000).round().astype(int)
    snapshots = snapshots.sort_values("timestamp").drop_duplicates(["matchId", "minute"], keep="last")
    snapshots["blue_win"] = snapshots["winningTeam"].eq(100).astype(int)
    print(f"{name}: {snapshots['matchId'].nunique():,} matches, {len(snapshots):,} frames", flush=True)
    return snapshots


def resample_events(snapshots, events, combat, players, matches, step_seconds, event_replay=False):
    if event_replay:
        levels = events.loc[events["type"].eq("LEVEL_UP"), ["matchId", "timestamp", "type"]]
        moments = pd.concat([combat[["matchId", "timestamp", "type"]], levels], ignore_index=True)
        moments = moments.loc[moments["timestamp"].between(300_000, 1_800_000)]
        moments = moments.groupby(["matchId", "timestamp"], as_index=False).agg(
            event_types=("type", lambda values: "+".join(sorted(set(values)))),
            event_count=("type", "size"),
        )
        keys = moments[["matchId", "timestamp"]]
        offsets = [0, 1, 30_000, 30_001, 120_000, 120_001, 300_000, 300_001]
        grid = pd.concat(
            [keys.assign(timestamp=keys["timestamp"].astype("int64") - offset) for offset in offsets],
            ignore_index=True,
        ).drop_duplicates()
        grid = grid.merge(matches, on="matchId", validate="many_to_one")
    else:
        step_ms = step_seconds * 1000
        ticks = pd.DataFrame({"timestamp": np.arange(0, 30 * 60_000 + 1, step_ms)})
        grid = matches.merge(ticks, how="cross")
    grid = grid.loc[grid["timestamp"].between(0, grid["gameDuration"] * 1000, inclusive="left")]
    grid = grid.sort_values("timestamp")

    snapshots = snapshots.assign(frame_time=snapshots["timestamp"])
    grid = pd.merge_asof(grid, snapshots, by="matchId", on="timestamp")
    grid = grid.dropna(subset=DIFFS)
    if not grid["frame_time"].le(grid["timestamp"]).all():
        raise ValueError("A snapshot comes from after its prediction time")

    combat_columns = ["kills_diff", "towers_diff", "dragons_diff"]
    carried = grid.rename(columns={feature: f"carried_{feature}" for feature in combat_columns})
    grid = pd.merge_asof(
        carried, combat[["matchId", "timestamp", *combat_columns]],
        by="matchId", on="timestamp",
    )
    grid[combat_columns] = grid[combat_columns].fillna(0)
    extra = events.loc[events["type"].isin(["LEVEL_UP", "ITEM_PURCHASED"]), [
        "matchId", "timestamp", "eventId", "type", "participantId", "level",
    ]].drop_duplicates(["matchId", "eventId"])
    extra = extra.merge(players, on=["matchId", "participantId"], validate="many_to_one")
    extra["timestamp"] = extra["timestamp"].astype("int64")
    extra = extra.sort_values(["timestamp", "eventId"])
    side = extra["participant_team"].map({100: 1, 200: -1})
    extra["level_events"] = side.where(extra["type"].eq("LEVEL_UP"), 0)
    extra["purchases_diff"] = side.where(extra["type"].eq("ITEM_PURCHASED"), 0)
    counters = ["level_events", "purchases_diff"]
    extra[counters] = extra.groupby("matchId")[counters].cumsum()

    grid["frame_time"] = grid["frame_time"].astype("int64")
    at_frame = pd.merge_asof(
        grid[["matchId", "timestamp", "frame_time"]].sort_values("frame_time"),
        extra[["matchId", "timestamp", "level_events"]].rename(columns={"timestamp": "frame_time"}),
        by="matchId", on="frame_time",
    ).rename(columns={"level_events": "levels_at_frame"})
    grid = grid.merge(
        at_frame[["matchId", "timestamp", "levels_at_frame"]],
        on=["matchId", "timestamp"], validate="one_to_one",
    ).sort_values("timestamp")
    grid = pd.merge_asof(
        grid, extra[["matchId", "timestamp", *counters]], by="matchId", on="timestamp"
    )
    grid["carried_level_diff"] = grid["level_diff"]
    grid["level_diff"] += grid["level_events"].fillna(0) - grid["levels_at_frame"].fillna(0)
    grid["purchases_diff"] = grid["purchases_diff"].fillna(0)
    grid["carried_cs_diff"] = grid["cs_diff"]
    grid["blue_win"] = grid["winningTeam"].eq(100).astype(int)
    if event_replay:
        return grid, moments
    print(f"{len(grid):,} replay ticks, {len(extra):,} level-up and purchase events", flush=True)
    return grid


def design(data):
    result = data[FEATURES].copy()
    elapsed = (data["timestamp"] / 60_000 - 15) / 10
    result["time"] = elapsed
    for feature in DIFFS:
        result[f"{feature}_time"] = data[feature] * elapsed
    return result


def fit(features, outcomes):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(features, outcomes)


def fit_neural(features, outcomes):
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=0.01, batch_size=512, max_iter=120,
            learning_rate_init=0.001, tol=0.0001, n_iter_no_change=10, random_state=42,
        ),
    ).fit(features, outcomes)


def score(data, prediction):
    return {
        "frames": len(data),
        "matches": data["matchId"].nunique(),
        "brier": brier_score_loss(data["blue_win"], prediction),
        "log_loss": log_loss(data["blue_win"], prediction, labels=[0, 1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("riftmind_minute_results"))
    parser.add_argument("--neural", action="store_true")
    parser.add_argument("--local-matches", type=Path)
    parser.add_argument("--local-models", type=Path)
    args = parser.parse_args()
    if (args.local_matches is None) != (args.local_models is None):
        parser.error("--local-matches and --local-models must be supplied together")
    paths = sorted((args.dataset / "events").glob("region_*.parquet"))
    if len(paths) != 3:
        raise ValueError("Expected the three documented GPTilt regional splits")
    data = pd.concat([load_region(args.dataset, path) for path in paths], ignore_index=True)
    if data.duplicated(["matchId", "minute"]).any():
        raise ValueError("Match-minute overlaps between regional splits")

    prior = data.set_index(["matchId", "minute"])[DIFFS]
    keys = pd.MultiIndex.from_arrays([data["matchId"], data["minute"] - 5])
    changes = data[DIFFS] - prior.reindex(keys).to_numpy()
    data["has_prior"] = changes.notna().all(axis=1).astype(int)
    data[CHANGES] = changes.fillna(0).to_numpy()
    data = data.loc[data["minute"].between(5, 30)].copy()
    dates = data[["matchId", "gameStartTimestamp"]].drop_duplicates().sort_values("gameStartTimestamp")
    cuts = dates["gameStartTimestamp"].iloc[[len(dates) * i // 10 for i in (7, 8, 9)]].tolist()
    ends = cuts[1:] + [int(dates["gameStartTimestamp"].max()) + 1]
    predictions = []
    compared = ["time_aware", "per_minute"]
    if args.neural:
        compared.append("neural")
    for start, end in zip(cuts, ends):
        train = data.loc[data["gameStartTimestamp"].lt(start - 86_400_000)]
        test = data.loc[data["gameStartTimestamp"].between(start, end, inclusive="left")].copy()
        unified = fit(design(train), train["blue_win"])
        test["time_aware"] = unified.predict_proba(design(test))[:, 1]
        if args.neural:
            neural = fit_neural(design(train), train["blue_win"])
            test["neural"] = neural.predict_proba(design(test))[:, 1]
        test["per_minute"] = np.nan
        for minute, cohort in test.groupby("minute"):
            history = train.loc[train["minute"].eq(minute)]
            model = fit(history[FEATURES], history["blue_win"])
            test.loc[cohort.index, "per_minute"] = model.predict_proba(cohort[FEATURES])[:, 1]
        predictions.append(test)
        print(f"Test block: {test['matchId'].nunique():,} matches", flush=True)

    out = pd.concat(predictions, ignore_index=True)
    rows = []
    cohorts = [("all", out), ("between_anchors", out.loc[~out["minute"].isin(ANCHORS)])]
    cohorts.extend((str(minute), frame) for minute, frame in out.groupby("minute"))
    for label, frame in cohorts:
        for model in compared:
            rows.append({"cohort": label, "model": model, **score(frame, frame[model])})

    args.output.mkdir(parents=True, exist_ok=True)
    if args.local_models:
        local_ids = pd.read_csv(args.local_matches, usecols=["match_id"])["match_id"]
        local_models = joblib.load(args.local_models)
        comparable = out.loc[~out["matchId"].isin(local_ids) & out["minute"].isin(ANCHORS)]
        comparison = []
        for minute, frame in comparable.groupby("minute"):
            name = "logistic_with_level" if minute == 5 else "logistic_with_momentum"
            local = local_models[int(minute)][name]
            local_features = frame[local["features"]].copy()
            # The local dataset records towers lost; GPTilt features count towers taken.
            for feature in ["towers_diff", "towers_diff_change_5min"]:
                if feature in local_features:
                    local_features[feature] = -local_features[feature]
            local_prediction = local["model"].predict_proba(local_features)[:, 1]
            comparison.append({"minute": minute, "model": "local", **score(frame, local_prediction)})
            comparison.append({"minute": minute, "model": "time_aware", **score(frame, frame["time_aware"])})
        comparison = pd.DataFrame(comparison)
        comparison.to_csv(args.output / "local_comparison.csv", index=False)
        print(comparison.round(6).to_string(index=False))

    scores = pd.DataFrame(rows)
    scores.to_csv(args.output / "scores.csv", index=False)
    out[["matchId", "minute", "timestamp", "blue_win", *compared]].to_parquet(
        args.output / "predictions.parquet", index=False
    )
    model = fit(design(data), data["blue_win"])
    bundle_path = args.output / "time_aware.joblib"
    joblib.dump({"model": model, "features": list(design(data.head(1)).columns)}, bundle_path)
    loaded = joblib.load(bundle_path)
    assert np.isfinite(loaded["model"].predict_proba(design(data.head(5)))).all()
    if args.neural:
        neural = fit_neural(design(data), data["blue_win"])
        neural_path = args.output / "neural.joblib"
        joblib.dump({"model": neural, "features": loaded["features"]}, neural_path)
        restored = joblib.load(neural_path)
        probabilities = restored["model"].predict_proba(design(data.head(5)))[:, 1]
        assert np.isfinite(probabilities).all()
    print(scores.round(6).to_string(index=False))


if __name__ == "__main__":
    main()






