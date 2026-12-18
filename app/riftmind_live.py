"""Serve the local live RiftMind beta using snapshots written by the collector."""

import argparse
from bisect import bisect_right
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time

import joblib
import pandas as pd

from riftmind_minute import DIFFS, design

PAGE = Path(__file__).with_name("replay") / "live.html"


def estimate(rows, bundle):
    latest = rows[-1]
    seconds = latest["t"]
    result = {"seconds": seconds, "blue": None, "status": "collecting"}
    if latest.get("blue_win") in (0, 1):
        return {**result, "status": "ended", "winner": latest["blue_win"]}
    if not 300 <= seconds <= 1800:
        return result
    history = [row["t"] for row in rows]

    def prior(window):
        target = seconds - window
        index = bisect_right(history, target) - 1
        if index >= 0 and target - history[index] <= 10:
            return rows[index]
        return None

    previous = prior(300)
    inputs = {"timestamp": seconds * 1000, "has_prior": int(previous is not None)}
    for name in DIFFS:
        inputs[name] = latest[name]
        inputs[f"{name}_change_5min"] = latest[name] - previous[name] if previous else 0

    features = design(pd.DataFrame([inputs]))
    for window in (30, 120):
        previous = prior(window)
        for name in DIFFS[1:]:
            features[f"{name}_change_{window}s"] = latest[name] - previous[name] if previous else 0
    probability = bundle["model"].predict_proba(features[bundle["features"]])[0, 1]
    return {**result, "blue": float(probability), "status": "live"}


def load_state(captures, bundle):
    files = list(captures.glob("*.jsonl"))
    if not files:
        return {"status": "waiting"}
    newest = max(files, key=lambda path: path.stat().st_mtime)
    if time.time() - newest.stat().st_mtime > 30:
        return {"status": "waiting"}
    content = newest.read_text(encoding="utf-8")
    lines = content.splitlines()
    if not content.endswith("\n"):
        lines = lines[:-1]
    if not lines:
        return {"status": "waiting"}
    rows = [json.loads(line) for line in lines]
    return estimate(rows, bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    captures = root / "riftmind_live_capture"
    bundle = joblib.load(root / "riftmind_halfminute_results/recent_events.joblib")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                content = PAGE.read_bytes()
                media = "text/html; charset=utf-8"
            elif self.path == "/state":
                content = json.dumps(load_state(captures, bundle)).encode()
                media = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", media)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"RiftMind beta: http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
