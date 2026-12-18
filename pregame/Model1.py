from pathlib import Path
import pandas as pd

folder = Path(__file__).resolve().parent

for filename in ["game_players_stats.csv", "game_metadata.csv"]:
    sample = pd.read_csv(folder / filename, nrows=3)
    print(f"\n{filename}")
    print(sample.columns.tolist())
    print(sample.to_string(index=False))