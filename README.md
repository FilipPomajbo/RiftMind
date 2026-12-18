# RiftMind

RiftMind estimates the Blue team's chance of winning a League of Legends match. It uses draft picks and player history before the match, then tracks how the odds change as the game unfolds.

| Directory | Contents |
| --- | --- |
| [app](app/) | Beta dashboard, local match collector and trained model |
| [pregame](pregame/) | Draft analysis, player form and champion experience |
| [live_models](live_models/) | In-game prediction experiments, calibration and evaluation results |

## Experimental results

**Gold plus team statistics scored best at all five checkpoints.** The biggest open question is how much a sequence model can learn early in close games. These results measure the offline experiments in [live_models](live_models/) and [pregame](pregame/). The beta dashboard uses a separate recent-events model.

The Brier score averages the squared difference between the predicted Blue win probability and the outcome (1 for a win, 0 for a loss). Lower is better. Always predicting 50% scores 0.25.

### How much does the scoreboard tell us?

![Brier scores for four approaches on the same games from minute 5 to 25](docs/figures/live.png)

The chart follows **the same 13,952 games** that lasted beyond minute 25. The combined model barely beat 50% at minute 5 (0.24666), then reached 0.13423 at minute 25. At minute 5, including shorter games produced a much better score of 0.22719. Selecting only long games changes how hard the early prediction looks.

The table includes **every eligible game at each minute**. Stats means Blue minus Red differences in CS including jungle CS, kills, towers and dragons. Each row compares all models on identical games.

| Minute | Games | Gold | Stats | Gold + stats |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 19,749 | 0.22777 | 0.22847 | **0.22719** |
| 10 | 19,683 | 0.19933 | 0.19861 | **0.19619** |
| 15 | 19,630 | 0.17017 | 0.16861 | **0.16548** |
| 20 | 17,703 | 0.15335 | 0.15442 | **0.14820** |
| 25 | 13,952 | 0.14026 | 0.14585 | **0.13423** |

Stats alone slightly outperformed gold alone at minutes 10 and 15. Adding gold to stats reduced Brier by 0.00127 at minute 5 and 0.01162 at minute 25. This makes the stats model a useful benchmark when exact team gold is unavailable. A future neural network should compete against a baseline with the same inputs.

The evaluation used five chronological test blocks with a one-day training gap. Filtering out games that had already ended removed 1,147 minute-25 snapshots. The combined score rose from 0.12430 to 0.13423 after that correction, showing how finished games inflated apparent performance. [Full results by cohort](live_models/live_paired_brier.csv)

### Can players trust an 80% forecast?

![Observed Blue win rates with 95% Wilson intervals and mean forecasts in the 75–85% band](docs/figures/calibration.png)

Dots show actual win rates. Dark ticks show mean forecasts. The vertical lines show pointwise 95% Wilson intervals, assuming independent games within each group. Each model selects its own games in the 75–85% band.

At minute 25, the combined model averaged **80.4%** and Blue won **81.5%** (1,003 of 1,230). The stats model averaged **80.2%** and Blue won **80.9%** (1,133 of 1,400). At all five checkpoints, both mean forecasts fell within their observed intervals. This supports the estimates around 80%, while other probability ranges need their own checks.

Master and Diamond accounted for 16,650 of 19,749 games. At minute 25, the stats model's 75–85% band contained 822 Master games and 355 Diamond games. Every other rank had fewer than 100 games in that band. More lower-rank matches would make those estimates more precise. [Calibration by rank and probability band](live_models/live_calibration_by_rank.csv)

### Does champion history improve pregame predictions?

![Paired bootstrap intervals cross zero for all three pregame feature comparisons](docs/figures/pregame.png)

[The pregame experiment](pregame/compare_pick_history.py) trained on 6,402 games completed before the test period and evaluated 1,610 later games. The baseline used the training set's Blue win rate.

| Pregame inputs | Brier score |
| --- | ---: |
| Training win rate | 0.249961 |
| Draft and recent role performance | 0.249333 |
| Add games played on the chosen champion | 0.249210 |
| Also add prior kills, deaths and assists on that champion | **0.248996** |

The full model reduced Brier by **0.000337** relative to draft and form. The paired 95% bootstrap interval ran from **−0.000130 to +0.000768** (5,000 resamples of test games). The gain also changed sign across earlier time blocks. The evidence is too weak to count on a consistent improvement.

Only 15.4% of player slots had prior K/D/A data on that champion, and just 2.3% had five or more games. A useful follow-up is to measure whether richer histories improve early-game predictions on a fresh test period.

## Run the beta on Windows

Open PowerShell in the repository root and set up Python 3.11.

```powershell
python3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Set-Location app
python riftmind_capture.py --probe
```

During an active match, run `python riftmind_capture.py` in that terminal. The collector saves snapshots every five seconds in `app/riftmind_live_capture/`. Leave it running and open a second PowerShell window in the repository root.

```powershell
.\.venv\Scripts\Activate.ps1
Set-Location app
python riftmind_live.py
```

Open [the local dashboard](http://127.0.0.1:8765). The server uses `replay/live.html` and the bundled `riftmind_halfminute_results/recent_events.joblib` model.

To train a separate time-aware model, run `python riftmind_minute.py C:\data\dataset` from `app/`. The dataset directory must contain `events/region_*.parquet`. The training script writes `riftmind_minute_results/time_aware.joblib`.

## Reproduce the offline experiments

Activate the virtual environment and place the input files beside the scripts in each directory. The repository includes aggregate results. Raw datasets and individual match predictions stay local.

### In-game win probability

In `live_models/`, provide `matches.csv`, `processed_summoner_data.csv` and `intervals.csv`. Skip the first command if you already have `matches_10min.csv`.

```powershell
python build_10min.py
python live_paired_cohorts.py
python live_calibration.py
```

The paired evaluation runs `train_live_curve.py` and saves predictions for each match and minute. It uses five chronological test blocks with a one-day gap between training and evaluation. Each snapshot must precede the end of its match.

Other scripts explore rank effects, mid-lane matchups and walk-forward evaluation.

### Pregame predictions

In `pregame/`, start with `game_metadata.csv` and `game_players_stats.csv`.

```powershell
python prepare_drafts.py
python build_player_history.py
python compare_pick_history.py
```

The comparison uses `drafts.csv` and `player_history.csv` to measure how player form, champion experience and past kills, deaths and assists affect predictions. The older dashboard prototype is in `pregame/riftmind_live.py`.

## Riot API credentials and local data

Offline evaluation and calibration run on local files. For scripts that call the Riot Developer API, set the key in the current PowerShell 7 session with a masked prompt.

```powershell
$env:RIOT_API_KEY = Read-Host "Riot API key" -MaskInput
```

Run `Remove-Item Env:RIOT_API_KEY` when finished. Keep credentials, match captures, player profiles and caches out of version control. Review `git status --short` before committing.

## Model roadmap

### Phase 1 — Neural network for live win probability

Train a neural network on sequences of match snapshots to estimate how Blue's chances change throughout the game. Test whether the order and timing of events help the model distinguish situations that look similar on the scoreboard. For example, two teams might have the same gold lead at minute 20, but one just won a fight while the other has been losing ground.

Compare the network with the current model at identical timestamps in later, unseen matches. Check both Brier score and calibration, especially around team fights and major objectives.

### Phase 2 — In-game coaching assistant

Once the prediction model has been evaluated, build an assistant that answers two questions during a match.

- **What should I build next?** Recommend an item or component based on the player's champion, current build, available gold and the threats on the opposing team.
- **What should I do now?** Suggest a next move, such as recalling to spend gold, collecting a wave or preparing for a dragon fight. Explain which details of the current game make that option useful.

Evaluate the advice separately by reviewing decisions in recorded matches. A win probability alone cannot tell us which action would improve the player's chances.

### Experiments supporting the roadmap

1. **Verify live inputs.** Replay recorded matches and check when CS, kills, towers and dragons become available for each team. Use the model without gold as the starting point. Test the gold-based version if the client reliably provides both teams' totals.
2. **Test more frequent updates.** Compare the beta's recent-event model with the five-minute benchmarks on the same matches at the same timestamps. Then evaluate predictions every 30 seconds to see how quickly they respond to fights and objectives.
3. **Improve early-game estimates.** Test whether adding a pregame probability based on draft and player history improves predictions in the first ten minutes. Build each player's history from games completed before the current match began.
4. **Check calibration across ranks and patches.** Collect more games from ranks with limited coverage. Check whether teams given an 80% chance actually win about eight times out of ten. Fit any calibration adjustment on earlier games and evaluate it on a later, untouched period.

Before replacing the beta model, compare Brier scores and calibration on the same held-out matches. Report results by game minute and rank, including sample sizes.
