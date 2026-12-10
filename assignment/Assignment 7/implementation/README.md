# Assignment 7 · Naïve Bayes SimBot

This controller classifies the robot’s next action with categorical Naïve Bayes. On every tick it reads all eight IR sensors and the smell bearing, bins the nine values, scores the four worksheet actions, and executes the MAP action. Data collection and evaluation helpers are separate; the runtime has no steering or recovery override. The local course folder calls this Assignment 7; the PDF cover labels it Assignment 8.

## Run

macOS:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements_macos.txt
.venv/bin/python assignmentNB.py --seed 445743 --random-food --actions 3800
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements_windows.txt
.venv\Scripts\python assignmentNB.py --seed 445743 --random-food --actions 3800
```

The commands use a selected demonstration seed with randomized initial food. For the worksheet start and fixed initial food, use `--seed 11 --actions 5000` without `--random-food`. The runner loads `data/history_all.csv` by default. `--metrics-output result.jsonl` saves a run summary, and `--progress-every 1000` prints cumulative food and collision counts.

## Classifier

| Item | Configuration |
|---|---|
| Inputs | `ir0`–`ir7` and `angle` (nine binned sensors) |
| IR bins | `C [0,10)`, `N [10,25)`, `M [25,50)`, `F [50,75)`, `L [75,100]` |
| Smell bins | `C [-10°,10°]` (20° total); `L (-45°,-10°)`; `R (10°,45°)`; `A (-90°,-45°]`; `Z [45°,90°)`; `B` otherwise |
| Actions | Forward `(0,5)`, Backward `(0,-5)`, Left `(-5,0)`, Right `(5,0)` |
| Decision | `argmax_a [log P(a) + Σ_j log P(x_j | a)]` |
| CPT estimate | Lecture m-estimate, `m=1`: `(n + m/K) / (N + m)` |

The model uses empirical action priors and one conditional probability table per sensor. Log scores prevent underflow. No food coordinates, previous actions, or simulator state enter the prediction.

## Training history

The controller fits `data/history_all.csv` at launch. We combined earlier A4 and A7 histories with new sensor and action observations recorded in the A7 simulator. For the new observations, a collection policy executed one of the four worksheet commands from varied legal start positions and headings. The training import retains raw sensor readings and action labels.

The selected history contains **17,309 training rows**: 10,165 from sensor-guided sessions, 6,927 from varied-pose trials, 204 from A4 and 13 from manual A7 sessions. The two sampled history subsets share 3,025 records, which receive two counts. The CSV has **14,284 distinct recorded actions** by source file, action index and row fingerprint. F/B/L/R counts are **5,377 / 8 / 44 / 11,880**. The class imbalance still favors right turns.

SHA-256: `c687887b64dfc5c9d99dbf9dd4b908df9028ad8449fa44a38dfbb563cca5f2ba`.

## Results on macOS

| Scene | Actions | Previous food / hits | Updated food / hits | Eats following a half turn near food, previous → updated |
|---|---:|---:|---:|---:|
| Worksheet start, seed 11 | 3,800 | 7 / 2,114 | **7 / 0** | 2 → 0 |
| Selected demo, seed 445743 | 3,800 | 15 / 1,649 | **24 / 0** | 0 → 0 |
| Earlier demo, seed 73621 | 3,800 | 26 / 0 | **26 / 0** | 4 → 4 |
| Fresh paired scenes, 20 × 5,000 actions | 100,000 per model | 77 / 32,965 | **98 / 23,736** | 15 → 7 |

A half turn means 36 consecutive turns in the same direction within 50 units of food. The demo used to verify the GUI ate 24 items with at most nine consecutive turns near food. It stopped finding food after action 3,159 and began a repeating turn at action 3,241. The worksheet start ate seven items by action 1,046 and eventually repeated a turn as well.

In the fresh scenes, the mean number of turns near food per successful approach fell from 16.9 to 7.7. Food is the simulator's raw counter, including one overlap event for the previous history and two for the updated history. Both models eventually repeated a pose in all 20 scenes. The paired 95% bootstrap intervals for mean food and hit changes were [−0.30, +2.70] and [−1,524.50, +575.20] per 5,000 actions. Results vary with the scene.

The follow-up recordings started from positions where the robot looped. Some training subsets found more food and reduced collisions, but still turned too often near food. Other subsets reduced full turns and ate less or collided more. The default CSV uses the history reported in the table above.

### Class-balance screening

A later paired screening used 25 scenes (one worksheet start and 24 randomized starts), with 5,000 actions per scene. The current history recorded 184 foods and 7,246 collisions. A balanced A4+A7 sample with 1,230 rows per action recorded 35 foods and 57,324 collisions; an A4-only sample with 1,222 rows per action recorded 9 foods and 4,904 collisions. A teacher-relabeled, unique-state sample with 138 rows per action recorded 14 foods and no collisions. Every candidate repeated a pose in all 25 scenes. None replaced the current history. These scenes were reused while screening candidates, so the results are not an untouched final holdout.

## Verification

- `.venv/bin/python -m unittest discover -s tests` passed all 82 tests on macOS.
- Simulator results use Python 3.11 and Kivy 2.3.2. The demo ran in the Kivy GUI. The paired evaluation used the same simulator physics without the timed GUI loop.
- The metrics log counts same-direction runs of at least 36 or 72 turn commands as half or full turn streaks. Each uninterrupted run counts once per threshold regardless of its duration. The existing near-food count uses the 50-unit threshold.
