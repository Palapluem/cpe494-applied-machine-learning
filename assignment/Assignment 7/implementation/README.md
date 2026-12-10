# Assignment 7 · Naïve Bayes SimBot

This controller classifies the robot’s next action with categorical Naïve Bayes. On every tick it reads all eight IR sensors and the smell bearing, bins the nine values, scores the four worksheet actions, and executes the MAP action. Data collection and evaluation helpers are separate; the runtime has no steering or recovery override. The local course folder calls this Assignment 7; the PDF cover labels it Assignment 8.

## Run

macOS:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements_macos.txt
.venv/bin/python assignmentNB.py --seed 73621 --random-food --actions 3800
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements_windows.txt
.venv\Scripts\python assignmentNB.py --seed 73621 --random-food --actions 3800
```

The commands use a fixed demonstration seed. For the worksheet start and fixed initial food, use `--seed 11 --actions 5000` without `--random-food`. The runner loads `data/history_all.csv` by default. `--metrics-output result.jsonl` saves a run summary, and `--progress-every 1000` prints cumulative food and collision counts.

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

A sensor-guided teacher drove the A7 simulator using the four worksheet commands. We recorded the eight IR distances, smell bearing, and executed command for each action. The new collection contains 90,000 actions across 30 episodes of 3,000 actions, with different starts, headings and food seeds. We marked segments that reached food within 600 actions so we could sample those separately.

The final CSV contains **7,022 observed actions** across 1,839 distinct binned sensor states:

| Source | Rows |
|---|---:|
| New A7 teacher sessions | 634 |
| Earlier A7 teacher sessions | 6,171 |
| A4 history | 204 |
| Manual A7 sessions | 13 |

We selected original rows by source, action and sensor category. In particular, we reduced forward examples with near front readings and reduced conflicting left/right and forward/backward tendencies using different action sampling rates. The final class counts are **F=3,808, B=5, L=10, R=3,199**. Every selected row contributes one count to the prior and CPTs. The class counts are intentionally uneven, and the robot favors right turns. Session IDs, original action indices and collection modes are stored in the CSV. Row and session hashes describe the selected records. Training starts directly from that CSV on launch.

Training history SHA-256: `6503e34d8187c662f4b5acfd071971cccc88ce814d5a5aa0d7c267cc1bfe8e30`.

## Results

| A7 scene | Actions | Previous history, food / hits | Curated history, food / hits |
|---|---:|---:|---:|
| Demo, seed 73621, randomized initial food | 5,000 | 0 / 4,968 | **26 / 0** |
| Worksheet start, seed 11, fixed initial food | 5,000 | 0 / 0 | **7 / 3,314** |
| 20 separate scenes (5 fixed initial food, 15 randomized), totals | 100,000 | 0 / 24,758 | **92 / 51,580** |

The documented 3,800-action demo command produced **26 foods and zero collisions** in the macOS Kivy GUI. The full 5,000-action episode reached 26 foods by action 3,735 and began a repeating right turn at action 3,801. The Kivy runner also reproduced the worksheet-start result. The worksheet start reached seven foods by action 1,557, then hit the same obstacle repeatedly. No demo food was counted from a respawn that already overlapped the robot.

On the 20 separate scenes, the curated history gained 4.6 foods per 5,000 actions on average (paired bootstrap 95% CI +2.5 to +7.1). Two of the 92 food events occurred on actions that began with an overlap. Collision counts increased and all 20 scenes still entered a pose cycle. The demo seed was used during development and illustrates a successful run. Food and motion vary across starts.

## Verification

- `.venv/bin/python -m unittest discover -s tests` passed all 81 tests on macOS.
- The simulator runs used Python 3.11 and Kivy 2.3.2.
