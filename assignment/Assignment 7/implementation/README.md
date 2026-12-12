# Assignment 7 · Naïve Bayes SimBot

This controller classifies the robot’s next action with categorical Naïve Bayes. On every tick it reads all eight IR sensors and the smell bearing, bins the nine values, scores the four worksheet actions, and executes the MAP action. Data collection and evaluation helpers are separate; the runtime has no steering or recovery override. The local course folder calls this Assignment 7; the PDF cover labels it Assignment 8.

## Run

macOS:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements_macos.txt
.venv/bin/python assignmentNB.py --seed 11 --actions 5000
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements_windows.txt
.venv\Scripts\python assignmentNB.py --seed 11 --actions 5000
```

These commands use the worksheet start and fixed initial food. Add `--random-food` to randomize the initial food position. The runner loads `data/history_all.csv` by default. `--metrics-output result.jsonl` saves a run summary, and `--progress-every 1000` prints cumulative food and collision counts.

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

The controller fits [`data/history_all.csv`](data/history_all.csv) at launch. It
uses all **8,871 rows** from the supplied `history_b127.csv` in their original
order. The import preserves the raw sensor readings, action pairs and source
metadata. The loader validated every row fingerprint.

| Action | Forward | Backward | Left | Right |
| --- | ---: | ---: | ---: | ---: |
| Rows | 4,524 | 2 | 26 | 4,319 |

The limited backward and left examples constrain what the classifier can learn
about those actions. Training still uses the lecture's empirical class priors
and m-estimate with `m=1`.

SHA-256: `08bfa5349b36d025cacd77e9035ef4d913a00111ddb781c94e26d81473a05d1f`.

## Paired simulator check

Each history trained the same classifier. Each pair used the same map, start,
heading and initial food mode for **5,000 actions**. The table reports the
simulator's food and collision counters.

| Scenario (seed, position, heading) | Previous history food / hits | New history food / hits |
| --- | ---: | ---: |
| Worksheet, fixed food (11, (20, 560), 0°) | 7 / 0 | 32 / 0 |
| Random food (445743, (20, 560), 0°) | 24 / 0 | 5 / 4,262 |
| Random food (73621, (20, 560), 0°) | 26 / 0 | 0 / 0 |
| Random food (59061, (340, 250), 90°) | 0 / 4,945 | 0 / 0 |
| Random food (59062, (330, 500), 180°) | 3 / 0 | 10 / 0 |
| Random food (59063, (680, 300), 270°) | 0 / 0 | 24 / 0 |
| **Total across six scenes** | **60 / 4,945** | **71 / 4,262** |

No repeating pose was detected in the new worksheet run. The new history still
produced repeating poses in four of the six scenes and collided repeatedly in
seed 445743. This is a small diagnostic check, including prior demo seeds.

## Verification

On macOS with Python 3.11 and Kivy 2.3.2, all 82 Assignment 7 tests passed.
The paired check ran directly on the original Kivy simulator objects and
physics. The evaluation helper bypasses the timed GUI loop.

```sh
python -m unittest discover -s tests
python evaluate_live.py --actions 5000
```

The evaluator uses development scenes by default. To reproduce the table, pass
`--scenes` with the listed seeds, positions, headings and food modes and
`--compare-data` with the previous 17,309-row history from Git.
