# Assignment 7 · Naïve Bayes SimBot

> Public review snapshot copied from the private `cpe-aml` branch `assignment-7-nb` at commit `6129e9a`. It includes the A7 controller, simulator, tests, requirements, canonical training history, and the five manually recorded source sessions. Generated auto-session logs, virtual environments, and experiment scratch files are excluded.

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

The runner loads `data/history_all.csv` by default. `--metrics-output result.jsonl` saves a run summary, and `--progress-every 1000` prints cumulative food and collision counts.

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

`data/history_all.csv` is reproducibly assembled from the previous-assignment sensor/action history and five manually recorded A7 WASD sessions:

- A4 source: **14,652 rows**.
- A7 manual sessions: **988 rows**.
- Total: **15,640 rows**; F/B/L/R counts **9,323 / 1,250 / 2,426 / 2,641**.
- SHA-256: `0302ccca047280e021d445fdfc2f9e3d37d60eed543fd1bdeb0e442605b11d9a`.

Rebuild it with:

```sh
.venv/bin/python combine_histories.py --input-file data/history_from_a4.csv --input-dir data/sessions --output data/history_all.csv
```

The merger validates the four legal action pairs, records session/source hashes, and rejects duplicate session IDs or recordings. Scripted teacher behavior is collection-only; it is not part of the live controller.

## Evaluation and limits

`data/history_all.csv` is the current submission history: 14,652 rows from A4 plus 988 manually recorded A7 rows (F/B/L/R = **9,323/1,250/2,426/2,641**; SHA-256 `0302ccca047280e021d445fdfc2f9e3d37d60eed543fd1bdeb0e442605b11d9a`). The smell center bin is **20° wide (−10° to +10°)**, as shown by the assignment; the encoder and boundary tests now use that width.

The latest paired run used 20 new scenes × 5,000 actions (100,000 actions per policy), with fixed and randomized food placements across four start positions. On the original simulator with `m=1` and direct MAP, the current history produced **1 food and 9,895 collisions**; all 20 scenes had a pose cycle and 12/20 had a stationary tail lasting at least half the run. This is far below the desired demonstration performance.

A separate sensitivity screen used the A7 Python 3.11 / Kivy 2.3.2 environment, the corrected ±10° smell bin, 12 paired scenes × 3,000 actions, and `m = 1, 2, 3, 5`. All four settings produced the same result: **1 food, 0 collisions, pose cycles in 12/12 scenes, and long stationary tails in 6/12**. Training on the A4 history alone matched the combined A4+A7 history on those scenes. These are diagnostic screens, not a passing demonstration. Earlier higher-food `m=2` numbers used the incorrect ±20° center bin and an older history file; they are not evidence for the corrected assignment model.

Changing the prior exponent to `0.5` was also rejected: on a separate 20-scene paired run, food rose from **2 to 8** while collisions rose from **4,926 to 9,900**, and pose cycles from **19/20 to 20/20**. That trade-off did not pass the motion guardrail.

Senior-guidance data were screened as training examples, while keeping the submitted controller pure NB:

- Six A7 sensor-guided teacher sessions recorded 77 foods and 0 collisions in 12,000 actions. The teacher uses temporal escape memory, so its strong run is not an NB result. After binning, 468/1,551 teacher states had conflicting labels; the remaining 1,083 consistent states represented 4,019 rows.
- Adding one row per consistent state did not change food or collision totals on an 8-scene × 3,000-action development screen and increased long stationary tails from 4/8 to 7/8.
- Adding all 4,019 consistent rows raised food from 0 to 5, but collisions rose from 2,953 to 8,355, and stationary tails from 4/8 to 8/8. Rejected.
- An A5 ANN teacher pilot, quantized to the four A7 actions, selected Forward on 97–98% of actions and recorded 0–1 food with 7,128–7,524 collisions per 8,000 actions. Rejected as a data source.

A source-weighting screen kept the same nine inputs, four actions, `m=1`, and direct-MAP decision rule, changing only the relative contribution of A4 and A7 rows during probability estimation. A development sweep rejected 50% A7 mass because collisions rose. The 20% and 35% settings were then checked on 20 fresh mixed-start scenes × 3,000 actions: both produced 2 foods, matching the unweighted model. At 35% A7 mass, collisions fell from 29,537 to 20,652 (paired mean change −444.25 per scene; bootstrap 95% CI −889.2 to −0.4), but every scene still entered a pose cycle. This is an exploratory weighted-NB estimate, not the submitted model: it did not increase food, and the assignment's exact acceptance of weighted counts needs senior review.

A separate NB-rollout self-labeling candidate added 32,000 rows to the canonical history (47,640 total). On 20 fresh mixed-start scenes × 5,000 actions, it collected **16 foods versus 0** for the unweighted history, but collisions rose from **54,437 to 56,466** (paired mean change +101.45 per scene; bootstrap 95% CI −1,310.3 to +1,465.6). Pose cycles remained 20/20; long stationary tails increased from 13/20 to 17/20. Keeping only one consistent example per rollout state did not resolve the trade-off on the follow-up development screen. This self-labelled candidate is not promoted: food improved, but the collision point estimate and stationary-tail rate worsened, and it still loops in every scene.

No tested candidate passed the food and stability checks, so `history_all.csv` remains unchanged. These results do not establish parity with the nine peer videos; their seeds and training histories are unavailable for a matched comparison. The assignment does not specify a numeric food target, and the current evidence does not support claiming 40 foods or a reliable pass-level result.

## Verification

- `.venv/bin/python -m unittest discover -s tests -v`
- `.venv/bin/python -m compileall -q assignmentNB.py collect_history.py combine_histories.py evaluate_live.py evaluate_offline.py motion_metrics.py naive_bayes.py pysimbotlib tests`
- All **81 unit tests** pass, including the worksheet sensor example and ±10° smell-bin boundaries. The paired NB evaluation ran headless on macOS with Python 3.11 and Kivy 2.3.2; Windows GUI execution has not been verified.
