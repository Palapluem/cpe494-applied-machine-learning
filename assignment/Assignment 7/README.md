# Assignment 7 · Naïve Bayes

The assignment asks for eight IR readings and one smell-angle input, categorical conditional probability tables, and direct MAP selection among forward, backward, left, and right. The course folder calls this Assignment 7; the PDF cover says Assignment 8.

The implementation, simulator, training data, and platform run instructions are in the [cpe-aml Assignment 7 branch](https://github.com/Palapluem/cpe-aml/tree/assignment-7-nb/asm-7_PyNBSimbot). It uses Laplace smoothing `α = 1`, log scores, and the four action pairs from the assignment. The current training file combines the previous-assignment history with recorded A7 WASD sessions.

A fresh direct-MAP evaluation on 16 paired scenes × 5,000 actions collected **0 foods and recorded 4,973 collisions**; 8/16 scenes remained stationary for at least 1,000 actions. The macOS GUI direct-MAP run at seed 11 also collected **0 foods**. This is still the default, assignment-faithful mode, and its food-seeking result is weak.

An optional sensor-guided recovery mode is available for a hybrid demonstration; it switches after a repeated action cycle, three consecutive collisions, or a confined window. A paired 40-scene threshold comparison (5,000 actions per scene) produced:

| Recovery turn threshold | Foods (mean ± SD / 5,000 actions) | Collisions | Confined windows |
|---:|---:|---:|---:|
| 10° | **1,504 (37.60 ± 11.80)** | 34 | **15,620** |
| 15° | 1,440 (36.00 ± 12.51) | 31 | 26,053 |
| 20° | 1,464 (36.60 ± 11.62) | **28** | 23,531 |

The 10° setting is the hybrid recovery default: it produced 40 more foods and 7,911 fewer confined windows than 20°, with six additional collisions over 200,000 actions. The paired food difference was small and uncertain (approximate 95% interval: −2.82 to +4.82 foods per scene). In the seed-11 GUI run, the hybrid collected **41 foods / 1 collision**; Naïve Bayes selected the first **17 actions**, and recovery selected the remaining **4,983**. Do not present hybrid performance as Naïve Bayes-only. The five peer videos show a mean of **31.2 foods and 42.6 collisions per approximately 5,001 actions**, but starts are unpaired and their full models are unavailable.

The 15,640-row training file includes 988 A7 actions recorded in five keyboard sessions and 14,652 A4 rows. The A4 snapshot matches byte-for-byte with the archived source at commit [`f48f040`](https://github.com/Palapluem/cpe-aml/blob/f48f0403f8037a1bab19afc9916d07db4306287a/asm-4_PyLifeSimbot/archive/history_all.csv); `history_all.csv` was not changed or synthetically relabeled. See the [implementation README](https://github.com/Palapluem/cpe-aml/blob/assignment-7-nb/asm-7_PyNBSimbot/README.md) and the [research and evaluation plan](PLAN.md) for methodology, results, and limitations.
