# Assignment 7 · Naïve Bayes

The [assignment brief](<AML Assignment 07 NB 2026.pdf>) asks students to collect SimBot sensor readings and movement commands, build Naïve Bayes conditional probability tables, and use the highest-scoring action to control the robot. The document's cover calls the task Assignment 8; the course folder and filename call it Assignment 7.

The group implementation, run instructions, training histories, and evaluation records are in the private [cpe-aml Assignment 7 branch](https://github.com/Palapluem/cpe-aml/tree/assignment-7-nb/asm-7_PyNBSimbot). In the shared local workspace, that repository is at `assignment/cpe-aml/asm-7_PyNBSimbot`.

The robot discretizes eight IR distances and one smell bearing, fits categorical probabilities from the history, and selects among forward, backward, left, and right. The implementation uses Laplace smoothing with `alpha=1` and log scores for the MAP decision. The supplied [Lecture 7 materials](<../../lecture/Lecture 7_Naïve Bayes Classifier/>) explain the underlying Bayes classifier.

`python assignmentNB.py` loads the tested stability history by default and prints the path at startup. Use `--data data/history_all.csv` to replay the recorded-history baseline. The GUI summary and evaluator report the same turning counters.

`--policy assisted` is a separate motion demo. It uses the same Naïve Bayes model and adds geometry-based recovery for repeated turns and blocked moves. The default `map` policy implements the assignment's direct decision rule.

The archived A4 `history_all.csv` contains 14,652 rows compatible with the A7 commands. Training on that file alone stalls in simulator tests. The bundled stability history uses scripted examples, so the source of the chosen submission history still needs to be established separately from the MAP implementation. [Prior-history audit](https://github.com/Palapluem/cpe-aml/blob/assignment-7-nb/asm-7_PyNBSimbot/evidence/motion/README.md#direct-map-with-archived-assignment-history)

The current stability experiment adds scripted demonstrations near states where the earlier model became stuck. Across 60 paired scenes of 5,000 actions, food collected rose from **297 to 1,130**, and scenes with food after action 2,500 rose from **2 to 45**. Both profiles had collisions in two scenes. The [experiment report](https://github.com/Palapluem/cpe-aml/blob/assignment-7-nb/asm-7_PyNBSimbot/evidence/stability/README.md) includes the test conditions, run records, and remaining failure cases.

The motion study measures long turns near food as well as food and collisions. Its follow-up tested three fixed recipes on separate sets of 60 paired scenes. The forward-alignment trial reduced near-food turns per successful pickup from **18.65 to 10.56**. A recovery trial reduced 180° turning streaks from **214 to 121**, but the trial recipes increased collisions across the full set of starts. The stability profile remains the recommended run. [Motion study and replay instructions](https://github.com/Palapluem/cpe-aml/blob/assignment-7-nb/asm-7_PyNBSimbot/evidence/motion/README.md)

The brief asks for `history_all.csv` from a previous assignment. The origin of some existing WASD rows has not been established, and the stability profile also contains scripted examples. Confirm the data source before submission. [Research plan and development history](PLAN.md)
