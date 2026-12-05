# Assignment 7 · Naïve Bayes

The assignment uses eight IR readings and one smell-bearing input, categorical conditional probability tables, and direct maximum a posteriori (MAP) selection among forward, backward, left, and right. The PDF diagram places the central smell sector at **±10°**. The course folder calls this Assignment 7; the PDF cover says Assignment 8.

The implementation, simulator, training history, and platform instructions are in the [cpe-aml Assignment 7 branch](https://github.com/Palapluem/cpe-aml/tree/assignment-7-nb/asm-7_PyNBSimbot). It uses the assignment's four WASD command pairs, empirical class priors, categorical likelihoods, and Laplace smoothing `α = 1`. Every movement command in the runner is the highest-scoring Naïve Bayes action; there is no steering override.

The current history contains **14,652 records from the previous assignment** and **988 manually recorded Assignment 7 actions**. On 40 paired simulator scenes × 5,000 actions, the assignment-faithful MAP runner collected **1 food** and recorded **39,647 collisions**; 25 scenes remained stationary for at least 1,000 actions. A smoothing screen (`α = 0.1–10`) on 12 new scenes produced the same trajectory at every value, so the lecture's `α = 1` remains appropriate. This is a real performance limitation of the current data/model and is not hidden by earlier hybrid recovery results. More verified, varied WASD demonstrations are needed before claiming reliable food seeking.

See the [implementation README](https://github.com/Palapluem/cpe-aml/blob/assignment-7-nb/asm-7_PyNBSimbot/README.md) for commands and the [research and evaluation plan](PLAN.md) for the work history and detailed evidence.
