# Assignment 7 · Naïve Bayes

The assignment asks for eight IR readings and one smell-angle input, categorical conditional probability tables, and direct MAP selection among forward, backward, left, and right. The course folder calls this Assignment 7; the PDF cover says Assignment 8.

The implementation, simulator, training data, and platform run instructions are in the [cpe-aml Assignment 7 branch](https://github.com/Palapluem/cpe-aml/tree/assignment-7-nb/asm-7_PyNBSimbot). It uses Laplace smoothing `α = 1`, log scores, and the four action pairs from the assignment. The current training file combines the previous-assignment history with recorded A7 WASD sessions.

A fresh paired evaluation of the current direct-MAP model used 20 scenes × 5,000 actions. It recorded **1 food and 24,681 collisions / 100,000 actions**. A full 5,000-action macOS GUI run at seed 11 completed without a crash but collected **0 foods** and stayed at its starting position. The five available peer videos show a mean of **31.2 foods and 42.6 collisions per approximately 5,001 actions**. The videos do not expose the peers' complete run-time code or training histories, so their results cannot be reproduced from the clips alone.

The project is runnable and its data rebuilds deterministically, but the measured controller result remains well below the examples. See the [implementation README](https://github.com/Palapluem/cpe-aml/blob/assignment-7-nb/asm-7_PyNBSimbot/README.md) and the [research and evaluation plan](PLAN.md) for settings, tests, and limitations.
