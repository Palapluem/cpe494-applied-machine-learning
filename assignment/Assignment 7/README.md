# Assignment 7: Naïve Bayes

The course numbers this work as Assignment 7. The
[assignment brief](<AML Assignment 07 NB 2026.pdf>) labels it Assignment 8 on
its cover.

- [Runnable implementation and simulator](implementation/README.md)
- [Training history](implementation/data/history_all.csv)
- [Maintained assignment branch](https://github.com/Palapluem/cpe-aml/tree/assignment-7-nb/asm-7_PyNBSimbot)

The controller uses the worksheet's eight IR readings and smell bearing to
choose among Forward, Backward, Left and Right by categorical Naïve Bayes.
The current training file contains all **8,871** records supplied in
`history_b127.csv`.

On the worksheet start, the new history yielded **32 foods and 0 collisions**
in 5,000 actions, compared with **7 foods and 0 collisions** for the previous
history. Results varied across the five random-food scenes, including one with
4,262 collisions. The implementation guide lists the paired results and how
to run the controller.
