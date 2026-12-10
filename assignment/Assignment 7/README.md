# Assignment 7: Naïve Bayes

This folder contains the assignment brief and the supplied starter. The local
course folder numbers this as Assignment 7; the brief's cover page labels it
Assignment 8.

The runnable controller and simulator snapshot are in
[`implementation/`](implementation/). The maintained implementation is on the
[`assignment-7-nb` branch](https://github.com/Palapluem/cpe-aml/tree/assignment-7-nb/asm-7_PyNBSimbot)
of the separate `cpe-aml` repository.

The controller uses categorical Naïve Bayes with the worksheet's eight IR
readings and one smell reading to select among Forward, Backward, Left, and
Right by maximum a-posteriori probability. It does not read food coordinates
or use action history. The current results are mixed: the selected demonstration
recorded 24 foods and no collisions in 3,800 actions, while the 20-scene paired
evaluation recorded 98 foods and 23,736 collisions over 100,000 actions. The
robot still repeated poses in every scene, so the turning issue is not resolved.

See the [implementation guide](implementation/README.md) for sensor bins,
training-history composition, reproducible commands, evaluation details, and
known limitations.
