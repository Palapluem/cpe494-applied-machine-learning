# CPE494 Applied Machine Learning

Course materials for **CPE494 Special Topic IV: Applied Machine Learning**,
Semester 1/2026. This repository contains lecture slides, assignment briefs,
exam preparation, and a runnable snapshot of Assignment 7.

## Lectures

| Lecture | Materials |
| --- | --- |
| 1. Fuzzy Logic Control | [Slides, exercise, and solution](<lecture/Lecture 1_Fuzzy Logic Control/>) |
| 2. Genetic Algorithm | [Slides](<lecture/Lecture 2_Genetic Algorithm/>) |
| 3. Artificial Life | [Slides](<lecture/Lecture 3_Artificial Life/>) |
| 4. Introduction to Neural Networks | [Slides and ANN exam example](<lecture/Lecture 4_Introduction to Neural Networks/>) |
| 5. Decision Making Under Uncertainty | [Slides and MDP spreadsheets](<lecture/Lecture 5_Decision Making/>) |
| 6. Reinforcement Learning | [Q-learning slides and worked example](<lecture/Lecture 6_Reinforcement Learning/>) |
| 7. Naïve Bayes Classifier | [Slides](<lecture/Lecture 7_Naïve Bayes Classifier/>) |

Use the numbered lecture folders to find the materials for each topic.
A [print edition of all seven lectures](lecture/CPE494_7_Lectures_6_pages_per_1.pdf)
places six slides on each page.

## Assignments

| Assignment | Course files | Implementation |
| --- | --- | --- |
| 1. Rule-Based Control | [Brief and controller copy](<assignment/Assignment 1/>) | [PySimbot](https://github.com/Palapluem/cpe-aml/tree/main/asm-1_PySimbot) |
| 2. Fuzzy Logic Control | [Brief and hints](<assignment/Assignment 2/>) | [Fuzzy controller](https://github.com/Palapluem/cpe-aml/tree/assignment-2-flc/asm-2_PySimbot) |
| 3. Genetic Algorithm | [Brief](<assignment/Assignment 3/>) | [PyGASimbot](https://github.com/Palapluem/cpe-aml/tree/assignment-3-ga/asm-3_PyGASimbot) |
| 4. Artificial Life | [Brief](<assignment/Assignment 4/>) | [PyLifeSimbot](https://github.com/Palapluem/cpe-aml/tree/assignment-4-alife/asm-4_PyLifeSimbot) |
| 5. Artificial Neural Networks | [Brief and submission notes](<assignment/Assignment 5/>) | [PyNNSimbot](https://github.com/Palapluem/cpe-aml/tree/assignment-5-ann/asm-5_PyNNSimbot) |
| 6. Reinforcement Learning | [Brief, starter, and results](<assignment/Assignment 6/>) | [PyRLSimbot](https://github.com/Palapluem/cpe-aml/tree/assignment-6-rl/asm-6_PyRLSimbot) |
| 7. Naïve Bayes | [Brief and current results](<assignment/Assignment 7/>) | [Course snapshot](<assignment/Assignment 7/implementation/>) · [Maintained branch](https://github.com/Palapluem/cpe-aml/tree/assignment-7-nb/asm-7_PyNBSimbot) |

## Run Assignment 7

The course snapshot has its own platform requirements. The controller trains
categorical Naïve Bayes on the included `data/history_all.csv` at launch and
uses the nine sensor readings to choose one of the four worksheet actions.

macOS:

```sh
cd "assignment/Assignment 7/implementation"
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements_macos.txt
.venv/bin/python assignmentNB.py --seed 11 --actions 5000
```

Windows PowerShell:

```powershell
Set-Location "assignment/Assignment 7/implementation"
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements_windows.txt
.venv\Scripts\python.exe assignmentNB.py --seed 11 --actions 5000
```

For group development, clone the separate [`cpe-aml` repository](https://github.com/Palapluem/cpe-aml)
and follow the README in the assignment folder. A clone at
`assignment/cpe-aml/` has its own Git history and Python environment.

## Exam preparation

The [preparation folder](lecture/preparation/) contains the print files and
their references.

- [Open-book guide](lecture/preparation/CPE494_Open_Book_Guide_22_Sheets.pdf)
- [Worked exam practice](lecture/preparation/CPE494_Exam_Practice_Solutions_2up.pdf)
  and the [original practice paper](lecture/preparation/AML_Exam_Practice.pdf)
- [Combined exercises](lecture/preparation/CPE494_Preparation_Exercises_Combined.pdf)
  for Fuzzy Control, ANN, and Q-learning
- [Sample third exam from CPE 377 / CPE 640](<lecture/preparation/Example Third Exam.pdf>)
- [CPE494 final exam transcription](lecture/preparation/CPE494_Final_Exam/)
