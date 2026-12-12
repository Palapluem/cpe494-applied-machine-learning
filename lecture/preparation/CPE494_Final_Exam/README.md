# CPE494/CPE643 Applied Machine Learning — Final Exam 2026

Print-ready A4 transcription of the anonymized exam handoff. The PDF has one cover page and ten numbered exam pages. Select two pages per sheet to reproduce the original printing arrangement. Both Undergraduate and Graduate groups are selected.

## Files

- `CPE494_AML_Final_Exam_2026.pdf` — final print copy.
- `CPE494_AML_Final_Exam_2026.tex` — editable XeLaTeX source.
- `figures/` — the KMUTT logo and Q6 illustration used by the source.

## Build

Compile from this directory twice so the page references settle:

```sh
xelatex -no-shell-escape -jobname=CPE494_AML_Final_Exam_2026 CPE494_AML_Final_Exam_2026.tex
```

The PDF embeds Times New Roman for the cover and question text. ANN equations and notation use Times New Roman and Symbol, matching the font families in the lecturer's ANN example. The Q-learning equation retains the Computer Modern math fonts. The XeLaTeX source selects available fallback fonts if the original families are unavailable.

## Cover details

The cover lists 7 questions, 140 points total, and 11 pages including the cover. Question 6 and Question 7 are marked 20 points each to reconcile the visible total; their individual allocations are not legible in the supplied photographs.

The Q1 door, Q2 network, and Q7 state diagram follow the anonymized photographs. The Q1 wiring and shaded regions reproduce the visible detail; exact color values cannot be recovered from the photographed paper. The Q2 wording retains the original reference to one binary output node, although the diagram and target table show two. In Q5, the word at the right edge of the last prompt is cropped after “detai” and is rendered as “detail”. The Q6 illustration is the replacement artwork selected for this edition.

Staff names, titles, and phone numbers follow the [CPE Department staff directory for Santitham Prom-On](https://www.cpe.kmutt.ac.th/en/staff/santitham-prom-on/) and [Jumpol Polvichai](https://www.cpe.kmutt.ac.th/staff-member/dr-jumpol-polvichai/).
