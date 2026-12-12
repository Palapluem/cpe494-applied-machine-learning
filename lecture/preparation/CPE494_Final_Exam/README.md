# CPE494/CPE643 Applied Machine Learning — Final Exam 2026

Print-ready A4 transcription of the anonymized exam handoff. The PDF has one cover page and ten numbered exam pages. Print the booklet double-sided on A4 sheets; both Undergraduate and Graduate groups are selected.

## Files

- `CPE494_AML_Final_Exam_2026.pdf` — final print copy.
- `CPE494_AML_Final_Exam_2026.tex` — editable XeLaTeX source.
- `figures/` — the KMUTT logo and Q6 illustration used by the source.

## Build

Compile from this directory twice so the page references settle:

```sh
xelatex -no-shell-escape -jobname=CPE494_AML_Final_Exam_2026 CPE494_AML_Final_Exam_2026.tex
```

The main cover and question text use Times New Roman; the delivered PDF embeds the font. Equations use the standard TeX math fonts.

## Cover details

The cover lists 7 questions, 140 points total, and 11 pages including the cover. Question 6 and Question 7 are marked 20 points each to reconcile the visible total; their individual allocations are not legible in the supplied photographs. The source says Question 2 has one binary output node, while its diagram and target table show two; the wording and figures are preserved as printed.

Staff names, titles, and phone numbers follow the [CPE Department staff directory for Santitham Prom-On](https://www.cpe.kmutt.ac.th/en/staff/santitham-prom-on/) and [Jumpol Polvichai](https://www.cpe.kmutt.ac.th/staff-member/dr-jumpol-polvichai/).
