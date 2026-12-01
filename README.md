# MATH-329 HW 2

Current work covers Questions 1–4 of the continuous optimization homework.

- `code/main.py` builds the prediction matrices, computes the unconstrained MPC control, and simulates 200 noisy steps.
- `report/report.tex` and `report/report.pdf` contain the write-up.
- `results/mpcfree_simulation.png` is the reproducible simulation figure.

To regenerate the figure, install NumPy and Matplotlib and run:

```powershell
python code/main.py
```

The simulation uses random seed 329. To recompile the PDF with MiKTeX:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error -output-directory report report/report.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory report report/report.tex
```
