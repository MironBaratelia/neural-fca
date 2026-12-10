# Neural FCA with concept gates

Miron Baratelia and Kirill Lavrinenko · Ordered Sets for Data Analysis

We compare Neural FCA with a gated variant on Cleveland Heart Disease and
German Credit. The experiments compare four standard classifiers, concept
budgets and three ways to remove neurons from the same trained network.

## Results

On Cleveland, moderate gate pruning kept 24 of 30 concepts on average
and changed mean test F1 from 0.764 to 0.779 across three splits.
On German Credit, the only split with deletions at threshold 0.75
lost F1. Same-checkpoint random and ablation controls show that gate
magnitude alone is an unreliable guide to which neurons can be removed.

## Run

From the project directory, with Python 3.12:

~~~sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.make_notebook --execute
python -m src.validate
~~~

You can also open Neural_FCA.ipynb in a Jupyter editor and run all cells.
The notebook describes the experiments and writes tables and figures to results/.
Model training and experiment code is in src/. The included UCI data make the
experiments runnable offline once dependencies are installed.

## Report and defense

- [Report](report/report.pdf)
- [Presentation](report/presentation.pdf)

To rebuild the PDFs with TeX Live, install Beamer, Metropolis and TikZ, then run:

~~~sh
cd report
python report_assets/make_assets.py
latexmk -pdf report.tex presentation.tex
~~~

The main tables and diagrams load saved results. CPU timings vary across runs.

## Sources

- Janosi, A., Steinbrunn, W., Pfisterer, M., and Detrano, R. (1989). [Heart Disease, processed Cleveland subset](https://doi.org/10.24432/C52P4X). UCI Machine Learning Repository.
- Hofmann, H. (1994). [Statlog (German Credit Data)](https://doi.org/10.24432/C5NC77). UCI Machine Learning Repository.
- [Course assignment and reference implementation](https://github.com/MariiaZueva/neuralFCA)

Both datasets are distributed by UCI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original data files are included as `data/heart.txt` and `data/credit.txt`.
