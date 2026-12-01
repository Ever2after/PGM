# Paper draft

The manuscript is an English, double-blind ICML-style reference draft for Expected-Gain Self-Consistency (EGSC).

| File | Contents |
|---|---|
| [manuscript.pdf](manuscript.pdf) | Compiled two-column manuscript with appendix |
| [main.tex](main.tex) | LaTeX source |
| [manuscript.md](manuscript.md) | Markdown reading and editing copy |
| [references.bib](references.bib) | Primary paper references |
| [figures/](figures/) | Vector PDF and SVG editions of the PGM graph, frontier curves, threshold sweeps and ablation plot |

The checked-in result cells and CSVs control the tables. The figures use EGSC, SC@k, ASC, ESC and both ReASC variants. Each backbone has a two-by-three panel so labels stay readable on the ICML page. Figure labels use Times New Roman and formulas are typeset with XeLaTeX and TeX Gyre Termes Math. The exported figures are available as vector PDF and SVG. [Final study results](../results/final/README.md) · [Evaluation protocol](../docs/PROTOCOL.md)

The paired macro intervals for the same-selector ridge comparison use 4,000 benchmark-stratified resamples with NumPy seed 20261130. Each benchmark shares question resamples across both backbones and policies. Operating-point folds and thresholds are held fixed.

## Build

Run these commands from the repository root with pdfLaTeX and BibTeX installed. The build keeps intermediate files in a temporary directory.

~~~bash
cd paper
out=$(mktemp -d)
src=$PWD
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$out" main.tex
(cd "$out" && BIBINPUTS="$src:" BSTINPUTS="$src:" bibtex main)
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$out" main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$out" main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$out" main.tex
cp "$out/main.pdf" manuscript.pdf
~~~

The included ICML style, BibTeX style and algorithm packages are the original files from the official ICML 2026 template. [Author instructions](https://icml.cc/Conferences/2026/AuthorInstructions) · [Official style archive](https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip)
