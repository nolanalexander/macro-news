#!/bin/bash
# Build both regular (main.pdf) and anonymized (main_anon.pdf) versions of the paper.
# Regular:  author name, affiliation, and GitHub URL shown.
# Anon:     author/affiliation blanked and GitHub URL replaced with a placeholder,
#           for double-anonymous peer review submission.

set -e
cd "$(dirname "$0")"

echo "==== Building regular version (main.pdf) ===="
pdflatex -interaction=nonstopmode main.tex
biber main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
echo "Regular build complete: main.pdf"
echo ""

echo "==== Building anonymized version (main_anon.pdf) ===="
# \def\jobisanon{} triggers \anontrue in main.tex.
# -jobname=main_anon writes outputs to main_anon.* (aux/bcf/pdf/log).
pdflatex -interaction=nonstopmode -jobname=main_anon "\def\jobisanon{}\input{main.tex}"
biber main_anon
pdflatex -interaction=nonstopmode -jobname=main_anon "\def\jobisanon{}\input{main.tex}"
pdflatex -interaction=nonstopmode -jobname=main_anon "\def\jobisanon{}\input{main.tex}"
echo "Anon build complete: main_anon.pdf"
