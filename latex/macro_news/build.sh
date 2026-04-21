#!/bin/bash
# Build LaTeX document
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main.tex && \
biber main && \
pdflatex -interaction=nonstopmode main.tex && \
pdflatex -interaction=nonstopmode main.tex && \
echo "Build complete: main.pdf"
