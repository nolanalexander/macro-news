# Latexmk configuration for fast builds

# Use pdflatex
$pdf_mode = 1;
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';

# Use biber for bibliography
$biber = 'biber %O %S';
$bibtex_use = 2;

# Clean up auxiliary files
$clean_ext = 'aux bbl bcf blg fdb_latexmk fls log out run.xml synctex.gz';

# Preview settings
$preview_continuous_mode = 0;

# Faster builds - don't run extra passes if not needed
$max_repeat = 5;
