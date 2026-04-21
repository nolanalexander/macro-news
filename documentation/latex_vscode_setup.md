# LaTeX Workshop VS Code Setup and Fixes

## Overview

This document describes the issues encountered when setting up LaTeX in VS Code to work similarly to TeXstudio, and the fixes applied.

## Issues Encountered

### Issue 1: PDF Viewer Shows 0 Pages

**Symptom:** When trying to view PDFs in VS Code's tab viewer (LaTeX Workshop), the PDF shows "0 pages" and nothing is displayed.

**Root Cause:** LaTeX Workshop 10.14.0 bundles PDF.js v5.6.205, which uses `Uint8Array.prototype.toHex()` - a JavaScript method added in Chromium 140. VS Code's Electron uses an older Chromium version that doesn't have this method, causing the error:

```
PDF.js v5.6.205 (build: ada343803)
Message: hashOriginal.toHex is not a function
```

**References:**
- https://github.com/mozilla/pdf.js/issues/20759
- https://github.com/qutebrowser/qutebrowser/issues/8859

### Issue 2: chktex EPIPE Error

**Symptom:** Error message `spawnSync /Library/TeX/texbin/chktex EPIPE` appearing in VS Code.

**Root Cause:** The `.chktexrc` configuration file had invalid directives (`NotPreRecipe`, `PostPreRecipe`) that caused chktex to crash immediately when VS Code tried to run it.

### Issue 3: chktex Regex Warning

**Symptom:** Warning message `chktex: WARNING -- Compilation of regular expression ... failed`

**Root Cause:** This is a known issue with chktex's built-in regex patterns on certain systems. Not a critical error but annoying.

## Fixes Applied

### Fix 1: PDF.js Polyfill for toHex() in Worker

The `toHex()` method is called in the PDF worker file (`pdf.worker.mjs`) which runs in a separate JavaScript context. The polyfill must be added directly to this worker file.

**File:** `~/.vscode/extensions/james-yu.latex-workshop-10.14.0/node_modules/pdfjs-dist/build/pdf.worker.mjs`

Added after the license comment at the top of the file:
```javascript
// Polyfill for Uint8Array.prototype.toHex (added in Chromium 140)
// Required for PDF.js v5.x compatibility with older Chromium versions in VSCode
if (!Uint8Array.prototype.toHex) {
  Uint8Array.prototype.toHex = function() {
    return Array.from(this).map(b => b.toString(16).padStart(2, '0')).join('');
  };
}
```

**Important:** A previous fix attempt incorrectly added a reference to `build/pdf.mjs` in viewer.html, but this file does not exist. If viewer.html contains `<script src="build/pdf.mjs" type="module"></script>`, this line must be removed as it causes loading errors.

**Correct viewer.html script tags:**
```html
<script src="polyfill.js"></script>
<script src="out/viewer/latexworkshop.js" type="module"></script>
<script src="viewer.mjs" type="module"></script>
```

Note: The `polyfill.js` in the viewer directory provides the polyfill for the main thread, while the polyfill in `pdf.worker.mjs` provides it for the worker thread where `hashOriginal.toHex()` is actually called.

### Fix 2: VS Code Settings

**File:** `/Users/nolanalexander/Desktop/src/macro-news/.vscode/settings.json`

```json
{
    "workbench.editorAssociations": {
        "*.pdf": "latex-workshop-pdf-hook"
    },
    "latex-workshop.linting.chktex.enabled": false,
    "latex-workshop.linting.chktex.exec.path": "/Users/nolanalexander/Desktop/src/macro-news/.vscode/chktex_dummy.sh",
    "latex-workshop.linting.lacheck.enabled": false,
    "latex-workshop.linting.run": "never",
    "latex-workshop.chktex.enabled": false,
    "latex-workshop.latex.outDir": "%DIR%",
    "latex-workshop.latex.recipes": [
        {
            "name": "pdflatex -> biber -> pdflatex*2",
            "tools": [
                "pdflatex",
                "biber",
                "pdflatex",
                "pdflatex"
            ]
        }
    ],
    "latex-workshop.latex.tools": [
        {
            "name": "pdflatex",
            "command": "pdflatex",
            "args": [
                "-synctex=1",
                "-interaction=nonstopmode",
                "-file-line-error",
                "%DOC%"
            ]
        },
        {
            "name": "biber",
            "command": "biber",
            "args": [
                "%DOCFILE%"
            ]
        }
    ],
    "latex-workshop.view.pdf.viewer": "tab",
    "latex-workshop.view.pdf.internal.synctex.keybinding": "double-click",
    "latex-workshop.view.pdf.tab.editorGroup": "right",
    "latex-workshop.view.pdf.ref.viewer": "auto",
    "latex-workshop.view.pdf.trim": 0,
    "latex-workshop.latex.autoBuild.run": "onSave",
    "latex-workshop.latex.autoClean.run": "never",
    "latex-workshop.synctex.afterBuild.enabled": true
}
```

Key settings explained:
- `latex-workshop.linting.chktex.enabled: false` - Disables chktex linting
- `latex-workshop.linting.chktex.exec.path` - Points to a dummy script that does nothing
- `latex-workshop.linting.run: "never"` - Prevents any linting from running
- `latex-workshop.view.pdf.viewer: "tab"` - Uses the built-in tab viewer
- `workbench.editorAssociations` - Ensures LaTeX Workshop handles PDF files (not other PDF extensions)

### Fix 3: Dummy chktex Script

**File:** `/Users/nolanalexander/Desktop/src/macro-news/.vscode/chktex_dummy.sh`

```bash
#!/bin/bash
exit 0
```

This script does nothing and exits successfully, preventing chktex errors.

### Fix 4: Updated .chktexrc

**File:** `/Users/nolanalexander/Desktop/src/macro-news/latex/macro_news/.chktexrc`

```
# Local chktexrc configuration
# Suppresses common warnings

# Quiet mode for cleaner output
QuoteStyle = Traditional

# Suppress specific warnings that are often false positives
# 1: Command terminated with space
# 8: Wrong length of dash
# 24: Delete this space
# 36: Possibly intersentence spacing
# 46: Use \( ... \) instead of $ ... $
CmdLine
{
    -n1 -n8 -n24 -n36 -n46
}
```

The original file had invalid directives that were removed.

## Files Modified/Created

1. `~/.vscode/extensions/james-yu.latex-workshop-10.14.0/viewer/build/pdf.mjs` (copied - main PDF.js library)
2. `~/.vscode/extensions/james-yu.latex-workshop-10.14.0/viewer/build/pdf.worker.mjs` (copied with polyfill - PDF worker)
3. `~/.vscode/extensions/james-yu.latex-workshop-10.14.0/viewer/viewer.html` (modified - added build/pdf.mjs script)
4. `~/.vscode/extensions/james-yu.latex-workshop-10.14.0/viewer/polyfill.js` (created - toHex polyfill for main thread)
5. `/Users/nolanalexander/Desktop/src/macro-news/.vscode/settings.json` (modified - latexmk config)
6. `/Users/nolanalexander/Desktop/src/macro-news/.vscode/chktex_dummy.sh` (created)
7. `/Users/nolanalexander/Desktop/src/macro-news/latex/macro_news/.chktexrc` (modified)
8. `/Users/nolanalexander/Desktop/src/macro-news/latex/macro_news/.latexmkrc` (created - latexmk config)

## Testing

After applying fixes:

1. Completely quit VS Code (`Cmd+Q`)
2. Reopen VS Code and the project
3. Open a .tex file
4. View PDF: `Cmd+Shift+P` -> "LaTeX Workshop: View LaTeX PDF file"

To verify LaTeX compilation works:
```bash
cd /Users/nolanalexander/Desktop/src/macro-news/latex/macro_news
pdflatex -synctex=1 -interaction=nonstopmode main.tex
biber main
pdflatex -synctex=1 -interaction=nonstopmode main.tex
pdflatex -synctex=1 -interaction=nonstopmode main.tex
```

## Troubleshooting

If PDF still doesn't display:
1. Open Developer Tools: `Cmd+Shift+P` -> "Developer: Toggle Developer Tools"
2. Check the Console tab for errors
3. Look for any new JavaScript errors

If chktex errors persist:
1. Verify the dummy script exists and is executable: `ls -la .vscode/chktex_dummy.sh`
2. Make executable if needed: `chmod +x .vscode/chktex_dummy.sh`

## Known Limitations

- The polyfill fix modifies the LaTeX Workshop extension directly, so it will be lost if the extension is updated. After updating LaTeX Workshop, the following must be reapplied:
  1. Add the polyfill to `pdf.worker.mjs`
  2. Remove any incorrect `build/pdf.mjs` reference from `viewer.html` (if present)
  3. Create `viewer/polyfill.js` (optional, for main thread)
- This is a workaround until either:
  - LaTeX Workshop updates to use pdfjs-legacy build
  - VS Code updates to a newer Electron with Chromium 140+

## Build Configuration

### latexmk for Fast Builds

The project uses latexmk for automatic, incremental builds. latexmk only rebuilds what's necessary, making subsequent builds much faster.

**File:** `/Users/nolanalexander/Desktop/src/macro-news/latex/macro_news/.latexmkrc`

```perl
# Use pdflatex
$pdf_mode = 1;
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';

# Use biber for bibliography
$biber = 'biber %O %S';
$bibtex_use = 2;

# Clean up auxiliary files
$clean_ext = 'aux bbl bcf blg fdb_latexmk fls log out run.xml synctex.gz';

# Faster builds - don't run extra passes if not needed
$max_repeat = 5;
```

**VS Code Recipe:**
- Uses single `latexmk` command instead of manual pdflatex/biber sequence
- Auto-builds on save (`latex-workshop.latex.autoBuild.run: "onSave"`)
- latexmk automatically determines which tools to run (pdflatex, biber, etc.)

## Date

2026-04-15
