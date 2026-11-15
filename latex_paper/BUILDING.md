# Building the EViKO paper

The Wiley template loads `fontspec`, so compile with XeLaTeX rather than pdfLaTeX. The manuscript uses Wiley's `STIX2COL` option for a two-column layout. From PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\latex_paper\build_paper.ps1
```

The script runs XeLaTeX, BibTeX, then two XeLaTeX passes. The PDF and all auxiliary build files are written under `latex_paper/build/`.

The bundled Wiley class currently emits nonfatal incomplete-conditional and box warnings, although the PDF is produced and the rendered pages are intact. The vendor class is left unchanged; compare it with the official class source before attempting a class-level repair.
