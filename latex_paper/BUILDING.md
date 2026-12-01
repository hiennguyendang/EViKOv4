# Building the EViKO paper

The Wiley template loads `fontspec`, so compile with XeLaTeX rather than pdfLaTeX. The manuscript uses Wiley's `STIX2COL` option for a two-column layout. From PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\latex_paper\build_paper.ps1
```

The script refreshes the TeX inputs in `latex_paper/build/`, then runs XeLaTeX, BibTeX, and two XeLaTeX passes there. This keeps the tracked legacy `latex_paper/main.aux` and stale copied inputs from affecting citations or cross-references. Every generated file stays under `latex_paper/build/`; the script does not overwrite the project-root `main.pdf`.

The bundled Wiley class currently emits nonfatal incomplete-conditional and box warnings, although the PDF is produced and the rendered pages are intact. The vendor class is left unchanged; compare it with the official class source before attempting a class-level repair.
