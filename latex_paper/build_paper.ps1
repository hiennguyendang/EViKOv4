$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'build') | Out-Null

function Invoke-Latex([string[]] $Arguments) {
    & xelatex @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "XeLaTeX failed with exit code $LASTEXITCODE. Inspect latex_paper/build/main.log."
    }
}

Invoke-Latex @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-output-directory=build', 'main.tex')
& bibtex 'build/main'
if ($LASTEXITCODE -ne 0) {
    throw "BibTeX failed with exit code $LASTEXITCODE. Inspect latex_paper/build/main.blg."
}
Invoke-Latex @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-output-directory=build', 'main.tex')
Invoke-Latex @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-output-directory=build', 'main.tex')

Write-Host "Build complete: $(Join-Path $PSScriptRoot 'build\main.pdf')"
