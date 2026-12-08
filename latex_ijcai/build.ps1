[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$ProjectDirectory = $PSScriptRoot
$BuildDirectory = Join-Path $ProjectDirectory 'build'
$BuiltPdf = Join-Path $BuildDirectory 'main.pdf'
$PublishedPdf = Join-Path $ProjectDirectory 'main.pdf'

foreach ($ToolName in @('pdflatex', 'bibtex')) {
    if (-not (Get-Command $ToolName -ErrorAction SilentlyContinue)) {
        throw "Required command '$ToolName' was not found on PATH. Install a TeX distribution and make its executable directory available on PATH."
    }
}

if (-not (Test-Path -LiteralPath $BuildDirectory -PathType Container)) {
    New-Item -ItemType Directory -Path $BuildDirectory | Out-Null
}

Push-Location -LiteralPath $ProjectDirectory
try {
    Write-Host 'Build 1/3: pdflatex'
    & pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "pdflatex failed on the first pass with exit code $LASTEXITCODE. See build\main.log."
    }

    Write-Host 'Build bibliography: bibtex'
    & bibtex build/main
    if ($LASTEXITCODE -ne 0) {
        throw "bibtex failed with exit code $LASTEXITCODE. See build\main.blg."
    }

    Write-Host 'Build 2/3: pdflatex'
    & pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "pdflatex failed on the second pass with exit code $LASTEXITCODE. See build\main.log."
    }

    Write-Host 'Build 3/3: pdflatex'
    & pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "pdflatex failed on the final pass with exit code $LASTEXITCODE. See build\main.log."
    }

    if (-not (Test-Path -LiteralPath $BuiltPdf -PathType Leaf)) {
        throw "Build completed without producing the expected PDF: $BuiltPdf"
    }

    Copy-Item -LiteralPath $BuiltPdf -Destination $PublishedPdf -Force
    Write-Host "PDF created: $PublishedPdf"
}
finally {
    Pop-Location
}
