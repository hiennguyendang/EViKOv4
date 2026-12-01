$ErrorActionPreference = 'Stop'
$paperRoot = $PSScriptRoot
$buildDir = Join-Path $paperRoot 'build'
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
Copy-Item -LiteralPath (Join-Path $paperRoot 'main.tex') -Destination (Join-Path $buildDir 'main.tex') -Force
foreach ($inputDirectory in @('contents', 'dependency', 'figures', 'Fonts', 'njd-v5-template', 'refs')) {
    $sourceDirectory = Join-Path $paperRoot $inputDirectory
    $destinationDirectory = Join-Path $buildDir $inputDirectory
    New-Item -ItemType Directory -Force -Path $destinationDirectory | Out-Null
    Copy-Item -Path (Join-Path $sourceDirectory '*') -Destination $destinationDirectory -Recurse -Force
}

foreach ($auxiliaryName in @('main.aux', 'main.bbl', 'main.blg', 'main.log', 'main.out', 'main.toc', 'main.lof', 'main.lot')) {
    Remove-Item -LiteralPath (Join-Path $buildDir $auxiliaryName) -Force -ErrorAction SilentlyContinue
}

$previousTexInputs = $env:TEXINPUTS
$previousBibInputs = $env:BIBINPUTS
$previousBstInputs = $env:BSTINPUTS
# Compile only from the refreshed build tree. Adding the source root recursively
# lets TeX find stale main.aux/main.bbl files there before the local build state.
$env:TEXINPUTS = ".;$previousTexInputs"
$env:BIBINPUTS = ".;$previousBibInputs"
$env:BSTINPUTS = ".;$previousBstInputs"

function Invoke-Latex([string[]] $Arguments) {
    & xelatex @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "XeLaTeX failed with exit code $LASTEXITCODE. Inspect latex_paper/build/main.log."
    }
}

Push-Location -LiteralPath $buildDir
try {
    # Compile the local copy so the source directory's tracked legacy main.aux
    # can never shadow the fresh auxiliary state in build/.
    Invoke-Latex @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '.\main.tex')
    & bibtex 'main'
    if ($LASTEXITCODE -ne 0) {
        throw "BibTeX failed with exit code $LASTEXITCODE. Inspect build/main.blg."
    }
    Invoke-Latex @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '.\main.tex')
    Invoke-Latex @('-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '.\main.tex')
}
finally {
    Pop-Location
    $env:TEXINPUTS = $previousTexInputs
    $env:BIBINPUTS = $previousBibInputs
    $env:BSTINPUTS = $previousBstInputs
}

Write-Host "Build complete: $(Join-Path $buildDir 'main.pdf')"
