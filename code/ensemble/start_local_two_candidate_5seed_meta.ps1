param()

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$PythonExe = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$Runner = Join-Path $RepoRoot 'code\ensemble\run_local_two_candidate_5seed_meta.py'
$OutDir = Join-Path $RepoRoot 'output\local_ensemble_two_candidate_5seed_meta_20261108'
$StdoutLog = Join-Path $OutDir 'campaign.stdout.log'
$StderrLog = Join-Path $OutDir 'campaign.stderr.log'
$PidFile = Join-Path $OutDir 'campaign.pid'
$Manifest = Join-Path $OutDir 'run_manifest.json'

if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Python environment not found: $PythonExe"
}
if (-not (Test-Path -LiteralPath $Runner -PathType Leaf)) {
    throw "Campaign runner not found: $Runner"
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

if (Test-Path -LiteralPath $Manifest -PathType Leaf) {
    $ExistingManifest = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
    if ($ExistingManifest.status -eq 'complete') {
        Write-Output "Campaign already complete: $OutDir"
        exit 0
    }
}

if (Test-Path -LiteralPath $PidFile -PathType Leaf) {
    $ExistingPid = 0
    [void][int]::TryParse((Get-Content -LiteralPath $PidFile -Raw).Trim(), [ref]$ExistingPid)
    if ($ExistingPid -gt 0 -and (Get-Process -Id $ExistingPid -ErrorAction SilentlyContinue)) {
        $ProcessInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $ExistingPid" -ErrorAction SilentlyContinue
        if ($ProcessInfo -and $ProcessInfo.CommandLine -like '*run_local_two_candidate_5seed_meta.py*') {
            Write-Output "Campaign is already running with PID $ExistingPid"
            exit 0
        }
    }
}

$Arguments = @(
    '-u',
    ('"' + $Runner + '"'),
    '--out-dir',
    ('"' + $OutDir + '"'),
    '--eval-batch-size', '4',
    '--num-workers', '2',
    '--resume'
)
$Process = Start-Process -FilePath $PythonExe -ArgumentList $Arguments `
    -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $StdoutLog -RedirectStandardError $StderrLog
Set-Content -LiteralPath $PidFile -Value $Process.Id -Encoding ascii
Write-Output "Started campaign PID $($Process.Id)"
Write-Output "Manifest: $Manifest"
Write-Output "Log: $StdoutLog"
