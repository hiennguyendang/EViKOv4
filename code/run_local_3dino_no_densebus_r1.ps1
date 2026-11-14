[CmdletBinding()]
param(
    [int]$Seed = 42,
    [int]$TrainBatch = 8,
    [int]$GradAccumSteps = 1,
    [switch]$Execute,
    [switch]$Resume,
    [string]$OutRoot = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$csv = Join-Path $root "data\unified_xray_mri_label.csv"
$dataRoot = Join-Path $root "data\SAG_3D_DESS_v2_full\MRI_Numpy"
$dino = Join-Path $root "pretrained\3dino_vit_weights.pth"
$train = Join-Path $root "code\experiments\3dino_adapter_structural_r1\train.py"
$baselines = Join-Path $root "code\baselines"
$code = Join-Path $root "code"

if ([string]::IsNullOrWhiteSpace($OutRoot)) {
    $OutRoot = Join-Path $root "output\local_3dino_no_densebus_r1"
}
$runName = "3dino_dual_adapter_no_densebus_r1_seed$Seed"
$out = Join-Path $OutRoot $runName
$commandFile = Join-Path $out "command.txt"
$stdoutFile = Join-Path $out "local.stdout.log"
$stderrFile = Join-Path $out "local.stderr.log"
$done = Join-Path $out "test_evaluation\test_metrics.json"
$last = Join-Path $out "last.pt"

foreach ($path in @($venvPython, $csv, $dino, $train)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required path is missing: $path"
    }
}
if (-not (Test-Path -LiteralPath $dataRoot -PathType Container)) {
    throw "MRI data root is missing: $dataRoot"
}
if ($Seed -lt 0) {
    throw "Seed must be non-negative."
}
if ($TrainBatch -lt 1) {
    throw "TrainBatch must be a positive integer."
}
if ($GradAccumSteps -lt 1) {
    throw "GradAccumSteps must be a positive integer."
}

$rows = Import-Csv -LiteralPath $csv
$missing = @(
    foreach ($row in $rows) {
        $candidate = Join-Path $dataRoot $row.mri_path
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            $row.mri_path
        }
    }
)
if ($missing.Count -gt 0) {
    $preview = ($missing | Select-Object -First 5) -join ", "
    throw "MRI inventory incomplete: missing $($missing.Count)/$($rows.Count) CSV volumes. First missing: $preview"
}

New-Item -ItemType Directory -Force -Path $out | Out-Null
if ((Test-Path -LiteralPath $done) -and -not $Resume) {
    Write-Host "SKIP: completed artifact already exists: $done"
    exit 0
}
if ((Get-ChildItem -LiteralPath $out -Force -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0 -and
    -not (Test-Path -LiteralPath $last) -and -not $Resume) {
    throw "Refusing to overwrite a partial output without last.pt: $out"
}
if ($Resume -and (Test-Path -LiteralPath (Join-Path $out "FAILED"))) {
    $priorFailure = Join-Path $out "interrupted_previous.txt"
    if (Test-Path -LiteralPath $priorFailure) {
        $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
        $priorFailure = Join-Path $out "interrupted_$stamp.txt"
        if (Test-Path -LiteralPath $priorFailure) {
            throw "Interruption record already exists: $priorFailure"
        }
    }
    Move-Item -LiteralPath (Join-Path $out "FAILED") -Destination $priorFailure
}

$args = @(
    "-u", $train,
    "--csv_path", $csv,
    "--data_root", $dataRoot,
    "--data_pipeline", "ijepa_r1",
    "--pretrained_path", $dino,
    "--mode", "ordinal",
    "--epochs", "30",
    "--train_bs", "$TrainBatch",
    "--grad_accum_steps", "$GradAccumSteps",
    "--eval_bs", "4",
    "--num_workers", "4",
    "--lr", "1e-4",
    "--max_lr", "3e-4",
    "--pct_start", "0.2",
    "--patience", "10",
    "--min_epochs_before_early_stop", "25",
    "--grad_clip", "1",
    "--weight_decay", "0",
    "--focal_gamma", "1.2",
    "--loss", "focal",
    "--early_stop_metric", "accuracy",
    "--amp",
    "--seed", "$Seed",
    "--window", "0",
    "--validation_selected_only",
    "--adapter_mode", "v3_legacy_exact",
    "--conv_dim", "16",
    "--dropout_adapter", "0.3",
    "--dense_mix", "concat",
    "--structural_variant", "two_adapters_no_densebus",
    "--prompt_mode", "none",
    "--out_dir", $out
)
if ($Resume) {
    $args += "--resume"
}

$env:PYTHONPATH = "$baselines;$code" + $(if ($env:PYTHONPATH) { ";$env:PYTHONPATH" } else { "" })
$env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION = "python"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:EVK_RUN_NAME = $runName

$display = '"' + $venvPython + '" ' + (($args | ForEach-Object { '"' + $_.ToString().Replace('"', '\"') + '"' }) -join ' ')
Set-Content -LiteralPath $commandFile -Value $display -Encoding UTF8
Write-Host $display

if (-not $Execute) {
    Write-Host "DRY RUN: add -Execute to start training."
    exit 0
}

$started = Get-Date
# Keep native stdout/stderr separate. PowerShell's 2>&1 pipeline can turn a
# normal Python stderr stream into NativeCommandError records on Windows.
$savedErrorAction = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $venvPython @args 1> $stdoutFile 2> $stderrFile
$status = $LASTEXITCODE
$ErrorActionPreference = $savedErrorAction
$elapsed = (Get-Date) - $started
Write-Host ("exit_code={0} elapsed={1}" -f $status, $elapsed)
if ($status -ne 0) {
    Set-Content -LiteralPath (Join-Path $out "FAILED") -Value "exit_code=$status" -Encoding UTF8
    exit $status
}
