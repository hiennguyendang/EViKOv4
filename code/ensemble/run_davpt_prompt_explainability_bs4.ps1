param(
    [string]$PythonExe = "",
    [string]$AnalysisSuffix = "bs4_20261122"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$env:PYTHONIOENCODING = "utf-8"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location -LiteralPath $repoRoot

if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $PythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
}
$PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path

$checkpointRoot = Join-Path $repoRoot "checkpoints\13. 3DINO + DenseBus Weighted Sum + DA-VPT"
$csvPath = Join-Path $repoRoot "data\unified_xray_mri_label.csv"
$dataRoot = Join-Path $repoRoot "data\SAG_3D_DESS_v2_full\MRI_Numpy"
$pretrained = Join-Path $repoRoot "pretrained\3dino_vit_weights.pth"
$analysisScript = Join-Path $repoRoot "code\ensemble\analyze_davpt_prompt_explainability.py"
$relationScript = Join-Path $repoRoot "code\ensemble\summarize_davpt_prompt_test_relation.py"
$stabilityScript = Join-Path $repoRoot "code\ensemble\summarize_davpt_attention_stability.py"
$stabilityPlotScript = Join-Path $repoRoot "code\ensemble\plot_davpt_attention_stability.py"
$confusionScript = Join-Path $repoRoot "code\ensemble\plot_davpt_prompt_masking_confusion.py"

$outputRoot = Join-Path $repoRoot "output\prompt_explainability"
$logRoot = Join-Path $outputRoot ("logs\davpt_b2_fulltest_" + $AnalysisSuffix)
$summaryDir = Join-Path $outputRoot ("davpt_b2_fulltest_" + $AnalysisSuffix + "_summary")
$graphicsDir = Join-Path $repoRoot "latex_dacn\graphics\results"
$seeds = @(42, 43, 44, 45, 46)
$workflowLog = Join-Path $logRoot "workflow.log"
$statusPath = Join-Path $logRoot "workflow_status.json"

New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
Set-Content -LiteralPath (Join-Path $logRoot "workflow.pid") -Value $PID -Encoding ascii

function Write-WorkflowLog([string]$Message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -LiteralPath $workflowLog -Value $line -Encoding utf8
    Write-Output $line
}

function Invoke-PythonLogged([string[]]$Arguments, [string]$LogPath, [string]$Label) {
    Write-WorkflowLog "START $Label; log=$LogPath"
    $stderrPath = "$LogPath.stderr.log"
    $quotedArguments = foreach ($argument in $Arguments) {
        '"' + ([string]$argument).Replace('"', '\"') + '"'
    }
    $process = Start-Process -FilePath $PythonExe `
        -ArgumentList ([string]::Join(' ', $quotedArguments)) `
        -WorkingDirectory $repoRoot -WindowStyle Hidden `
        -RedirectStandardOutput $LogPath -RedirectStandardError $stderrPath `
        -PassThru -Wait
    $code = $process.ExitCode
    if ($code -ne 0) {
        Write-WorkflowLog "FAILED $Label; exit_code=$code; stdout=$LogPath; stderr=$stderrPath"
        throw "$Label failed with exit code $code (stdout=$LogPath; stderr=$stderrPath)"
    }
    Write-WorkflowLog "DONE $Label"
}

try {
    foreach ($required in @($csvPath, $dataRoot, $pretrained, $analysisScript, $relationScript,
                           $stabilityScript, $stabilityPlotScript, $confusionScript)) {
        if (-not (Test-Path -LiteralPath $required)) {
            throw "Required input/script not found: $required"
        }
    }
    foreach ($seed in $seeds) {
        $seedDir = Join-Path $checkpointRoot ("seed" + $seed)
        foreach ($required in @((Join-Path $seedDir "meta.json"), (Join-Path $seedDir "best.pt"))) {
            if (-not (Test-Path -LiteralPath $required)) {
                throw "Required seed input not found: $required"
            }
        }
        $outDir = Join-Path $outputRoot ("davpt_b2_fulltest_seed" + $seed + "_" + $AnalysisSuffix)
        if (Test-Path -LiteralPath $outDir) {
            throw "Refusing to overwrite existing analysis output: $outDir"
        }
    }
    if (Test-Path -LiteralPath $summaryDir) {
        throw "Refusing to overwrite existing summary directory: $summaryDir"
    }

    $torchInfo = & $PythonExe -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.__version__); print(torch.cuda.get_device_name(0))" 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Python CUDA preflight failed: $($torchInfo -join ' ')"
    }
    Write-WorkflowLog "RUN START; python=$PythonExe; torch_cuda=$($torchInfo -join ' | '); eval_batch=4; workers=0; seeds=$($seeds -join ',')"

    foreach ($seed in $seeds) {
        $seedDir = Join-Path $checkpointRoot ("seed" + $seed)
        $outDir = Join-Path $outputRoot ("davpt_b2_fulltest_seed" + $seed + "_" + $AnalysisSuffix)
        $seedLog = Join-Path $logRoot ("seed" + $seed + ".log")
        $arguments = @(
            $analysisScript,
            "--run-dir", $seedDir,
            "--checkpoint", (Join-Path $seedDir "best.pt"),
            "--csv", $csvPath,
            "--data-root", $dataRoot,
            "--pretrained", $pretrained,
            "--out-dir", $outDir,
            "--split", "test",
            "--max-per-class", "0",
            "--attention-layers", "0,6,12,18,23",
            "--device", "cuda",
            "--num-workers", "0",
            "--eval-batch-size", "4"
        )
        Invoke-PythonLogged -Arguments $arguments -LogPath $seedLog -Label "full-test inference seed $seed"
    }

    $seedDirectories = @()
    foreach ($seed in $seeds) {
        $seedDirectories += ("{0}={1}" -f $seed, (Join-Path $outputRoot ("davpt_b2_fulltest_seed" + $seed + "_" + $AnalysisSuffix)))
    }
    $relationArguments = @($relationScript, "--out-dir", $summaryDir)
    foreach ($seedDirectory in $seedDirectories) {
        $relationArguments += @("--seed-dir", $seedDirectory)
    }
    $relationLog = Join-Path $logRoot "summarize_prompt_class_relation.log"
    Invoke-PythonLogged -Arguments $relationArguments `
        -LogPath $relationLog -Label "cross-seed prompt/class summary"

    $stabilityDir = Join-Path $summaryDir "attention_stability"
    $stabilityLog = Join-Path $logRoot "summarize_attention_stability.log"
    Invoke-PythonLogged -Arguments (@($stabilityScript, "--split", "test", "--out-dir", $stabilityDir, "--seed-analysis") + $seedDirectories) `
        -LogPath $stabilityLog -Label "cross-seed attention stability summary"

    $stabilityPlotLog = Join-Path $logRoot "plot_attention_stability.log"
    Invoke-PythonLogged -Arguments @(
        $stabilityPlotScript,
        "--summary-csv", (Join-Path $stabilityDir "attention_stability_summary.csv"),
        "--out-dir", $stabilityDir
    ) -LogPath $stabilityPlotLog -Label "attention stability visualizations"

    foreach ($promptId in @("0", "1", "2", "3", "4", "all")) {
        $promptTag = if ($promptId -eq "all") { "all5" } else { "kl$promptId" }
        $stem = "davpt_b2_prompt_{0}_masking_confusion_seed42_46_evalbatch4_{1}" -f $promptTag, $AnalysisSuffix
        $plotLog = Join-Path $logRoot ("confusion_" + $promptTag + ".log")
        Invoke-PythonLogged -Arguments @(
            $confusionScript,
            "--input-root", $outputRoot,
            "--output-dir", $graphicsDir,
            "--prompt-id", $promptId,
            "--analysis-suffix", $AnalysisSuffix,
            "--eval-batch-size", "4",
            "--stem", $stem
        ) -LogPath $plotLog -Label "confusion matrix $promptTag"
    }

    $status = @{
        status = "complete"
        analysis_suffix = $AnalysisSuffix
        seeds = $seeds
        evaluation_batch_size = 4
        num_workers = 0
        split = "test"
        completed_at = (Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz")
        summary_dir = $summaryDir
        graphics_dir = $graphicsDir
        log_dir = $logRoot
    }
    $status | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $statusPath -Encoding utf8
    Write-WorkflowLog "RUN COMPLETE; summary=$summaryDir; graphics=$graphicsDir"
    exit 0
}
catch {
    $failure = @{
        status = "failed"
        analysis_suffix = $AnalysisSuffix
        failed_at = (Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz")
        error = $_.Exception.Message
        log_dir = $logRoot
    }
    $failure | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $statusPath -Encoding utf8
    Write-WorkflowLog "RUN FAILED: $($_.Exception.Message)"
    exit 1
}
