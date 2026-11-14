[CmdletBinding()]
param(
    # Without -Delete the script only prints the files and space it would remove.
    [switch]$Delete
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$csvPath = Join-Path $repoRoot 'data\unified_xray_mri_label.csv'
$mriRootPath = Join-Path $repoRoot 'data\SAG_3D_DESS_v2_full\MRI_Numpy'
$expectedCounts = @{ train = 5698; val = 815; test = 1636 }

if (-not (Test-Path -LiteralPath $csvPath -PathType Leaf)) {
    throw "Split CSV not found: $csvPath"
}
if (-not (Test-Path -LiteralPath $mriRootPath -PathType Container)) {
    throw "MRI directory not found: $mriRootPath"
}

$csvPath = (Resolve-Path -LiteralPath $csvPath).Path
$mriRootPath = (Resolve-Path -LiteralPath $mriRootPath).Path
$rows = @(Import-Csv -LiteralPath $csvPath)
if ($rows.Count -eq 0 -or
    -not ($rows[0].PSObject.Properties.Name -contains 'subset') -or
    -not ($rows[0].PSObject.Properties.Name -contains 'mri_path')) {
    throw 'CSV must contain non-empty subset and mri_path columns.'
}

$namesBySplit = @{
    train = [System.Collections.Generic.List[string]]::new()
    val   = [System.Collections.Generic.List[string]]::new()
    test  = [System.Collections.Generic.List[string]]::new()
}

foreach ($row in $rows) {
    $split = ([string]$row.subset).Trim().ToLowerInvariant()
    if (-not $namesBySplit.ContainsKey($split)) {
        throw "Unexpected split '$split' in $csvPath"
    }

    $name = ([string]$row.mri_path).Trim()
    if ([string]::IsNullOrWhiteSpace($name) -or
        [IO.Path]::IsPathRooted($name) -or
        [IO.Path]::GetFileName($name) -cne $name -or
        [IO.Path]::GetExtension($name) -ine '.npz') {
        throw "Unsafe or unexpected mri_path; expected a direct .npz filename: '$name'"
    }
    $namesBySplit[$split].Add($name)
}

$setsBySplit = @{}
foreach ($split in @('train', 'val', 'test')) {
    if ($namesBySplit[$split].Count -ne $expectedCounts[$split]) {
        throw "Expected $($expectedCounts[$split]) $split rows, found $($namesBySplit[$split].Count). Refusing to delete against an unexpected split."
    }

    $set = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($name in $namesBySplit[$split]) {
        if (-not $set.Add($name)) {
            throw "Duplicate filename '$name' in the $split split."
        }
    }
    $setsBySplit[$split] = $set
}

foreach ($name in $setsBySplit.train) {
    if ($setsBySplit.val.Contains($name) -or $setsBySplit.test.Contains($name)) {
        throw "A train filename also appears in val/test: $name"
    }
}

$trainFilesPresent = [System.Collections.Generic.List[object]]::new()
$trainFilesMissing = [System.Collections.Generic.List[string]]::new()
[long]$bytesToFree = 0
foreach ($name in $namesBySplit.train) {
    $path = Join-Path $mriRootPath $name
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $file = Get-Item -LiteralPath $path -Force
        if (($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "Train entry is a reparse point; refusing to remove it: $path"
        }
        $trainFilesPresent.Add($file)
        $bytesToFree += $file.Length
    }
    else {
        # Missing train files are allowed so a previously interrupted cleanup can be resumed.
        $trainFilesMissing.Add($name)
    }
}

$valTestNames = @($namesBySplit.val) + @($namesBySplit.test)
$missingValTest = @(
    $valTestNames | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $mriRootPath $_) -PathType Leaf)
    }
)
if ($missingValTest.Count -gt 0) {
    throw "$($missingValTest.Count) val/test files are already missing. Refusing to proceed. First missing file: $($missingValTest[0])"
}

$rootFileCount = @(Get-ChildItem -LiteralPath $mriRootPath -File).Count
$gibToFree = [Math]::Round($bytesToFree / 1GB, 2)

Write-Host "Split source: $csvPath"
Write-Host "MRI directory: $mriRootPath"
Write-Host "Train files present and eligible: $($trainFilesPresent.Count) / $($namesBySplit.train.Count)"
Write-Host "Train files already absent: $($trainFilesMissing.Count)"
Write-Host "Val files verified and preserved: $($namesBySplit.val.Count)"
Write-Host "Test files verified and preserved: $($namesBySplit.test.Count)"
Write-Host "Current files directly in MRI_Numpy: $rootFileCount"
Write-Host "Estimated space to free: $gibToFree GiB"
Write-Warning 'This follows data\unified_xray_mri_label.csv. Older train.csv/validation.csv/test.csv files use a different split and may label some of these files differently.'

if (-not $Delete) {
    Write-Host 'Preview only; nothing was deleted. Run again with -Delete to continue.'
    return
}

$confirmation = Read-Host "To permanently delete only these $($trainFilesPresent.Count) train files, type DELETE TRAIN"
if ($confirmation -cne 'DELETE TRAIN') {
    Write-Host 'Canceled; nothing was deleted.'
    return
}

$deletedCount = 0
foreach ($file in $trainFilesPresent) {
    Remove-Item -LiteralPath $file.FullName -Force
    if (Test-Path -LiteralPath $file.FullName) {
        throw "Deletion verification failed for $($file.FullName)"
    }
    $deletedCount++
}

$remainingTrain = @(
    $namesBySplit.train | Where-Object {
        Test-Path -LiteralPath (Join-Path $mriRootPath $_) -PathType Leaf
    }
)
$missingValTestAfter = @(
    $valTestNames | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $mriRootPath $_) -PathType Leaf)
    }
)
if ($remainingTrain.Count -gt 0) {
    throw "Cleanup incomplete: $($remainingTrain.Count) train files remain. Re-run the script with -Delete to resume."
}
if ($missingValTestAfter.Count -gt 0) {
    throw "Unexpectedly missing val/test files after cleanup: $($missingValTestAfter.Count)"
}

$rootFileCountAfter = @(Get-ChildItem -LiteralPath $mriRootPath -File).Count
Write-Host "Deleted train files this run: $deletedCount"
Write-Host "Train files still present: $($remainingTrain.Count)"
Write-Host "Val/test files missing: $($missingValTestAfter.Count)"
Write-Host "Files directly in MRI_Numpy after cleanup: $rootFileCountAfter"
Write-Host "Estimated space freed: $gibToFree GiB"
