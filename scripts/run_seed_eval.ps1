# Sequential HPatches test-split evaluation for all 8 runs in results/sweep_seeds/
$ErrorActionPreference = 'Continue'

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$sweepRoot = "results\sweep_seeds"
New-Item -ItemType Directory -Force -Path $sweepRoot | Out-Null
$logFile = Join-Path $sweepRoot "eval_log.txt"

function Write-Log {
    param([string]$Message)
    $Message | Tee-Object -FilePath $logFile -Append
}

$configs = @('lam0.1_step0.01', 'lam0.1_step0')
$folds   = @(0, 1)
$seeds   = @(100, 200)

$total = $configs.Count * $folds.Count * $seeds.Count
$idx = 0
$completedCount = 0
$completedSeconds = 0.0

Write-Log "=== Seed evaluation started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="

foreach ($config in $configs) {
    foreach ($fold in $folds) {
        foreach ($seed in $seeds) {
            $idx++
            $dir = "$sweepRoot\$config\fold${fold}_seed${seed}"
            $testCsv = "$dir\test_pairs.csv"
            $evalDir = "$dir\eval_summary"
            $startStr = Get-Date -Format 'HH:mm:ss'

            Write-Log "[$idx/$total] $config fold$fold seed$seed started $startStr"

            if (Test-Path $testCsv) {
                $remainingRuns = $total - $idx
                $etaText = if ($completedCount -gt 0) {
                    "$([math]::Round((($completedSeconds / $completedCount) * $remainingRuns) / 60.0, 2)) min"
                } else {
                    "N/A"
                }
                Write-Log "SKIP: $testCsv already exists (remaining runs: $remainingRuns, est. remaining: $etaText)"
                continue
            }

            if (-not (Test-Path $dir)) {
                Write-Log "ERROR: Run directory not found: $dir"
                exit 1
            }

            $sw = [System.Diagnostics.Stopwatch]::StartNew()

            & .\.venv\Scripts\python.exe -u scripts/benchmark_folds.py `
                --fold $fold --split test --models-dir $dir --out-csv $testCsv --force 2>&1 |
                Tee-Object -FilePath $logFile -Append
            if ($LASTEXITCODE -ne 0) {
                Write-Log "ERROR: benchmark_folds.py failed for $dir (exit code $LASTEXITCODE)"
                exit $LASTEXITCODE
            }

            & .\.venv\Scripts\python.exe -u scripts/aggregate_folds.py `
                --csv $testCsv --out-dir $evalDir 2>&1 |
                Tee-Object -FilePath $logFile -Append
            if ($LASTEXITCODE -ne 0) {
                Write-Log "ERROR: aggregate_folds.py failed for $dir (exit code $LASTEXITCODE)"
                exit $LASTEXITCODE
            }

            $sw.Stop()
            $completedCount++
            $completedSeconds += $sw.Elapsed.TotalSeconds
            $tookMin = [math]::Round($sw.Elapsed.TotalMinutes, 2)
            $remainingRuns = $total - $idx
            $etaMin = [math]::Round((($completedSeconds / $completedCount) * $remainingRuns) / 60.0, 2)

            Write-Log "[$idx/$total] $config fold$fold seed$seed finished, took $tookMin min | remaining runs: $remainingRuns, est. remaining: $etaMin min"
        }
    }
}

Write-Log "=== Seed evaluation completed $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
