$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$run = 'outputs/E060-maxvit-xl-svm-v1'
$comparison = Get-Content 'outputs/E061-maxvit-xl-seven-member-v1/metrics.json' -Raw | ConvertFrom-Json
if (-not $comparison.gate_met -or (Test-Path "$run/full-image-recheck")) { throw 'Expected an unverified passing candidate' }
$status = 'failed'
try {
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.classifier_screen evaluate --checkpoint "$run/best_bundle.joblib" --data-dir data --split-dir splits --device cpu --cpu-threads 4 --batch-size 4 --output-dir "$run/full-image-recheck" --reference-predictions "$run/val_predictions.csv" *> "$run/verify.console.log"
    if ($LASTEXITCODE -ne 0) { throw 'E060 failed fresh-image verification' }
    $status = 'completed'
} finally {
    @{status=$status;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content "$run/verify.completion.json"
}
