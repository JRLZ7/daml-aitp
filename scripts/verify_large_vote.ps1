$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$e052 = 'outputs/E052-convnextv2-large-svm-v1'
$e053 = 'outputs/E053-large-six-member-equal-v1'
$proof = Get-Content "$e053/metrics.json" -Raw | ConvertFrom-Json
if (-not $proof.gate_met -or (Test-Path "$e052/full-image-recheck")) { throw 'Expected an unverified passing candidate' }
$status = 'failed'
try {
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.classifier_screen evaluate --checkpoint "$e052/best_bundle.joblib" --data-dir data --split-dir splits --device cpu --cpu-threads 4 --batch-size 4 --output-dir "$e052/full-image-recheck" --reference-predictions "$e052/val_predictions.csv" *> "$e052/verify.console.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { throw "E052 image verification exited with code $code" }
    $status = 'completed'
} finally {
    @{status=$status;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content "$e052/verify.completion.json"
}
