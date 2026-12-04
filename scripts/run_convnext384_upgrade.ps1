$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
$env:HF_HUB_CACHE = Join-Path (Get-Location) 'outputs/huggingface-cache'
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
function Invoke-Checked([string]$LogName, [string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    & $python -u @Arguments *> "outputs/$LogName.console.log"
    $ErrorActionPreference = 'Stop'
    if ($LASTEXITCODE -ne 0) { throw "Failed $LogName; see console log" }
    Write-Output "Completed $LogName"
}
function Assert-Authorized {
    $control = Get-Content 'outputs/current_improvements_control.json' -Raw | ConvertFrom-Json
    if (-not $control.authorized -or $control.stop_requested) { throw 'Improvement run is stopped or unauthorized' }
    foreach ($entry in $control.config_sha256.PSObject.Properties) {
        if ((Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.Value) {
            throw "Run configuration changed: $($entry.Name)"
        }
    }
}
function Set-Phase([string]$Name) {
    @{phase=$Name;updated_utc=(Get-Date).ToUniversalTime().ToString('o');resume_backbones=$false} |
        ConvertTo-Json | Set-Content 'outputs/convnext384-resumed.schedule.json'
}
try {
    Assert-Authorized
    if ((Test-Path 'outputs/E045-convnext384-frozen-v1') -or (Test-Path 'outputs/E046-convnext384-svm-v1')) { throw 'Upgrade run already exists' }
    Set-Phase 'E045_training'
    Invoke-Checked 'E045-convnext384-frozen-v1' @('-m','src.train','--config','configs/convnext384_frozen.yaml','--run-id','E045-convnext384-frozen-v1','--owner','Codex','--device','cpu')
    Assert-Authorized
    Set-Phase 'E045_image_verification'
    Invoke-Checked 'E045-convnext384-frozen-v1-verification' @('-m','src.evaluate','--checkpoint','outputs/E045-convnext384-frozen-v1/best.pt','--data-dir','data','--split-dir','splits','--output-dir','outputs/E045-convnext384-frozen-v1/full-image-recheck','--batch-size','4','--cpu-threads','4','--device','cpu','--reference-predictions','outputs/E045-convnext384-frozen-v1/val_predictions.csv')
    Assert-Authorized
    Set-Phase 'E046_fitting_cv_and_training'
    Invoke-Checked 'E046-convnext384-svm-v1' @('-m','src.svm_search','--config','configs/convnext384_svm.yaml','--run-id','E046-convnext384-svm-v1','--owner','Codex')
    Assert-Authorized
    Set-Phase 'E046_image_verification'
    Invoke-Checked 'E046-convnext384-svm-v1-verification' @('-m','src.classifier_screen','evaluate','--checkpoint','outputs/E046-convnext384-svm-v1/best_bundle.joblib','--data-dir','data','--split-dir','splits','--output-dir','outputs/E046-convnext384-svm-v1/full-image-recheck','--batch-size','4','--cpu-threads','4','--device','cpu','--reference-predictions','outputs/E046-convnext384-svm-v1/val_predictions.csv')
    Set-Phase 'E045_E046_verified_complete'
} catch {
    $_ | Out-String | Set-Content 'outputs/convnext384-resumed.failed.txt'
    Set-Phase 'failed'
    throw
}
