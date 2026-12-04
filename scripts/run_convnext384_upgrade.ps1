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
try {
    while (-not ((Test-Path 'outputs/context-recovery-controller.completed.json') -and
                 (Test-Path 'outputs/E044-mixup-recovery-v1/metrics.json'))) {
        if ((Test-Path 'outputs/context-recovery-controller.failed.txt') -or
            (Test-Path 'outputs/training-recovery-controller.failed.txt')) { throw 'Recovery failed; inspect before upgrade' }
        Start-Sleep -Seconds 15
    }
    $reached = $false
    foreach ($run in @('E043-context-recovery-v1','E044-mixup-recovery-v1','E042-calibrated-context-v1')) {
        if (Test-Path "outputs/$run/metrics.json") {
            $m = Get-Content "outputs/$run/metrics.json" -Raw | ConvertFrom-Json
            if ($m.any_variant_reaches_target) { $reached = $true }
        }
    }
    if (-not $reached) {
        if ((Test-Path 'outputs/E045-convnext384-frozen-v1') -or (Test-Path 'outputs/E046-convnext384-svm-v1')) { throw 'Upgrade run already exists' }
        Invoke-Checked 'E045-convnext384-frozen-v1' @('-m','src.train','--config','configs/convnext384_frozen.yaml','--run-id','E045-convnext384-frozen-v1','--owner','Codex','--device','cpu')
        Invoke-Checked 'E045-convnext384-frozen-v1-verification' @('-m','src.evaluate','--checkpoint','outputs/E045-convnext384-frozen-v1/best.pt','--data-dir','data','--split-dir','splits','--output-dir','outputs/E045-convnext384-frozen-v1/full-image-recheck','--batch-size','4','--cpu-threads','2','--device','cpu','--reference-predictions','outputs/E045-convnext384-frozen-v1/val_predictions.csv')
        $metrics = Get-Content 'outputs/E045-convnext384-frozen-v1/metrics.json' -Raw | ConvertFrom-Json
        if ($metrics.correct -lt 981) {
            Invoke-Checked 'E046-convnext384-svm-v1' @('-m','src.svm_search','--config','configs/convnext384_svm.yaml','--run-id','E046-convnext384-svm-v1','--owner','Codex')
            Invoke-Checked 'E046-convnext384-svm-v1-verification' @('-m','src.classifier_screen','evaluate','--checkpoint','outputs/E046-convnext384-svm-v1/best_bundle.joblib','--data-dir','data','--split-dir','splits','--output-dir','outputs/E046-convnext384-svm-v1/full-image-recheck','--batch-size','4','--cpu-threads','2','--device','cpu','--reference-predictions','outputs/E046-convnext384-svm-v1/val_predictions.csv')
        }
    }
    @{completed_utc=(Get-Date).ToUniversalTime().ToString('o');resume_backbones=$false} | ConvertTo-Json | Set-Content 'outputs/convnext384-controller.completed.json'
} catch {
    $_ | Out-String | Set-Content 'outputs/convnext384-controller.failed.txt'
    throw
}
