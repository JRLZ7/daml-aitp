param([ValidateSet('context','training')][string]$Phase)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
function Invoke-RecordedRun([string]$RunId, [string[]]$Arguments) {
    if (Test-Path -LiteralPath "outputs/$RunId") { throw "Output already exists: $RunId" }
    $ErrorActionPreference = 'Continue'
    & $python -u @Arguments *> "outputs/$RunId.console.log"
    $ErrorActionPreference = 'Stop'
    if ($LASTEXITCODE -ne 0) { throw "Run failed: $RunId; see its console log" }
    Write-Output "Completed $RunId"
}
function Target-Reached {
    foreach ($run in @('E043-context-recovery-v1','E044-mixup-recovery-v1','E042-calibrated-context-v1')) {
        $path = "outputs/$run/metrics.json"
        if (Test-Path -LiteralPath $path) {
            $metrics = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
            if ($metrics.any_variant_reaches_target) { return $true }
        }
    }
    return $false
}
try {
    if ($Phase -eq 'context') {
        Invoke-RecordedRun 'E043-context-recovery-v1' @('-m','src.context_voting','evaluate','--config','configs/context_recovery.yaml','--run-id','E043-context-recovery-v1','--owner','Codex')
        if (-not (Target-Reached)) {
            Invoke-RecordedRun 'E042-calibrated-context-v1' @('-m','src.temperature_voting','combine-context','--config','configs/calibrated_context_recovery.yaml','--run-id','E042-calibrated-context-v1','--owner','Codex')
        }
    } else {
        Invoke-RecordedRun 'E044-mixup-recovery-v1' @('-m','src.augmented_finetune','--config','configs/mixup_recovery.yaml','--run-id','E044-mixup-recovery-v1','--owner','Codex')
        while (-not (Test-Path 'outputs/context-recovery-controller.completed.json')) {
            if (Test-Path 'outputs/context-recovery-controller.failed.txt') { throw 'Context controller failed; inspect before deeper training' }
            Start-Sleep -Seconds 15
        }
        if (-not (Target-Reached)) {
            Invoke-RecordedRun 'E035-deeper-prefix-cache-v1' @('-m','src.deeper_cache','--config','configs/deeper_mixup.yaml','--run-id','E035-deeper-prefix-cache-v1','--owner','Codex')
            if (-not (Target-Reached)) {
                Invoke-RecordedRun 'E036-deeper-mixup-v1' @('-m','src.augmented_finetune','--config','configs/deeper_mixup.yaml','--run-id','E036-deeper-mixup-v1','--owner','Codex')
            }
        }
    }
    @{phase=$Phase;completed_utc=(Get-Date).ToUniversalTime().ToString('o');resume_backbones=$false} |
        ConvertTo-Json | Set-Content "outputs/$Phase-recovery-controller.completed.json"
} catch {
    $_ | Out-String | Set-Content "outputs/$Phase-recovery-controller.failed.txt"
    throw
}
