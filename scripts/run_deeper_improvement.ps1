$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = Join-Path (Get-Location) '.venv/Scripts/python.exe'
function Assert-Authorized {
    $control = Get-Content 'outputs/current_improvements_control.json' -Raw | ConvertFrom-Json
    if (-not $control.authorized -or $control.stop_requested) { throw 'Deeper run stopped or unauthorized' }
    $expected = $control.config_sha256.'configs/deeper_mixup.yaml'
    if (-not $expected -or (Get-FileHash 'configs/deeper_mixup.yaml').Hash.ToLowerInvariant() -ne $expected) {
        throw 'Deeper configuration differs from the authorized recipe'
    }
    foreach ($entry in $control.deeper_reference_sha256.PSObject.Properties) {
        if ((Get-FileHash -LiteralPath $entry.Name).Hash.ToLowerInvariant() -ne $entry.Value) { throw 'Reference ensemble source changed' }
    }
}
function Set-Phase([string]$Phase) {
    @{phase=$Phase;updated_utc=(Get-Date).ToUniversalTime().ToString('o');resume_backbones=$false} |
        ConvertTo-Json | Set-Content 'outputs/deeper-improvement.schedule.json'
}
try {
    Assert-Authorized
    if ((Test-Path 'outputs/E035-deeper-prefix-cache-v1') -or (Test-Path 'outputs/E036-deeper-mixup-v1')) { throw 'Deeper run output already exists' }
    Set-Phase 'E035_caching'
    $ErrorActionPreference = 'Continue'
    & $python -u -m src.deeper_cache --config configs/deeper_mixup.yaml --run-id E035-deeper-prefix-cache-v1 --owner Codex *> outputs/E035-deeper-prefix-cache-v1.console.log
    $ErrorActionPreference = 'Stop'
    if ($LASTEXITCODE -ne 0) { throw 'E035 cache failed; see its log' }
    Set-Phase 'waiting_for_training_preflight'
    while (-not (Test-Path 'outputs/deeper-training-ready.json')) { Assert-Authorized; Start-Sleep -Seconds 15 }
    Assert-Authorized
    $ready = Get-Content 'outputs/deeper-training-ready.json' -Raw | ConvertFrom-Json
    if (-not $ready.passed -or $ready.config_sha256 -ne (Get-FileHash 'configs/deeper_mixup.yaml').Hash.ToLowerInvariant()) { throw 'Deeper training preflight is not current' }
    foreach ($entry in $ready.implementation_sha256.PSObject.Properties) {
        if ((Get-FileHash -LiteralPath $entry.Name).Hash.ToLowerInvariant() -ne $entry.Value) { throw 'Training implementation changed after preflight' }
    }
    Set-Phase 'E036_training_and_image_verification'
    $ErrorActionPreference = 'Continue'
    & $python -u -m src.augmented_finetune --config configs/deeper_mixup.yaml --run-id E036-deeper-mixup-v1 --owner Codex *> outputs/E036-deeper-mixup-v1.console.log
    $ErrorActionPreference = 'Stop'
    if ($LASTEXITCODE -ne 0) { throw 'E036 training/verification failed; see its log' }
    Set-Phase 'verified_complete'
} catch {
    $_ | Out-String | Set-Content 'outputs/deeper-improvement.failed.txt'
    Set-Phase 'failed'
    throw
}
