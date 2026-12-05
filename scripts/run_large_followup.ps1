$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$finished = 'outputs/large-followup.completion.json'
if ((Test-Path $finished) -or (Test-Path 'outputs/E052-convnextv2-large-svm-v1') -or
    (Test-Path 'outputs/E053-large-six-member-equal-v1')) { throw 'Follow-up already exists' }
$stage = 'waiting_for_E051'
$status = 'failed'
try {
    $info = Get-Content 'outputs/E051-controller.json' -Raw | ConvertFrom-Json
    $running = Get-Process -Id $info.controller_pid -ErrorAction SilentlyContinue
    if ($running -and ([datetime]$info.started_utc).ToUniversalTime() -eq $running.StartTime.ToUniversalTime()) {
        Wait-Process -InputObject $running -ErrorAction SilentlyContinue
    }
    $proof = Get-Content 'outputs/E051-convnextv2-large-frozen-v1.completion.json' -Raw | ConvertFrom-Json
    if ($proof.status -ne 'completed') { throw 'E051 did not complete' }
    $stage = 'E052'
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.svm_search --config configs/convnextv2_large_svm.yaml --run-id E052-convnextv2-large-svm-v1 --owner Codex *> 'outputs/E052-convnextv2-large-svm-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E052 failed' }
    $stage = 'E053'
    & .venv/Scripts/python.exe -u -m src.large_ensemble_check *> 'outputs/E053-large-six-member-equal-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E053 failed' }
    $status = 'completed'
} catch {
    $_ | Out-String | Set-Content 'outputs/large-followup.failure.txt'
    throw
} finally {
    @{status=$status;stage=$stage;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content $finished
}
