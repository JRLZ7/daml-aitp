$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HOME = Join-Path (Get-Location) 'outputs/huggingface-e051'
$runId = 'E051-convnextv2-large-frozen-v1'
$signal = "outputs/$runId.completion.json"
if ((Test-Path "outputs/$runId") -or (Test-Path $signal)) { throw 'E051 already launched' }
$status = 'failed'
try {
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.train --config configs/convnextv2_large_frozen.yaml --run-id $runId --owner Codex *> "outputs/$runId.console.log"
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { throw "E051 exited with code $code" }
    $status = 'completed'
} finally {
    @{status=$status;run_id=$runId;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content $signal
}
