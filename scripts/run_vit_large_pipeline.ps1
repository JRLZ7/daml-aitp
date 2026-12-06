$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HOME = Join-Path (Get-Location) 'outputs/huggingface-e054'
$signal = 'outputs/vit-large-pipeline.completion.json'
$stage = 'E054'
$status = 'failed'
if ((Test-Path $signal) -or (Test-Path 'outputs/E054-vit-large-frozen-v1') -or
    (Test-Path 'outputs/E055-vit-large-svm-v1') -or (Test-Path 'outputs/E056-vit-large-replacement-v1')) {
    throw 'Pipeline already reserved'
}
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class VitLargePipelinePower {
    [DllImport("kernel32.dll", SetLastError=true)] public static extern uint SetThreadExecutionState(uint flags);
}
'@
try {
    [VitLargePipelinePower]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.train --config configs/vit_large_frozen.yaml --run-id E054-vit-large-frozen-v1 --owner Codex *> 'outputs/E054-vit-large-frozen-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E054 failed' }
    $stage = 'E055'
    & .venv/Scripts/python.exe -u -m src.svm_search --config configs/vit_large_svm.yaml --run-id E055-vit-large-svm-v1 --owner Codex *> 'outputs/E055-vit-large-svm-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E055 failed' }
    $stage = 'E056'
    & .venv/Scripts/python.exe -u -m src.large_ensemble_check --vit-replacement *> 'outputs/E056-vit-large-replacement-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E056 failed' }
    $status = 'completed'
} catch {
    $_ | Out-String | Set-Content 'outputs/vit-large-pipeline.failure.txt'
    throw
} finally {
    [VitLargePipelinePower]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{status=$status;stage=$stage;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content $signal
}
