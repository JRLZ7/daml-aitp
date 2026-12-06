$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HOME = Join-Path (Get-Location) 'outputs/huggingface-e059'
$signal = 'outputs/maxvit-xl-pipeline.completion.json'
$status = 'failed'
$stage = 'E059'
$benchmark = Get-Content 'outputs/E059-source-audit/benchmark.json' -Raw | ConvertFrom-Json
if ($benchmark.samples -ne 16 -or $benchmark.available_system_gib -lt 2 -or
    $benchmark.source.identifier -ne 'maxvit_xlarge_tf_224.in21k') { throw 'Expected a successful MaxViT XL benchmark with memory headroom' }
if ((Test-Path $signal) -or (Test-Path 'outputs/E059-maxvit-xl-frozen-v1') -or
    (Test-Path 'outputs/E060-maxvit-xl-svm-v1') -or (Test-Path 'outputs/E061-maxvit-xl-seven-member-v1')) {
    throw 'Pipeline already reserved'
}
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class MaxVitXlPipelinePower {
    [DllImport("kernel32.dll", SetLastError=true)] public static extern uint SetThreadExecutionState(uint flags);
}
'@
try {
    [MaxVitXlPipelinePower]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.train --config configs/maxvit_xl_frozen.yaml --run-id E059-maxvit-xl-frozen-v1 --owner Codex *> 'outputs/E059-maxvit-xl-frozen-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E059 failed' }
    $stage = 'E060'
    & .venv/Scripts/python.exe -u -m src.svm_search --config configs/maxvit_xl_svm.yaml --run-id E060-maxvit-xl-svm-v1 --owner Codex *> 'outputs/E060-maxvit-xl-svm-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E060 failed' }
    $stage = 'E061'
    & .venv/Scripts/python.exe -u -m src.seven_member_vote --maxvit-xl *> 'outputs/E061-maxvit-xl-seven-member-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'E061 failed' }
    $status = 'completed'
} catch {
    $_ | Out-String | Set-Content 'outputs/maxvit-xl-pipeline.failure.txt'
    throw
} finally {
    [MaxVitXlPipelinePower]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{status=$status;stage=$stage;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content $signal
}
