$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$e052 = 'outputs/E052-convnextv2-large-svm-v1'
$signal = 'outputs/large-submission.completion.json'
if ((Test-Path $signal) -or (Test-Path 'outputs/F002-large-svm-all-labeled-v1') -or
    (Test-Path 'outputs/S008-large-six-member-submission-v1')) { throw 'Final-fit pipeline already exists' }
$status = 'failed'
$stage = 'image_verification'
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class LargeSubmissionPower {
    [DllImport("kernel32.dll", SetLastError=true)] public static extern uint SetThreadExecutionState(uint flags);
}
'@
try {
    [LargeSubmissionPower]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    $info = Get-Content 'outputs/E052-verify-controller.json' -Raw | ConvertFrom-Json
    $controller = Get-Process -Id $info.controller_pid -ErrorAction SilentlyContinue
    if ($controller -and $controller.StartTime.ToUniversalTime() -eq ([datetime]$info.started_utc).ToUniversalTime()) {
        $controller.WaitForExit()
    }
    $proof = Get-Content "$e052/verify.completion.json" -Raw | ConvertFrom-Json
    if ($proof.status -ne 'completed') { throw 'Image verification did not pass' }
    $stage = 'F002'
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.large_final_submission refit *> 'outputs/F002-large-svm-all-labeled-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'F002 failed' }
    $stage = 'S008'
    & .venv/Scripts/python.exe -u -m src.large_final_submission export --output submissions/final/E047_plus_Large_S008.csv *> 'outputs/S008-large-six-member-submission-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'S008 failed' }
    $status = 'completed'
} catch {
    $_ | Out-String | Set-Content 'outputs/large-submission.failure.txt'
    throw
} finally {
    [LargeSubmissionPower]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{status=$status;stage=$stage;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content $signal
}
