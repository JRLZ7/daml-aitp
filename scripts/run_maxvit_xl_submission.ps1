$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$signal = 'outputs/maxvit-xl-submission.completion.json'
$status = 'failed'
$stage = 'image_verification'
if ((Test-Path $signal) -or (Test-Path 'outputs/F003-maxvit-xl-all-labeled-v1') -or
    (Test-Path 'outputs/S009-maxvit-xl-seven-member-v1')) { throw 'Final-fit pipeline already exists' }
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class MaxVitXlExportPower {
    [DllImport("kernel32.dll", SetLastError=true)] public static extern uint SetThreadExecutionState(uint flags);
}
'@
try {
    [MaxVitXlExportPower]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    $info = Get-Content 'outputs/E060-verify-controller.json' -Raw | ConvertFrom-Json
    $controller = Get-Process -Id $info.controller_pid -ErrorAction SilentlyContinue
    if ($controller -and $controller.StartTime.ToUniversalTime() -eq ([datetime]$info.started_utc).ToUniversalTime()) {
        $controller.WaitForExit()
    }
    $proof = Get-Content 'outputs/E060-maxvit-xl-svm-v1/verify.completion.json' -Raw | ConvertFrom-Json
    if ($proof.status -ne 'completed') { throw 'E060 image verification did not pass' }
    $stage = 'F003'
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.large_final_submission refit --maxvit-xl *> 'outputs/F003-maxvit-xl-all-labeled-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'F003 failed' }
    $stage = 'S009'
    & .venv/Scripts/python.exe -u -m src.large_final_submission export --maxvit-xl --output submissions/final/E047_plus_MaxViT_XL_S009.csv *> 'outputs/S009-maxvit-xl-seven-member-v1.console.log'
    if ($LASTEXITCODE -ne 0) { throw 'S009 failed' }
    $status = 'completed'
} catch {
    $_ | Out-String | Set-Content 'outputs/maxvit-xl-submission.failure.txt'
    throw
} finally {
    [MaxVitXlExportPower]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{status=$status;stage=$stage;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content $signal
}
