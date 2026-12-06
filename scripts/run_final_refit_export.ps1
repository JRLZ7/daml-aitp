$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (Test-Path 'outputs/S007-E047-fullfit-recovery-v1') { throw 'S007 already reserved' }
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class RefitExportPower {
 [DllImport("kernel32.dll", SetLastError=true)] public static extern uint SetThreadExecutionState(uint flags);
}
'@
try {
    if ([RefitExportPower]::SetThreadExecutionState([uint32]2147483649) -eq 0) {
        throw 'Temporary idle-sleep request failed'
    }
    @{active=$true;controller_pid=$PID;scope='S007 temporary idle activity only'} |
        ConvertTo-Json | Set-Content 'outputs/S007-final-refit-awake.json'
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.final_refit predict --config configs/e047_final_refit.yaml --run-dir outputs/F001-E047-all-labeled-v1 --run-id S007-E047-fullfit-recovery-v1 --owner Codex --output submissions/final/E047_fullfit_S007.csv --reuse-test-features outputs/S006-E047-fullfit-v1 *> outputs/S007-E047-fullfit-recovery-v1.console.log
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($exitCode -ne 0) { throw 'S007 export failed; inspect failure/log' }
} catch {
    $_ | Out-String | Set-Content 'outputs/S007-controller-failure.txt'
    throw
} finally {
    [RefitExportPower]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{active=$false;controller_pid=$PID;released_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content 'outputs/S007-final-refit-awake.json'
}
