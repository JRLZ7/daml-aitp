$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$runId = 'E058-large-spatial-pooling-v1'
$signal = "outputs/$runId.controller-completion.json"
if ((Test-Path "outputs/$runId") -or (Test-Path $signal)) { throw 'E058 already launched' }
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class E058Power {
    [DllImport("kernel32.dll", SetLastError=true)] public static extern uint SetThreadExecutionState(uint flags);
}
'@
$status = 'failed'
try {
    [E058Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
    $ErrorActionPreference = 'Continue'
    & .venv/Scripts/python.exe -u -m src.spatial_pooling --run-id $runId *> "outputs/$runId.console.log"
    if ($LASTEXITCODE -ne 0) { throw "E058 exited with code $LASTEXITCODE" }
    $status = 'completed'
} finally {
    [E058Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{status=$status;run_id=$runId;finished_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content $signal
}
