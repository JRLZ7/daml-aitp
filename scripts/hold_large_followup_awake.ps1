$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$info = Get-Content 'outputs/large-followup.controller.json' -Raw | ConvertFrom-Json
$controller = Get-Process -Id $info.controller_pid
$command = Get-CimInstance Win32_Process -Filter "ProcessId=$($controller.Id)"
if ($controller.StartTime.ToUniversalTime() -ne ([datetime]$info.started_utc).ToUniversalTime() -or
    $command.CommandLine -notlike '*run_large_followup.ps1*') { throw 'Unexpected controller identity' }
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class LargeFollowupPower {
    [DllImport("kernel32.dll", SetLastError=true)] public static extern uint SetThreadExecutionState(uint flags);
}
'@
$path = 'outputs/large-followup.awake.json'
try {
    if ([LargeFollowupPower]::SetThreadExecutionState([uint32]2147483649) -eq 0) {
        throw 'Windows did not accept the temporary activity request'
    }
    @{active=$true;controller_pid=$controller.Id;helper_pid=$PID} | ConvertTo-Json | Set-Content $path
    $controller.WaitForExit()
} finally {
    [LargeFollowupPower]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{active=$false;controller_pid=$controller.Id;helper_pid=$PID} | ConvertTo-Json | Set-Content $path
}
