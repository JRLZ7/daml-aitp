param([Parameter(Mandatory=$true)][int]$ControllerPid,
      [ValidateSet('convnext384','category','deeper')][string]$ControllerKind='convnext384')
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$controller = Get-CimInstance Win32_Process -Filter "ProcessId=$ControllerPid"
$patterns = @{convnext384='*run_convnext384_upgrade.ps1*';category='*-m src.category_voting train*';
              deeper='*run_deeper_improvement.ps1*'}
if (-not $controller -or $controller.CommandLine -notlike $patterns[$ControllerKind]) {
    throw 'Expected the authorized experiment controller process'
}
$started = (Get-Process -Id $ControllerPid).StartTime.ToUniversalTime()
$authorization = Get-Content 'outputs/current_improvements_control.json' -Raw | ConvertFrom-Json
if (-not $authorization.authorized -or $authorization.stop_requested) { throw 'Pipeline is not authorized to continue' }
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class CpuExperimentPowerRequest {
    [DllImport("kernel32.dll", SetLastError=true)]
    public static extern uint SetThreadExecutionState(uint flags);
}
'@
try {
    if ([CpuExperimentPowerRequest]::SetThreadExecutionState([uint32]2147483649) -eq 0) {
        throw 'Could not request temporary system activity'
    }
    @{active=$true;controller_pid=$ControllerPid;controller_kind=$ControllerKind;controller_started_utc=$started.ToString('o');
      scope='Temporary idle-sleep request only; display/manual sleep unchanged'} |
        ConvertTo-Json | Set-Content 'outputs/pipeline-awake.status.json'
    Write-Output 'Temporary idle-sleep request active for the current pipeline'
    while ($true) {
        Start-Sleep -Seconds 30
        $process = Get-Process -Id $ControllerPid -ErrorAction SilentlyContinue
        if (-not $process -or $process.StartTime.ToUniversalTime() -ne $started) { break }
        $control = Get-Content 'outputs/current_improvements_control.json' -Raw | ConvertFrom-Json
        if (-not $control.authorized -or $control.stop_requested) { break }
    }
} finally {
    [CpuExperimentPowerRequest]::SetThreadExecutionState([uint32]2147483648) | Out-Null
    @{active=$false;released_utc=(Get-Date).ToUniversalTime().ToString('o');controller_pid=$ControllerPid} |
        ConvertTo-Json | Set-Content 'outputs/pipeline-awake.status.json'
}
