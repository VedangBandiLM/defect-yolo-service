<#
.SYNOPSIS
Removes the defect-yolo-service Windows service and scheduled task; with -RemoveFiles also the program folder, with
-RemoveData also the data folder (jobs, models, logs).

.DESCRIPTION
In an administrator Windows PowerShell:

    powershell -NoProfile -ExecutionPolicy Bypass -File C:\DefectYolo\install\Uninstall-DefectYolo.ps1 -RemoveFiles

Folders are deleted only when they carry the marker file the installer wrote (.defect-yolo-install in the program
folder, .defect-yolo-data in the data folder), never a drive root or a system folder, and only after you confirm
(-Force skips the question). -WhatIf shows what would happen. The data folder is kept unless -RemoveData is given,
so trained models survive an uninstall.

.PARAMETER InstallDir
The program folder. Default: the folder above this script when it holds install.json, else C:\DefectYolo.
.PARAMETER DataDir
Default: the one in install.json, else C:\ProgramData\DefectYolo.
.PARAMETER Force
Delete without asking (-Confirm:$false does not get through powershell -File).
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [string] $InstallDir,
    [string] $DataDir,
    [switch] $RemoveFiles,
    [switch] $RemoveData,
    [switch] $Force
)

$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 leaves $PSScriptRoot empty in param() defaults when started with -File, so it is set here
$here = $PSScriptRoot
if (-not $here) { $here = Split-Path -Parent $MyInvocation.MyCommand.Path }
. (Join-Path $here 'DefectYolo.Common.ps1')
if (-not $InstallDir) {
    # the copy in <program folder>\install checks the folder above it; elsewhere the default program folder
    $InstallDir = 'C:\DefectYolo'
    $above = Split-Path -Parent $here
    if ($above -and (Test-Path -LiteralPath (Join-Path $above 'install.json'))) { $InstallDir = $above }
}
$failures = 0
if ($Force) { $ConfirmPreference = 'None' }  # no questions; -WhatIf still only shows

try { $InstallDir = Assert-SafeRoot $InstallDir } catch { Write-Step FAIL $_.Exception.Message; exit 1 }
$infoFile = Join-Path $InstallDir 'install.json'
if (-not $DataDir) {
    $DataDir = Join-Path $env:ProgramData 'DefectYolo'
    if (Test-Path -LiteralPath $infoFile) {
        try { $DataDir = (Get-Content -LiteralPath $infoFile -Raw -Encoding UTF8 | ConvertFrom-Json).paths.dataDir } catch { }
    }
}
try { $DataDir = Assert-SafeRoot $DataDir } catch { Write-Step FAIL $_.Exception.Message; exit 1 }

Write-Host 'defect-yolo-service uninstaller' -ForegroundColor Cyan
Write-Host "  program folder  $InstallDir$(if ($RemoveFiles) { '  (will be deleted)' } else { '  (kept)' })"
Write-Host "  data folder     $DataDir$(if ($RemoveData) { '  (will be deleted)' } else { '  (kept)' })"

$svc = Get-Service -Name $DY.ServiceName -ErrorAction SilentlyContinue
$task = Get-ScheduledTask -TaskName $DY.TaskName -ErrorAction SilentlyContinue
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (($svc -or $task) -and -not $isAdmin -and -not $WhatIfPreference) {
    Write-Step FAIL 'Removing the service and the task needs administrator rights: open Windows PowerShell with "Run as administrator".'
    exit 1
}

Write-Section 'Service and task'
if ($svc) {
    if ($PSCmdlet.ShouldProcess($DY.ServiceName, 'stop and delete the Windows service')) {
        if ($svc.Status -ne 'Stopped') {
            [void](Invoke-Process -FilePath 'sc.exe' -Arguments @('stop', $DY.ServiceName) -TimeoutSeconds 60)
            try { $svc.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(60)) } catch { Write-Step WARN "The service did not stop within 60 s." }
        }
        $r = Invoke-Process -FilePath 'sc.exe' -Arguments @('delete', $DY.ServiceName) -TimeoutSeconds 60
        if ($r.ExitCode -eq 0) { Write-Step OK "Service $($DY.ServiceName) removed." }
        else { $failures++; Write-Step FAIL "Could not delete the service $($DY.ServiceName): $(($r.Output) -join ' ')" }
    }
} else { Write-Step OK "No service $($DY.ServiceName)." }
if ($task) {
    if ($PSCmdlet.ShouldProcess($DY.TaskName, 'stop and unregister the scheduled task')) {
        try {
            if ($task.State -eq 'Running') { Stop-ScheduledTask -TaskName $DY.TaskName -ErrorAction Stop }
            Unregister-ScheduledTask -TaskName $DY.TaskName -Confirm:$false -ErrorAction Stop
            Write-Step OK "Task $($DY.TaskName) removed."
        } catch { $failures++; Write-Step FAIL "Could not remove the task $($DY.TaskName): $($_.Exception.Message)" }
    }
} else { Write-Step OK "No task $($DY.TaskName)." }
if (Test-Path -LiteralPath $InstallDir) {
    if ($PSCmdlet.ShouldProcess($InstallDir, 'stop the processes that run from this folder')) {
        Stop-DefectYoloServices -InstallDir $InstallDir
    }
}

function Remove-MarkedFolder {
    param([string] $Path, [string] $Marker, [string] $What)
    if (-not (Test-Path -LiteralPath $Path)) { Write-Step OK "$What $Path does not exist."; return }
    if (-not (Test-Path -LiteralPath (Join-Path $Path $Marker))) {
        $script:failures++
        Write-Step FAIL "$Path has no $Marker file, so it was not made by the installer; it was left alone."
        return
    }
    if ($PSCmdlet.ShouldProcess($Path, "delete the $What and everything in it")) {
        try {
            Remove-DirectorySafe -Path $Path -Root $Path -RootItself
            Write-Step OK "$What $Path deleted."
        } catch { $script:failures++; Write-Step FAIL "Could not delete $Path`: $($_.Exception.Message)" }
    }
}

if ($RemoveFiles -or $RemoveData) { Write-Section 'Folders' }
if ($RemoveFiles) { Remove-MarkedFolder -Path $InstallDir -Marker '.defect-yolo-install' -What 'program folder' }
if ($RemoveData) { Remove-MarkedFolder -Path $DataDir -Marker '.defect-yolo-data' -What 'data folder' }

Write-Host ''
if ($failures -eq 0) { Write-Host 'Done.' -ForegroundColor Green; exit 0 }
Write-Host "$failures step(s) failed; see above." -ForegroundColor Red
exit 1
