<#
.SYNOPSIS
Readiness report for defect-yolo-service: the GPU, both services, their health and problems. Exit 0 when ready.

.DESCRIPTION
Anyone can run it at any time, no administrator rights needed:

    powershell -NoProfile -ExecutionPolicy Bypass -File C:\DefectYolo\install\Check-DefectYolo.ps1

As a pre-flight check before a demo, add -Demo: it also asks for a usable GPU even when the trainer does not require
one, and for a GPU that is not busy with another program.

It reads install.json (ports, PyTorch variant, GPU at install time), runs nvidia-smi, shows the Windows service and the
scheduled task, and asks both services for GET /v1/health. When the trainer is not ready and idle, it asks it to run
its checks again (POST /v1/health/check) first, unless -NoRecheck is given.

.PARAMETER InstallDir
The program folder (for install.json). Default: the folder above this script when it holds install.json, else
C:\DefectYolo.
.PARAMETER TrainerPort
Default: from install.json, else 5180.
.PARAMETER InferencePort
Default: from install.json, else 5181.
.PARAMETER Demo
Pre-flight check: a usable GPU is required, and other programs on the GPU are reported.
.PARAMETER NoRecheck
Only read the trainer's last result; never ask it to check again.
.PARAMETER WaitSeconds
How long to wait for a trainer that is still checking. Default 240.
#>
[CmdletBinding()]
param(
    [string] $InstallDir,
    [int] $TrainerPort = 0,
    [int] $InferencePort = 0,
    [switch] $Demo,
    [switch] $NoRecheck,
    [int] $WaitSeconds = 240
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
$problems = 0

function Add-Problem { param([string] $Message) $script:problems++; Write-Step FAIL $Message }

Write-Host 'defect-yolo-service readiness check' -ForegroundColor Cyan
Write-Host ("  {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))

# ------------------------------------------------------------------------------------------------ install.json

Write-Section 'Installation'
$info = $null
$infoFile = Join-Path $InstallDir 'install.json'
if (Test-Path -LiteralPath $infoFile) {
    try { $info = Get-Content -LiteralPath $infoFile -Raw -Encoding UTF8 | ConvertFrom-Json } catch { }
}
if ($info) {
    Write-Step OK ("Installed {0}: trainer {1}, inference {2}, PyTorch {3} ({4}), commit {5}." -f $info.installedUtc, $info.trainerVersion,
        $info.inferenceVersion, $info.torch, $info.torchVariant, $(if ($info.commit) { "$($info.commit)".Substring(0, [math]::Min(12, "$($info.commit)".Length)) } else { 'unknown' }))
    if ($info.gpu -and $info.gpu.name) { Write-Step OK ("GPU at install time: {0}, driver {1}, compute capability {2}." -f $info.gpu.name, $info.gpu.driver, $info.gpu.capability) }
    if ($info.requireGpu) { Write-Step OK 'Installed with -RequireGpu: the trainer never trains on the CPU.' }
    if (-not $info.ready) { Write-Step WARN 'The installation itself did not end ready; see its log.' }
    if ($TrainerPort -eq 0) { $TrainerPort = [int]$info.ports.trainer }
    if ($InferencePort -eq 0) { $InferencePort = [int]$info.ports.inference }
} else {
    Write-Step WARN "No install.json in $InstallDir (not installed there, or installed by hand); using the default ports."
}
if ($TrainerPort -eq 0) { $TrainerPort = $DY.TrainerPort }
if ($InferencePort -eq 0) { $InferencePort = $DY.InferencePort }
$requireGpu = $Demo -or ($info -and $info.requireGpu)

# ------------------------------------------------------------------------------------------------ GPU

Write-Section 'GPU (nvidia-smi)'
$smi = Get-NvidiaSmiResult
if ($smi.Status -eq 'ok') {
    foreach ($g in $smi.Gpus) { Write-Step OK ("{0}, driver {1}, compute capability {2}." -f $g.Name, $g.Driver, $g.Capability) }
    if ($info -and $info.torchVariant -and $info.torchVariant -ne 'cpu') {
        $drv = Test-DriverForVariant -Driver $smi.Gpus[0].Driver -Variant $info.torchVariant
        if ($drv.Status -eq 'FAIL') { Add-Problem $drv.Message } elseif ($drv.Status -eq 'WARN') { Write-Step WARN $drv.Message }
    }
    $exe = Find-NvidiaSmi
    $apps = Invoke-Process -FilePath $exe -Arguments @('--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader') -TimeoutSeconds 30
    $mem = Invoke-Process -FilePath $exe -Arguments @('--query-gpu=memory.used,memory.total', '--format=csv,noheader') -TimeoutSeconds 30
    $using = @($apps.Output | Where-Object { $_ -match '\S' -and $_ -notmatch 'No running' })
    if ($mem.ExitCode -eq 0 -and $mem.Output) {
        $parts = @((($mem.Output | Select-Object -First 1) -split ',') | ForEach-Object { $_.Trim() })
        if ($parts.Count -eq 2) { Write-Step OK "GPU memory in use: $($parts[0]) of $($parts[1])." }
    }
    if ($using.Count -gt 0) {
        $status = 'OK'
        if ($Demo) { $status = 'WARN' }
        Write-Step $status "Programs using the GPU now: $($using -join '; ')."
    }
} elseif ($smi.Status -eq 'missing' -and -not $requireGpu) {
    Write-Step OK 'No NVIDIA driver; training runs on the CPU.'
} else {
    if ($requireGpu) { Add-Problem $smi.Message } else { Write-Step WARN $smi.Message }
}

# ------------------------------------------------------------------------------------------------ autostart

Write-Section 'Start with Windows'
$svc = Get-Service -Name $DY.ServiceName -ErrorAction SilentlyContinue
if ($svc) {
    $mode = $null
    try { $mode = (Get-CimInstance Win32_Service -Filter "Name='$($DY.ServiceName)'").StartMode } catch { }
    if ($svc.Status -eq 'Running') { Write-Step OK "Service $($DY.ServiceName) is running (start mode $mode)." }
    else { Add-Problem "Service $($DY.ServiceName) is $($svc.Status): start it with 'sc.exe start $($DY.ServiceName)' as administrator, and see the Windows event log (Application) if it stops again." }
} else { Write-Step WARN "No Windows service $($DY.ServiceName) (installed with -NoAutostart?)." }
$task = Get-ScheduledTask -TaskName $DY.TaskName -ErrorAction SilentlyContinue
if ($task) {
    $last = $null
    try { $last = Get-ScheduledTaskInfo -TaskName $DY.TaskName } catch { }
    $lastText = ''
    if ($last) { $lastText = ", last run $($last.LastRunTime), last result $($last.LastTaskResult)" }
    if ($task.State -eq 'Running') { Write-Step OK "Task $($DY.TaskName) is running$lastText." }
    else { Add-Problem "Task $($DY.TaskName) is $($task.State)$lastText`: start it with 'Start-ScheduledTask -TaskName $($DY.TaskName)' as administrator; its log is <DataDir>\logs\trainer.log." }
} else { Write-Step WARN "No scheduled task $($DY.TaskName) (installed with -NoAutostart?)." }

# ------------------------------------------------------------------------------------------------ inference

Write-Section "Inference service (http://127.0.0.1:$InferencePort)"
$ih = Invoke-Http -Url "http://127.0.0.1:$InferencePort/v1/health" -TimeoutSec 10
if ($ih.Status -eq 200 -and $ih.Json -and $ih.Json.ok) {
    Write-Step OK "Answers: ok, $($ih.Json.models) models."
} else {
    $why = $ih.Error
    if (-not $why) { $why = "HTTP $($ih.Status)" }
    Add-Problem "No answer on http://127.0.0.1:$InferencePort/v1/health ($why)."
}

# ------------------------------------------------------------------------------------------------ trainer

Write-Section "Trainer service (http://127.0.0.1:$TrainerPort)"
$url = "http://127.0.0.1:$TrainerPort"
$th = Invoke-Http -Url "$url/v1/health" -TimeoutSec 10
if ($th.Status -eq 200 -and $th.Json -and $th.Json.checking) {
    Write-Step INFO "The trainer is still running its checks; waiting up to $WaitSeconds s."
    $th = Wait-TrainerHealth -Port $TrainerPort -TimeoutSec $WaitSeconds
}
if ($th.Status -eq 200 -and $th.Json -and -not $th.Json.ready -and -not $th.Json.checking -and -not $th.Json.busy -and -not $NoRecheck) {
    Write-Step INFO 'Not ready at the last check; asking the trainer to check again now (POST /v1/health/check).'
    $th = Invoke-Http -Method POST -Url "$url/v1/health/check" -TimeoutSec ($WaitSeconds + 10)
}
if ($th.Status -eq 200 -and $th.Json) {
    $h = $th.Json
    Write-Step OK ("Answers: checked {0}, busy {1}, queued {2}, GPU required {3}." -f $h.checkedUtc, $h.busy, $h.queued, $h.requireGpu)
    if ($h.gpu -and $h.gpu.usable) {
        Write-Step OK ("GPU usable for training: {0} (compute capability {1}, driver {2}, CUDA {3})." -f $h.gpu.name, $h.gpu.capability, $h.gpu.driver, $h.gpu.torchCuda)
    } elseif ($requireGpu -and -not $h.requireGpu) {
        Add-Problem "No usable GPU for training ($($h.gpu.reason)); jobs would run on the CPU."
    } elseif (-not $h.requireGpu) {
        Write-Step WARN "No usable GPU: jobs run on the CPU ($($h.gpu.reason))."
    }
    if ($h.ready) { Write-Step OK 'Ready: jobs are accepted.' }
    else {
        foreach ($p in @($h.problems)) { Add-Problem "[$($p.code)] $($p.message)" }
        if (@($h.problems).Count -eq 0) { Add-Problem 'Not ready.' }
    }
    foreach ($w in @($h.warnings)) { if ($w.code -notin 'gpu') { Write-Step WARN "[$($w.code)] $($w.message)" } }
} else {
    $why = $th.Error
    if (-not $why) { $why = "HTTP $($th.Status)" }
    Add-Problem "No answer on $url/v1/health ($why)."
}

Write-Host ''
if ($problems -eq 0) {
    $what = 'READY'
    if ($Demo) { $what = 'READY FOR THE DEMO' }
    Write-Host "$what. Trainer $url, inference http://127.0.0.1:$InferencePort." -ForegroundColor Green
    exit 0
}
Write-Host "NOT READY: $problems problem(s) above. See docs\INSTALL-WINDOWS.md, Troubleshooting." -ForegroundColor Red
exit 1
