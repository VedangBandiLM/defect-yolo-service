<#
.SYNOPSIS
Installs the defect-yolo-service trainer and inference services on a Windows PC, checks them, and starts both with
Windows.

.DESCRIPTION
Run it from an extracted bundle or a repository checkout, in an administrator Windows PowerShell:

    powershell -NoProfile -ExecutionPolicy Bypass -File .\install\Install-DefectYolo.ps1 -RequireGpu

Running it again updates the installation in place. Every step prints [ OK ], [WARN] or [FAIL] with one sentence;
the full log goes to <DataDir>\logs\install-<time>.log. See docs\INSTALL-WINDOWS.md.

Steps: administrator check; Windows and disk space; GPU detection with nvidia-smi and the PyTorch build that matches
it; Python 3.11; a virtual environment with the pinned packages; the trainer code; the base weights (pinned
SHA-256); the inference service; the doctor with a one-epoch training test; autostart (a Windows service for
inference, a scheduled task for the trainer); a final health check of both services and install.json.

.PARAMETER Source
An extracted bundle or a repository checkout. Default: the folder above this script.
.PARAMETER InstallDir
Program folder. Default C:\DefectYolo.
.PARAMETER DataDir
Jobs, models and logs. Default C:\ProgramData\DefectYolo.
.PARAMETER Torch
auto (default) picks the PyTorch build from the GPU: cu124 below compute capability 10.0, cu128 from 10.0 (not yet
tested on a GPU), cpu without an NVIDIA GPU.
.PARAMETER RequireGpu
For a PC that must train on its GPU: stops before installing anything when there is no usable NVIDIA GPU, fails when
the GPU training test fails, and starts the trainer with --require-gpu so it never trains on the CPU.
.PARAMETER Sizes
Base model sizes to install: n, s (default) and optionally m.
.PARAMETER Offline
Take wheels, weights and the Python installer only from the bundle; download nothing.
.PARAMETER PythonInstaller
A python-3.11.x-amd64.exe to use when Python 3.11 is missing.
.PARAMETER NoAutostart
Register nothing; the final check starts both services for a moment and stops them again.
.PARAMETER AutostartDryRun
Print the exact sc.exe and Register-ScheduledTask actions instead of running them (and check as with -NoAutostart).
.PARAMETER TrainerPort
Default 5180.
.PARAMETER InferencePort
Default 5181.
#>
[CmdletBinding()]
param(
    [string] $Source,
    [string] $InstallDir = 'C:\DefectYolo',
    [string] $DataDir = (Join-Path $env:ProgramData 'DefectYolo'),
    [ValidateSet('auto', 'cu124', 'cu128', 'cpu')] [string] $Torch = 'auto',
    [switch] $RequireGpu,
    [string[]] $Sizes = @('n', 's'),
    [switch] $Offline,
    [string] $PythonInstaller,
    [switch] $NoAutostart,
    [switch] $AutostartDryRun,
    [ValidateRange(1, 65535)] [int] $TrainerPort = 5180,
    [ValidateRange(1, 65535)] [int] $InferencePort = 5181
)

$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 leaves $PSScriptRoot empty in param() defaults when started with -File, so it is set here
$here = $PSScriptRoot
if (-not $here) { $here = Split-Path -Parent $MyInvocation.MyCommand.Path }
if (-not $Source) { $Source = Split-Path -Parent $here }
. (Join-Path $here 'DefectYolo.Common.ps1')

$startedAt = Get-Date
$tempProcesses = New-Object System.Collections.Generic.List[object]
$failed = $false
$summary = [ordered]@{}

function Stop-Install {
    param([string] $Message)
    if ($Message) { Write-Step FAIL $Message }
    Write-Host ''
    Write-Host ("NOT INSTALLED. Nothing more was changed. Log: {0}" -f $script:DyLog) -ForegroundColor Red
    exit 1
}

function Format-Elapsed {
    param([datetime] $Since)
    $s = [int]((Get-Date) - $Since).TotalSeconds
    if ($s -ge 60) { return ('{0} min {1} s' -f [int][math]::Floor($s / 60), ($s % 60)) }
    return "$s s"
}

function Start-Hidden {
    param([string] $FilePath, [string[]] $Arguments, [string] $WorkingDirectory)
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    $psi.Arguments = ConvertTo-ArgumentString $Arguments
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    if ($WorkingDirectory) { $psi.WorkingDirectory = $WorkingDirectory }
    $psi.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
    Write-DyLog ("> (background) {0} {1}" -f $FilePath, $psi.Arguments)
    return [System.Diagnostics.Process]::Start($psi)
}

# ------------------------------------------------------------------------------------------------ paths

$Sizes = @($Sizes | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ })
try {
    $weightNames = Get-WeightNames $Sizes
    $InstallDir = Assert-SafeRoot $InstallDir
    $DataDir = Assert-SafeRoot $DataDir
    $Source = Get-FullPathNormal $Source
} catch {
    Write-Host "[FAIL] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
foreach ($pair in @(@($InstallDir, $DataDir), @($DataDir, $InstallDir))) {
    if ($pair[0] -eq $pair[1] -or $pair[0].StartsWith($pair[1] + '\', [StringComparison]::OrdinalIgnoreCase)) {
        Write-Host "[FAIL] InstallDir and DataDir must be separate folders, neither inside the other ($InstallDir, $DataDir)." -ForegroundColor Red
        exit 1
    }
}
foreach ($inner in @($InstallDir, (Join-Path $InstallDir 'trainer'), (Join-Path $InstallDir 'inference'))) {
    if ($Source -eq $inner -or $Source.StartsWith($inner + '\', [StringComparison]::OrdinalIgnoreCase)) {
        Write-Host "[FAIL] The source $Source is inside the folder this installer replaces; extract the bundle elsewhere." -ForegroundColor Red
        exit 1
    }
}
if ($TrainerPort -eq $InferencePort) { Write-Host '[FAIL] The two services need different ports.' -ForegroundColor Red; exit 1 }

$logs = Join-Path $DataDir 'logs'
try { [void](Start-DyLog -Folder $logs -Prefix 'install') } catch {
    Write-Host "[FAIL] Cannot write the log folder $logs`: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
$trainerSrc = Join-Path $Source 'trainer'
$venv = Join-Path $InstallDir 'trainer\.venv'
$venvPy = Join-Path $venv 'Scripts\python.exe'
$weightsDir = Join-Path $InstallDir 'weights'
$trainerData = Join-Path $DataDir 'trainer'
$inferenceData = Join-Path $DataDir 'inference'

Write-Host 'defect-yolo-service installer' -ForegroundColor Cyan
Write-Host "  source   $Source"
Write-Host "  install  $InstallDir"
Write-Host "  data     $DataDir"
Write-Host "  log      $script:DyLog"
Write-DyLog ("parameters: Torch={0} RequireGpu={1} Sizes={2} Offline={3} NoAutostart={4} AutostartDryRun={5} TrainerPort={6} InferencePort={7}" -f `
    $Torch, [bool]$RequireGpu, ($Sizes -join ','), [bool]$Offline, [bool]$NoAutostart, [bool]$AutostartDryRun, $TrainerPort, $InferencePort)

if (-not (Test-Path -LiteralPath (Join-Path $trainerSrc 'dys_trainer\__init__.py'))) {
    Stop-Install "$Source is neither an extracted bundle nor a repository checkout (no trainer\dys_trainer)."
}
$bundle = $null
$commit = $null
$bundleFile = Join-Path $Source 'bundle.json'
if (Test-Path -LiteralPath $bundleFile) {
    $bundle = Get-Content -LiteralPath $bundleFile -Raw | ConvertFrom-Json
    $commit = $bundle.commit
    $sourceKind = 'bundle'
} else {
    $sourceKind = 'repository'
    $git = Get-Command git.exe -ErrorAction SilentlyContinue
    if ($git) {
        $r = Invoke-Process -FilePath $git.Source -Arguments @('-C', $Source, 'rev-parse', 'HEAD') -TimeoutSeconds 30
        if ($r.ExitCode -eq 0) { $commit = ($r.Output | Select-Object -First 1).Trim() }
        $r = Invoke-Process -FilePath $git.Source -Arguments @('-C', $Source, 'status', '--porcelain') -TimeoutSeconds 30
        if ($r.ExitCode -eq 0 -and @($r.Output | Where-Object { $_ }).Count -gt 0) { $commit = "$commit (with uncommitted changes)" }
    }
}
$trainerVersion = '?'
$m = Select-String -LiteralPath (Join-Path $trainerSrc 'dys_trainer\__init__.py') -Pattern '^__version__\s*=\s*"([^"]+)"'
if ($m) { $trainerVersion = $m.Matches[0].Groups[1].Value }
Write-DyLog "source: $sourceKind, trainer $trainerVersion, commit $commit"

# ------------------------------------------------------------------------------------------------ 1. administrator

Write-Section '1. Administrator rights'
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
$registers = -not $NoAutostart -and -not $AutostartDryRun
if ($isAdmin) { Write-Step OK 'Running as administrator.' }
elseif ($registers) {
    Stop-Install 'Autostart registers a Windows service and a scheduled task, which needs administrator rights: open Windows PowerShell with "Run as administrator" (or add -NoAutostart).'
} else { Write-Step OK 'Not administrator, which is fine because nothing is registered to start with Windows.' }

# ------------------------------------------------------------------------------------------------ 2. Windows and disk

Write-Section '2. Windows and disk space'
if (-not [Environment]::Is64BitOperatingSystem) { Stop-Install 'This is 32-bit Windows; a 64-bit Windows 10 or 11 is needed.' }
if (-not [Environment]::Is64BitProcess) { Stop-Install 'This is the 32-bit PowerShell; open the 64-bit Windows PowerShell instead.' }
$osVersion = [Environment]::OSVersion.Version
$caption = 'Windows'
try { $caption = (Get-CimInstance Win32_OperatingSystem).Caption } catch { }
if ($osVersion.Major -lt 10) { Stop-Install "$caption $osVersion is too old: Windows 10 or 11 (64-bit) is needed." }
Write-Step OK "$caption, version $osVersion, 64-bit."

function Get-FreeGb {
    param([string] $Path)
    $root = [System.IO.Path]::GetPathRoot($Path)
    return [math]::Round((New-Object System.IO.DriveInfo $root).AvailableFreeSpace / 1GB, 1)
}
$installFree = Get-FreeGb $InstallDir
$dataFree = Get-FreeGb $DataDir
$needFree = $DY.FreeGbGpu
if ($Torch -eq 'cpu') { $needFree = $DY.FreeGbCpu }
if ($installFree -lt $DY.FreeGbCpu) {
    Stop-Install "Only $installFree GB free on the drive of $InstallDir; at least $($DY.FreeGbCpu) GB (about $($DY.FreeGbGpu) GB for a GPU build of PyTorch) is needed."
} elseif ($installFree -lt $needFree) {
    Write-Step WARN "$installFree GB free on the drive of $InstallDir; a GPU build of PyTorch needs about $($DY.FreeGbGpu) GB (checked again once the build is chosen)."
} else { Write-Step OK "$installFree GB free on the drive of $InstallDir." }
if ($dataFree -lt $DY.FreeGbData) {
    Stop-Install "Only $dataFree GB free on the drive of $DataDir; the trainer needs at least $($DY.FreeGbData) GB there."
}
Write-Step OK "$dataFree GB free on the drive of $DataDir."

# ------------------------------------------------------------------------------------------------ 3. GPU

Write-Section '3. GPU and PyTorch build'
$smi = Get-NvidiaSmiResult
if ($smi.Status -eq 'ok') {
    foreach ($g in $smi.Gpus) { Write-Step OK ("nvidia-smi: {0}, driver {1}, compute capability {2}." -f $g.Name, $g.Driver, $(if ($g.Capability) { $g.Capability } else { 'not reported' })) }
    if ($smi.Gpus.Count -gt 1) { Write-Step WARN 'More than one NVIDIA GPU: the trainer uses GPU 0, which is the first one above when the CUDA order matches.' }
} elseif ($smi.Status -eq 'missing' -and $Torch -eq 'cpu') {
    Write-Step OK 'No NVIDIA driver (nvidia-smi is missing), which is fine for the CPU build.'
} else { Write-DyLog "nvidia-smi: $($smi.Status): $($smi.Message)" }
$choice = Select-TorchVariant -Smi $smi -Requested $Torch -RequireGpu:$RequireGpu
Write-Step $choice.Status $choice.Message
if ($choice.Status -eq 'FAIL') { Stop-Install }
$variant = $choice.Variant
$gpu = $choice.Gpu
if ($variant -ne 'cpu') {
    $drv = Test-DriverForVariant -Driver $gpu.Driver -Variant $variant
    Write-Step $drv.Status $drv.Message
    if ($drv.Status -eq 'FAIL') { Stop-Install }
    if ($installFree -lt $DY.FreeGbGpu) {
        Stop-Install "Only $installFree GB free on the drive of $InstallDir; the $variant build of PyTorch needs about $($DY.FreeGbGpu) GB."
    }
}
$summary.torchVariant = $variant

# ------------------------------------------------------------------------------------------------ 4. Python

Write-Section '4. Python 3.11 (64-bit)'
$python = Find-Python311
if ($python) {
    Write-Step OK "Python $($python.Version) at $($python.Path)."
    if (-not $python.AllUsers -and -not $NoAutostart) {
        Write-Step WARN 'This Python is installed for one user only; the trainer task runs as SYSTEM and uses it from that profile. An all-users Python 3.11 is more robust.'
    }
} else {
    if (-not $isAdmin) { Stop-Install 'Python 3.11 (64-bit) is not installed, and installing it for all users needs administrator rights.' }
    $installer = $null
    if ($PythonInstaller) {
        if (-not (Test-Path -LiteralPath $PythonInstaller)) { Stop-Install "-PythonInstaller $PythonInstaller does not exist." }
        $installer = (Resolve-Path -LiteralPath $PythonInstaller).Path
    } else {
        $inBundle = @(Get-ChildItem -LiteralPath (Join-Path $Source 'python') -Filter 'python-3.11.*-amd64.exe' -ErrorAction SilentlyContinue | Sort-Object Name -Descending)
        if ($inBundle.Count -gt 0) { $installer = $inBundle[0].FullName }
        elseif ($Offline) { Stop-Install 'Python 3.11 is missing and the bundle has no python\python-3.11.x-amd64.exe (-Offline forbids downloading). Give -PythonInstaller.' }
        else {
            $downloads = Join-Path $InstallDir 'downloads'
            New-Item -ItemType Directory -Path $downloads -Force | Out-Null
            $installer = Join-Path $downloads "python-$($DY.PythonVersion)-amd64.exe"
            Write-Step INFO "Downloading Python $($DY.PythonVersion) from python.org."
            try { Save-Url -Url $DY.PythonUrl -OutFile $installer -Sha256 $DY.PythonSha256 } catch { Stop-Install "Python download failed: $($_.Exception.Message)" }
        }
    }
    $sig = Get-AuthenticodeSignature -LiteralPath $installer
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') {
        Stop-Install "$installer is not signed by the Python Software Foundation (signature: $($sig.Status))."
    }
    if ((Split-Path $installer -Leaf) -eq "python-$($DY.PythonVersion)-amd64.exe" -and (Get-Sha256 $installer) -ne $DY.PythonSha256) {
        Stop-Install "$installer does not have the pinned SHA-256 $($DY.PythonSha256)."
    }
    Write-Step INFO "Installing Python for all users from $installer (a few minutes)."
    $r = Invoke-Process -FilePath $installer -TimeoutSeconds 1800 -Arguments @('/quiet', 'InstallAllUsers=1', 'PrependPath=0',
        'Include_launcher=1', 'InstallLauncherAllUsers=1', 'Include_test=0', 'Include_doc=0', 'Include_tcltk=0',
        'Shortcuts=0', 'AssociateFiles=0')
    if ($r.ExitCode -ne 0 -and $r.ExitCode -ne 3010) { Stop-Install "The Python installer ended with exit code $($r.ExitCode)." }
    $python = Find-Python311
    if (-not $python) { Stop-Install 'Python 3.11 was installed but cannot be found; reboot and run this again.' }
    Write-Step OK "Python $($python.Version) installed at $($python.Path)."
}
$summary.python = $python.Version

# ------------------------------------------------------------------------------------------------ 5. packages

Write-Section '5. Virtual environment and packages'
New-Item -ItemType Directory -Path (Join-Path $InstallDir 'trainer') -Force | Out-Null
Stop-DefectYoloServices -InstallDir $InstallDir -DryRun:$AutostartDryRun
if (Test-Path -LiteralPath $venvPy) {
    $t = Test-PythonExe $venvPy
    if (-not $t.Ok) {
        Write-Step WARN 'The existing virtual environment does not run (its Python was removed or changed); making a new one.'
        Remove-DirectorySafe -Path $venv -Root $InstallDir
    }
}
if (-not (Test-Path -LiteralPath $venvPy)) {
    $r = Invoke-Process -FilePath $python.Path -Arguments @('-m', 'venv', $venv) -TimeoutSeconds 600
    if ($r.ExitCode -ne 0) { Stop-Install "Could not create the virtual environment $venv`: $(($r.Output | Select-Object -Last 3) -join ' ')" }
    Write-Step OK "Virtual environment created in $venv."
} else { Write-Step OK "Virtual environment $venv kept (updated in place)." }

try { $pins = Get-TorchPins -RequirementsDir (Join-Path $trainerSrc 'requirements') -Variant $variant } catch { Stop-Install $_.Exception.Message }
$pip = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--progress-bar', 'off', '--no-cache-dir')
$wheels = Join-Path $Source "wheels\$variant"
if ($Offline) {
    if (-not (Test-Path -LiteralPath $wheels)) { Stop-Install "The bundle has no wheels for $variant (wheels\$variant): build one with --wheelhouse $variant, or install online." }
    $torchArgs = $pip + @('--no-index', '--find-links', $wheels, '--no-deps', "torch==$($pins.Torch)", "torchvision==$($pins.TorchVision)")
    $restArgs = $pip + @('--no-index', '--find-links', $wheels, '-r', $pins.File)
    $from = "the bundle's wheels\$variant"
} else {
    $torchArgs = $pip + @('--no-deps', '--index-url', "$($DY.TorchIndex)$variant", "torch==$($pins.Torch)", "torchvision==$($pins.TorchVision)")
    $restArgs = $pip + @('-r', $pins.File)
    $from = "$($DY.TorchIndex)$variant and PyPI"
}
if ($pins.Pip) {
    # first pip itself: older ones (such as the pip 22.3 of Python 3.11.0) download a large wheel twice
    $pipArgs = $pip + @("pip==$($pins.Pip)")
    if ($Offline) { $pipArgs = $pip + @('--no-index', '--find-links', $wheels, "pip==$($pins.Pip)") }
    $r = Invoke-Process -FilePath $venvPy -Arguments $pipArgs -WorkingDirectory $InstallDir -TimeoutSeconds 900
    if ($r.ExitCode -ne 0) { Stop-Install "pip could not update itself to $($pins.Pip): $(($r.Output | Select-Object -Last 3) -join ' ') (network or proxy? see the log)" }
    Write-Step OK "pip $($pins.Pip) in the virtual environment."
}
$size = 'about 200 MB'
if ($variant -ne 'cpu') { $size = 'about 2.5 GB, which can take a while' }
Write-Step INFO "Installing torch $($pins.Torch) and torchvision $($pins.TorchVision) from $from ($size)."
$stepStart = Get-Date
$show = '^(Collecting|Downloading|Installing collected|Successfully installed|ERROR)'
$r = Invoke-Process -FilePath $venvPy -Arguments $torchArgs -Stream -Show $show -WorkingDirectory $InstallDir
if ($r.ExitCode -ne 0) { Stop-Install "pip could not install PyTorch: $(($r.Output | Select-Object -Last 3) -join ' ') (network, proxy or disk space? see the log)" }
$r = Invoke-Process -FilePath $venvPy -Arguments $restArgs -Stream -Show $show -WorkingDirectory $InstallDir
if ($r.ExitCode -ne 0) { Stop-Install "pip could not install the packages of $($pins.File): $(($r.Output | Select-Object -Last 3) -join ' ')" }
Write-Step OK "Packages installed from the $variant lock in $(Format-Elapsed $stepStart)."

# ------------------------------------------------------------------------------------------------ 6. trainer code

Write-Section '6. Trainer code'
$trainerDst = Join-Path $InstallDir 'trainer'
foreach ($sub in 'dys_trainer', 'requirements') {
    Remove-DirectorySafe -Path (Join-Path $trainerDst $sub) -Root $InstallDir
    Copy-Item -LiteralPath (Join-Path $trainerSrc $sub) -Destination $trainerDst -Recurse -Force
}
foreach ($f in 'requirements.txt', 'README.md') {
    if (Test-Path -LiteralPath (Join-Path $trainerSrc $f)) { Copy-Item -LiteralPath (Join-Path $trainerSrc $f) -Destination $trainerDst -Force }
}
Get-ChildItem -LiteralPath (Join-Path $trainerDst 'dys_trainer') -Directory -Recurse -Filter '__pycache__' -ErrorAction SilentlyContinue |
    ForEach-Object { Remove-DirectorySafe -Path $_.FullName -Root $InstallDir }
Write-TextFile -Path (Join-Path $trainerDst 'torch-variant.txt') -Text "$variant`n"
# the scripts to check and uninstall later, the licences and the guide
$installDst = Join-Path $InstallDir 'install'
New-Item -ItemType Directory -Path $installDst -Force | Out-Null
Get-ChildItem -LiteralPath $here -Filter '*.ps1' -File | Copy-Item -Destination $installDst -Force
foreach ($f in 'LICENSE', 'NOTICE.md', 'docs\LICENSING.md', 'docs\INSTALL-WINDOWS.md', 'INSTALL-WINDOWS.md') {
    $p = Join-Path $Source $f
    if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination $InstallDir -Force }
}
Write-TextFile -Path (Join-Path $InstallDir '.defect-yolo-install') -Text "defect-yolo-service program folder, made by install\Install-DefectYolo.ps1. Uninstall-DefectYolo.ps1 -RemoveFiles deletes it.`n"
New-Item -ItemType Directory -Path $DataDir -Force | Out-Null
Write-TextFile -Path (Join-Path $DataDir '.defect-yolo-data') -Text "defect-yolo-service data folder (jobs, models, logs). Uninstall-DefectYolo.ps1 -RemoveData deletes it.`n"
Write-Step OK "Trainer $trainerVersion copied to $trainerDst (PyTorch variant $variant recorded)."

# ------------------------------------------------------------------------------------------------ 7. weights

Write-Section '7. Base weights'
New-Item -ItemType Directory -Path $weightsDir -Force | Out-Null
$kept = 0; $copied = 0; $downloaded = 0
foreach ($name in $weightNames) {
    $want = $DY.Weights[$name]
    $dst = Join-Path $weightsDir $name
    if ((Test-Path -LiteralPath $dst) -and (Get-Sha256 $dst) -eq $want) { $kept++; continue }
    $src = Join-Path $Source "weights\$name"
    if (Test-Path -LiteralPath $src) {
        $got = Get-Sha256 $src
        if ($got -ne $want) { Stop-Install "The bundle's weights\$name has SHA-256 $got, not the pinned ${want}: rebuild the bundle with the right file." }
        Copy-Item -LiteralPath $src -Destination $dst -Force
        $copied++
    } elseif ($Offline) {
        Stop-Install "weights\$name is not in the bundle, and -Offline forbids downloading it: build the bundle with --weights, or drop -Offline."
    } else {
        try { Save-Url -Url ($DY.WeightsUrl + $name) -OutFile $dst -Sha256 $want; $downloaded++ }
        catch { Stop-Install "Could not download $name`: $($_.Exception.Message)" }
    }
}
Write-Step OK ("Base weights for sizes {0}: {1} files with the pinned SHA-256 ({2} already there, {3} copied, {4} downloaded)." -f `
    ($Sizes -join ', '), $weightNames.Count, $kept, $copied, $downloaded)

# ------------------------------------------------------------------------------------------------ 8. inference

Write-Section '8. Inference service'
$inferenceDst = Join-Path $InstallDir 'inference'
$bundleExe = Join-Path $Source 'inference\DefectYolo.Inference.exe'
$csproj = Join-Path $Source 'inference\src\DefectYolo.Inference\DefectYolo.Inference.csproj'
$staging = Join-Path $InstallDir '.staging'
if (Test-Path -LiteralPath $bundleExe) {
    $inferenceFrom = Join-Path $Source 'inference'
    $how = 'from the bundle'
} elseif (Test-Path -LiteralPath $csproj) {
    $dotnet = Get-Command dotnet.exe -ErrorAction SilentlyContinue
    $hasSdk = $false
    if ($dotnet) {
        $r = Invoke-Process -FilePath $dotnet.Source -Arguments @('--list-sdks') -TimeoutSeconds 60
        $hasSdk = @($r.Output | Where-Object { $_ -match '^10\.' }).Count -gt 0
    }
    if (-not $hasSdk) { Stop-Install 'This is a repository checkout and no .NET 10 SDK is installed: install the SDK, or use a bundle that carries the built inference service.' }
    Remove-DirectorySafe -Path $staging -Root $InstallDir
    $inferenceFrom = Join-Path $staging 'inference'
    Write-Step INFO 'Building the inference service with dotnet publish (self-contained, win-x64).'
    $r = Invoke-Process -FilePath $dotnet.Source -Arguments @('publish', $csproj, '-p:PublishProfile=win-x64', "-p:PublishDir=$inferenceFrom\", '-p:UseSharedCompilation=false', '-nodeReuse:false', '-nologo') -Stream -Show '(error|-> )'
    if ($r.ExitCode -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $inferenceFrom 'DefectYolo.Inference.exe'))) {
        Stop-Install "dotnet publish failed: $(($r.Output | Select-Object -Last 3) -join ' ')"
    }
    $how = 'built with dotnet publish'
} else { Stop-Install "$Source has no inference service (neither inference\DefectYolo.Inference.exe nor its project)." }
Remove-DirectorySafe -Path $inferenceDst -Root $InstallDir
New-Item -ItemType Directory -Path $inferenceDst -Force | Out-Null
Copy-Item -Path (Join-Path $inferenceFrom '*') -Destination $inferenceDst -Recurse -Force
Remove-DirectorySafe -Path $staging -Root $InstallDir
$inferenceExe = Join-Path $inferenceDst 'DefectYolo.Inference.exe'
$inferenceVersion = (Get-Item -LiteralPath $inferenceExe).VersionInfo.ProductVersion
# files from a downloaded zip carry the internet zone mark; clear it on what this installer copied
foreach ($dir in $inferenceDst, $installDst, (Join-Path $trainerDst 'dys_trainer')) {
    Get-ChildItem -LiteralPath $dir -Recurse -File -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
}
Write-Step OK "Inference service $inferenceVersion installed in $inferenceDst ($how)."

# ------------------------------------------------------------------------------------------------ 9. doctor

Write-Section '9. Doctor and training test'
New-Item -ItemType Directory -Path $trainerData -Force | Out-Null
$device = '0'
if ($variant -eq 'cpu') { $device = 'cpu' }
$report = Join-Path $logs ("doctor-{0}.json" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
$doctorArgs = @('-m', 'dys_trainer', 'doctor', '--full', '--device', $device, '--data-root', $trainerData,
                '--weights-dir', $weightsDir, '--report', $report)
if ($RequireGpu) { $doctorArgs += '--require-gpu' }
$where = 'the CPU'
if ($device -ne 'cpu') { $where = "GPU $device" }
Write-Step INFO "Running the doctor with a one-epoch training test on $where (a minute or two)."
$stepStart = Get-Date
$r = Invoke-Process -FilePath $venvPy -Arguments $doctorArgs -WorkingDirectory $trainerDst -Stream -Show '^\[(FAIL|warn)\]|^RESULT'
$doctor = $null
if (Test-Path -LiteralPath $report) { $doctor = Get-Content -LiteralPath $report -Raw -Encoding UTF8 | ConvertFrom-Json }
$full = $null
if ($doctor) { $full = @($doctor.checks | Where-Object { $_.check -eq 'full check' }) | Select-Object -First 1 }
if ($r.ExitCode -eq 0 -and $doctor -and $doctor.ok) {
    Write-Step OK "Doctor: every check passed; $($full.detail) ($(Format-Elapsed $stepStart))."
    $summary.doctor = 'ok'
} else {
    $problems = @()
    if ($doctor) { $problems = @($doctor.checks | Where-Object { $_.status -eq 'fail' } | ForEach-Object { "$($_.check): $($_.detail)" }) }
    if ($problems.Count -eq 0) { $problems = @("the doctor ended with exit code $($r.ExitCode); see the log") }
    $advice = 'See the log and docs\INSTALL-WINDOWS.md, Troubleshooting.'
    $text = $problems -join ' | '
    if ($text -match 'no kernel image|no kernels') { $advice = 'The PyTorch build does not fit this GPU: run again with the other -Torch build (cu128 for compute capability 10.0 and up).' }
    elseif ($text -match 'GPU is lost') { $advice = 'Reboot the PC and run the installer again.' }
    elseif ($text -match 'driver') { $advice = 'Update the NVIDIA driver, reboot, and run the installer again.' }
    elseif ($text -match 'out of memory') { $advice = 'The GPU ran out of memory: close other programs that use it and run the installer again.' }
    $status = 'WARN'
    if ($RequireGpu -or $variant -eq 'cpu') { $status = 'FAIL'; $failed = $true }
    Write-Step $status "Doctor found problems: $text. $advice"
    $summary.doctor = 'problems'
}
if ($doctor) {
    foreach ($w in @($doctor.checks | Where-Object { $_.status -eq 'warn' -and $_.code -ne 'weights_partial' })) { Write-Step WARN "$($w.check): $($w.detail)" }
}

# ------------------------------------------------------------------------------------------------ 10. autostart

Write-Section '10. Start with Windows'
$autostart = 'none'
if ($NoAutostart) {
    Write-Step OK 'Autostart skipped (-NoAutostart): nothing is registered to start with Windows.'
} else {
    foreach ($port in $TrainerPort, $InferencePort) {
        $owner = Get-PortOwner $port
        if ($owner -and -not ($owner.Path -and $owner.Path.StartsWith($InstallDir + '\', [StringComparison]::OrdinalIgnoreCase))) {
            Stop-Install "Port $port is already used by $($owner.Name) (process $($owner.Pid)): stop that program, or choose another port with -TrainerPort or -InferencePort."
        }
    }
    $plan = New-Object System.Collections.Generic.List[object]
    foreach ($dir in $InstallDir, $DataDir) {
        # only administrators and SYSTEM may change what the SYSTEM services run and write; users may read
        $plan.Add(@{ Kind = 'native'; File = 'icacls.exe'; What = "restrict write access to $dir to administrators and SYSTEM"
                     Arguments = (ConvertTo-ArgumentString @($dir, '/inheritance:r', '/grant:r', '*S-1-5-32-544:(OI)(CI)F', '*S-1-5-18:(OI)(CI)F', '*S-1-5-32-545:(OI)(CI)RX', '/Q')) })
    }
    $serviceExists = [bool](Get-Service -Name $DY.ServiceName -ErrorAction SilentlyContinue)
    foreach ($step in (Get-AutostartPlan -InstallDir $InstallDir -DataDir $DataDir -TrainerPort $TrainerPort -InferencePort $InferencePort -RequireGpu:$RequireGpu -ServiceExists:$serviceExists)) { $plan.Add($step) }
    $ok = Invoke-AutostartPlan -Plan $plan -DryRun:$AutostartDryRun
    if ($AutostartDryRun) {
        Write-Step OK 'Autostart dry run: the actions above were printed, nothing was registered.'
        $autostart = 'dry run'
    } elseif ($ok) {
        Write-Step OK "The inference service $($DY.ServiceName) (delayed automatic start, restarts on failure) and the trainer task $($DY.TaskName) (at startup, as SYSTEM, watchdog every 5 minutes) are registered and started."
        $autostart = 'registered'
    } else { $failed = $true; $autostart = 'failed' }
}

# ------------------------------------------------------------------------------------------------ 11. final check

Write-Section '11. Final check'
$trainerUrl = "http://127.0.0.1:$TrainerPort"
$inferenceUrl = "http://127.0.0.1:$InferencePort"
$trainerReady = $false
$inferenceOk = $false
$health = $null
try {
    if ($autostart -ne 'registered') {
        foreach ($port in $TrainerPort, $InferencePort) {
            $owner = Get-PortOwner $port
            if ($owner) { Stop-Install "Port $port is already used by $($owner.Name) (process $($owner.Pid)); the check needs it free." }
        }
        Write-Step INFO 'Starting both services for a moment to check them (nothing is registered).'
        $tempProcesses.Add((Start-Hidden -FilePath $inferenceExe -Arguments @('--port', "$InferencePort", '--data-root', $inferenceData) -WorkingDirectory $inferenceDst))
        $serveArgs = @('-m', 'dys_trainer', 'serve', '--port', "$TrainerPort", '--data-root', $trainerData, '--weights-dir', $weightsDir,
                       '--log-file', (Join-Path $logs 'trainer-check.log'))
        if ($RequireGpu) { $serveArgs += '--require-gpu' }
        $tempProcesses.Add((Start-Hidden -FilePath $venvPy -Arguments $serveArgs -WorkingDirectory $trainerDst))
    }
    $ih = Wait-InferenceHealth -Port $InferencePort -TimeoutSec 90
    if ($ih -and $ih.Status -eq 200 -and $ih.Json.ok) {
        $inferenceOk = $true
        Write-Step OK "Inference service answers on $inferenceUrl ($($ih.Json.models) models)."
    } else {
        $err = 'no answer'
        if ($ih) { $err = "$($ih.Status) $($ih.Error)" }
        Write-Step FAIL "The inference service does not answer on $inferenceUrl ($err): see the Windows event log (Application) and docs\INSTALL-WINDOWS.md."
    }
    $th = Wait-TrainerHealth -Port $TrainerPort -TimeoutSec 300
    if ($th -and $th.Status -eq 200 -and $th.Json) {
        $health = $th.Json
        $gpuText = 'no GPU'
        if ($health.gpu -and $health.gpu.name) {
            $gpuText = "GPU $($health.gpu.name)"
            if ($health.gpu.usable) { $gpuText += ' (usable)' } else { $gpuText += " (not usable: $($health.gpu.reason))" }
        }
        if ($health.ready) {
            $trainerReady = $true
            Write-Step OK "Trainer is ready on $trainerUrl`: $gpuText, GPU required: $(if ($health.requireGpu) { 'yes' } else { 'no' })."
        } elseif ($health.checking) {
            Write-Step FAIL "The trainer on $trainerUrl is still checking after 5 minutes: run install\Check-DefectYolo.ps1 later."
        } else {
            foreach ($p in @($health.problems)) { Write-Step FAIL "Trainer not ready [$($p.code)]: $($p.message)" }
        }
        foreach ($w in @($health.warnings)) { if ($w.code -ne 'weights_partial') { Write-Step WARN "Trainer [$($w.code)]: $($w.message)" } }
    } else {
        Write-Step FAIL "The trainer does not answer on $trainerUrl`: see $logs\trainer.log (or trainer-check.log) and docs\INSTALL-WINDOWS.md."
    }
} finally {
    foreach ($p in $tempProcesses) {
        if ($p -and -not $p.HasExited) {
            try { [void](Invoke-Process -FilePath 'taskkill.exe' -Arguments @('/PID', "$($p.Id)", '/T', '/F') -TimeoutSeconds 30) } catch { }
        }
    }
    if ($tempProcesses.Count -gt 0) { Write-Step INFO 'The services started for the check were stopped again.' }
}

$torchVersion = $null
$r = Invoke-Process -FilePath $venvPy -Arguments @('-c', 'from importlib import metadata as m; print(m.version("torch"))') -TimeoutSeconds 60
if ($r.ExitCode -eq 0) { $torchVersion = ($r.Output | Select-Object -Last 1).Trim() }
$ready = $trainerReady -and $inferenceOk -and -not $failed
$info = [ordered]@{
    format          = 'dys-install-1'
    installedUtc    = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    ready           = $ready
    source          = $sourceKind
    commit          = $commit
    trainerVersion  = $trainerVersion
    inferenceVersion = $inferenceVersion
    python          = $python.Version
    pythonPath      = $python.Path
    torch           = $torchVersion
    torchVariant    = $variant
    gpu             = [ordered]@{ name = $(if ($gpu) { $gpu.Name } else { $null }); driver = $(if ($gpu) { $gpu.Driver } else { $null }); capability = $(if ($gpu) { $gpu.Capability } else { $null }) }
    requireGpu      = [bool]$RequireGpu
    sizes           = $Sizes
    ports           = [ordered]@{ trainer = $TrainerPort; inference = $InferencePort }
    urls            = [ordered]@{ trainer = $trainerUrl; inference = $inferenceUrl }
    paths           = [ordered]@{ installDir = $InstallDir; dataDir = $DataDir; trainerData = $trainerData; inferenceData = $inferenceData
                                  weights = $weightsDir; venv = $venv; logs = $logs }
    autostart       = [ordered]@{ state = $autostart; inferenceService = $DY.ServiceName; trainerTask = $DY.TaskName }
    doctor          = $summary.doctor
    log             = $script:DyLog
}
Write-TextFile -Path (Join-Path $InstallDir 'install.json') -Text (($info | ConvertTo-Json -Depth 6) + "`n")
Write-Step OK "Wrote $InstallDir\install.json."

Write-Host ''
$counts = "{0} OK, {1} warnings, {2} failures" -f $script:DyCounts.OK, $script:DyCounts.WARN, $script:DyCounts.FAIL
if ($ready) {
    Write-Host ("READY in {0} ({1}). Trainer {2}, inference {3}." -f (Format-Elapsed $startedAt), $counts, $trainerUrl, $inferenceUrl) -ForegroundColor Green
    Write-DyLog "READY in $(Format-Elapsed $startedAt) ($counts)"
    exit 0
}
Write-Host ("NOT READY after {0} ({1}). Log: {2}" -f (Format-Elapsed $startedAt), $counts, $script:DyLog) -ForegroundColor Red
Write-DyLog "NOT READY after $(Format-Elapsed $startedAt) ($counts)"
exit 1
