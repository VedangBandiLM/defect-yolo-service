# Shared functions and pinned values for Install-DefectYolo.ps1, Check-DefectYolo.ps1 and Uninstall-DefectYolo.ps1.
# Dot-source it: . "$PSScriptRoot\DefectYolo.Common.ps1"
# Windows PowerShell 5.1 compatible, no external modules, ASCII only.

# ----------------------------------------------------------------------------------------------- pinned values

$DY = @{
    ServiceName   = 'DefectYoloInference'
    TaskName      = 'DefectYoloTrainer'
    TrainerPort   = 5180
    InferencePort = 5181

    # Python 3.11.9 is the last 3.11 release with a Windows installer. SHA-256 computed from python.org's file, whose
    # MD5 matches the one python.org publishes and whose Authenticode signer is the Python Software Foundation.
    PythonVersion = '3.11.9'
    PythonUrl     = 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'
    PythonSha256  = '5ee42c4eee1e6b4464bb23722f90b45303f79442df63083f05322f1785f5fdde'

    # Ultralytics base weights (AGPL-3.0), release v8.4.0. Each SHA-256 was computed from the downloaded file; the n
    # hashes are also pinned in .github/workflows/trainer.yml.
    WeightsUrl    = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/'
    Weights       = @{
        'yolo26n-cls.pt' = '0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81'
        'yolo26n-seg.pt' = '361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f'
        'yolo26n.pt'     = '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
        'yolo26s-cls.pt' = '816790029d5df3fef358f03c8144b96339d8824ee25577aeda8be0963e5c5f09'
        'yolo26s-seg.pt' = '3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4'
        'yolo26s.pt'     = '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b'
        'yolo26m-cls.pt' = '9f6546f33a70d910e2cd6dcca5265c4617b5670b19a1f287c39e99258bade01a'
        'yolo26m-seg.pt' = '16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5'
        'yolo26m.pt'     = '401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'
    }

    TorchIndex    = 'https://download.pytorch.org/whl/'

    # Windows driver minimums, from NVIDIA's CUDA Toolkit release notes, section 2.2 "CUDA Driver"
    # (https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html):
    #   Table 4 "Corresponding Driver Versions": CUDA 12.4 GA >= 551.61, CUDA 12.8 GA >= 570.65 (Windows x86_64).
    #   Table 3 "Minimum Required Driver Version for CUDA Minor Version Compatibility": CUDA 12.x >= 525.
    # Below Minimum nothing CUDA 12 runs: FAIL. Between Minimum and Recommended, PyTorch usually runs through minor
    # version compatibility, so it is a WARN and the doctor's training test on the GPU decides.
    Drivers       = @{
        cu124 = @{ Cuda = '12.4'; Recommended = '551.61'; Minimum = '525.0' }
        cu128 = @{ Cuda = '12.8'; Recommended = '570.65'; Minimum = '525.0' }
    }
    # PyTorch 2.6.0+cu124 carries kernels for sm_50 to sm_90; compute capability 10.0 and up needs the cu128 build.
    MinCapability = [version]'5.0'
    Cu128From     = [version]'10.0'

    FreeGbGpu     = 15
    FreeGbCpu     = 5
    FreeGbData    = 5
}

# ----------------------------------------------------------------------------------------------- output and log

$script:DyLog = $null
$script:DyCounts = @{ OK = 0; WARN = 0; FAIL = 0 }

function Start-DyLog {
    param([Parameter(Mandatory)] [string] $Folder, [string] $Prefix = 'install')
    if (-not (Test-Path -LiteralPath $Folder)) { New-Item -ItemType Directory -Path $Folder -Force | Out-Null }
    $script:DyLog = Join-Path $Folder ('{0}-{1}.log' -f $Prefix, (Get-Date -Format 'yyyyMMdd-HHmmss'))
    Write-DyLog ('{0} started {1} (PowerShell {2})' -f $Prefix, (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $PSVersionTable.PSVersion)
    return $script:DyLog
}

function Write-DyLog {
    param([string] $Text)
    if ($script:DyLog) {
        Add-Content -LiteralPath $script:DyLog -Value $Text -Encoding UTF8
    }
}

function Write-Step {
    # One line per result: [ OK ], [WARN], [FAIL], or [....] for progress.
    param([Parameter(Mandatory)] [ValidateSet('OK', 'WARN', 'FAIL', 'INFO')] [string] $Status,
          [Parameter(Mandatory)] [string] $Message)
    $tag = @{ OK = '[ OK ]'; WARN = '[WARN]'; FAIL = '[FAIL]'; INFO = '[....]' }[$Status]
    $colour = @{ OK = 'Green'; WARN = 'Yellow'; FAIL = 'Red'; INFO = 'Gray' }[$Status]
    if ($script:DyCounts.ContainsKey($Status)) { $script:DyCounts[$Status]++ }
    Write-Host "$tag $Message" -ForegroundColor $colour
    Write-DyLog "$tag $Message"
}

function Write-Section {
    param([string] $Title)
    Write-Host ''
    Write-Host $Title -ForegroundColor Cyan
    Write-DyLog ''
    Write-DyLog "== $Title"
}

# ----------------------------------------------------------------------------------------------- processes

function ConvertTo-ArgumentString {
    # Quotes arguments the way the Microsoft C runtime parses them back into argv.
    param([string[]] $Arguments)
    $parts = foreach ($a in $Arguments) {
        if ($null -eq $a) { continue }
        if ($a -ne '' -and $a -notmatch '[\s"]') { $a; continue }
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.Append('"')
        $slashes = 0
        foreach ($ch in $a.ToCharArray()) {
            if ($ch -eq '\') { $slashes++; continue }
            if ($ch -eq '"') { [void]$sb.Append([char]'\', 2 * $slashes + 1); [void]$sb.Append('"'); $slashes = 0; continue }
            if ($slashes) { [void]$sb.Append([char]'\', $slashes); $slashes = 0 }
            [void]$sb.Append($ch)
        }
        if ($slashes) { [void]$sb.Append([char]'\', 2 * $slashes) }
        [void]$sb.Append('"')
        $sb.ToString()
    }
    return ($parts -join ' ')
}

function Invoke-Process {
    # Runs a program without a console window and returns @{ ExitCode; Output; TimedOut }.
    # -Stream writes each output line to the log as it comes and shows lines that match -Show on the console.
    param([Parameter(Mandatory)] [string] $FilePath,
          [string[]] $Arguments = @(),
          [string] $ArgumentString,
          [string] $WorkingDirectory,
          [int] $TimeoutSeconds = 0,
          [switch] $Stream,
          [string] $Show = '',
          [hashtable] $Environment = @{})
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $FilePath
    if ($PSBoundParameters.ContainsKey('ArgumentString')) { $psi.Arguments = $ArgumentString }
    else { $psi.Arguments = ConvertTo-ArgumentString $Arguments }
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    if ($WorkingDirectory) { $psi.WorkingDirectory = $WorkingDirectory }
    $psi.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
    foreach ($k in $Environment.Keys) { $psi.EnvironmentVariables[$k] = [string]$Environment[$k] }
    Write-DyLog ("> {0} {1}" -f $FilePath, $psi.Arguments)
    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    $lines = New-Object System.Collections.Generic.List[string]
    $timedOut = $false
    if ($Stream) {
        $errTask = $proc.StandardError.ReadToEndAsync()
        while ($null -ne ($line = $proc.StandardOutput.ReadLine())) {
            $lines.Add($line)
            Write-DyLog "  $line"
            if ($Show -and $line -match $Show) { Write-Host "       $line" -ForegroundColor DarkGray }
        }
        $proc.WaitForExit()
        $err = $errTask.Result
        foreach ($l in ($err -split "`r?`n")) { if ($l) { $lines.Add($l); Write-DyLog "  $l" } }
    } else {
        $outTask = $proc.StandardOutput.ReadToEndAsync()
        $errTask = $proc.StandardError.ReadToEndAsync()
        $limit = -1
        if ($TimeoutSeconds -gt 0) { $limit = $TimeoutSeconds * 1000 }
        if (-not $proc.WaitForExit($limit)) {
            $timedOut = $true
            try { & taskkill.exe /PID $proc.Id /T /F 2>&1 | Out-Null } catch { }
            [void]$proc.WaitForExit(10000)
        }
        $text = ''
        if ($outTask.Wait(5000)) { $text += $outTask.Result }
        if ($errTask.Wait(5000)) { $text += $errTask.Result }
        foreach ($l in ($text -split "`r?`n")) { if ($l -ne '') { $lines.Add($l); Write-DyLog "  $l" } }
    }
    $code = -1
    if (-not $timedOut) { $code = $proc.ExitCode }
    Write-DyLog ("  exit code {0}{1}" -f $code, $(if ($timedOut) { ' (timed out)' } else { '' }))
    return @{ ExitCode = $code; Output = $lines.ToArray(); TimedOut = $timedOut }
}

# ----------------------------------------------------------------------------------------------- GPU

function Find-NvidiaSmi {
    $cmd = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in @("$env:SystemRoot\System32\nvidia-smi.exe",
                     "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe")) {
        if (Test-Path -LiteralPath $p) { return $p }
    }
    return $null
}

function ConvertFrom-NvidiaSmiOutput {
    # Parses `nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader`.
    # Returns @{ Status = ok|nodevice|lost|nodriver|nofield|error; Gpus = @(@{Name;Driver;Capability}); Message }.
    param([string] $Text, [int] $ExitCode = 0)
    if ($null -eq $Text) { $Text = '' }
    $flat = (($Text -split "`r?`n") | Where-Object { $_.Trim() -ne '' }) -join ' '
    if ($Text -match '(?i)GPU is lost') {
        return @{ Status = 'lost'; Gpus = @(); Message = 'The NVIDIA driver reports the GPU as lost. Reboot the PC to recover it, then run this again.' }
    }
    if ($Text -match '(?i)No devices were found') {
        return @{ Status = 'nodevice'; Gpus = @(); Message = 'The NVIDIA driver is installed but finds no GPU (is it disabled in Device Manager, or not seated?).' }
    }
    if ($Text -match "(?i)couldn't communicate with the NVIDIA driver|Failed to initialize NVML|NVML.*mismatch") {
        return @{ Status = 'nodriver'; Gpus = @(); Message = "nvidia-smi cannot talk to the NVIDIA driver: $flat. Reboot, and reinstall the driver if that does not help." }
    }
    if ($Text -match '(?i)is not a valid field') {
        return @{ Status = 'nofield'; Gpus = @(); Message = 'This NVIDIA driver is too old to report the compute capability.' }
    }
    $gpus = @()
    foreach ($line in ($Text -split "`r?`n")) {
        $parts = @($line.Split(',') | ForEach-Object { $_.Trim() })
        if ($parts.Count -ge 2 -and $parts[1] -match '^\d+(\.\d+)+$') {
            $cap = $null
            if ($parts.Count -ge 3 -and $parts[2] -match '^\d+\.\d+$') { $cap = $parts[2] }
            $gpus += @{ Name = $parts[0]; Driver = $parts[1]; Capability = $cap }
        }
    }
    if ($gpus.Count -gt 0 -and $ExitCode -eq 0) { return @{ Status = 'ok'; Gpus = $gpus; Message = $null } }
    return @{ Status = 'error'; Gpus = $gpus; Message = "nvidia-smi failed (exit code $ExitCode): $flat" }
}

function Get-NvidiaSmiResult {
    # Runs nvidia-smi (30 s timeout). Status 'missing' when it is not installed.
    $exe = Find-NvidiaSmi
    if (-not $exe) {
        return @{ Status = 'missing'; Gpus = @(); Message = 'nvidia-smi is not installed, so there is no NVIDIA driver on this PC.' }
    }
    $r = Invoke-Process -FilePath $exe -Arguments @('--query-gpu=name,driver_version,compute_cap', '--format=csv,noheader') -TimeoutSeconds 30
    if ($r.TimedOut) { return @{ Status = 'error'; Gpus = @(); Message = 'nvidia-smi did not answer within 30 s; reboot the PC.' } }
    $res = ConvertFrom-NvidiaSmiOutput -Text ($r.Output -join "`n") -ExitCode $r.ExitCode
    if ($res.Status -eq 'nofield') {
        # drivers older than about R510 cannot report compute_cap: name and driver only
        $r = Invoke-Process -FilePath $exe -Arguments @('--query-gpu=name,driver_version', '--format=csv,noheader') -TimeoutSeconds 30
        $res = ConvertFrom-NvidiaSmiOutput -Text ($r.Output -join "`n") -ExitCode $r.ExitCode
    }
    return $res
}

function Test-DriverForVariant {
    # @{ Status = OK|WARN|FAIL; Message } for a Windows driver version and a CUDA variant.
    param([string] $Driver, [Parameter(Mandatory)] [string] $Variant)
    if (-not $DY.Drivers.ContainsKey($Variant)) { return @{ Status = 'OK'; Message = 'No NVIDIA driver is needed for the CPU build.' } }
    $need = $DY.Drivers[$Variant]
    $have = $null
    if ($Driver -and [version]::TryParse(($Driver -replace '[^0-9.]', ''), [ref]$have)) { }
    if ($null -eq $have) {
        return @{ Status = 'WARN'; Message = "The driver version '$Driver' could not be read; CUDA $($need.Cuda) needs $($need.Recommended) or newer." }
    }
    if ($have -lt [version]$need.Minimum) {
        return @{ Status = 'FAIL'; Message = "NVIDIA driver $Driver is too old for any CUDA 12 build: install $($need.Recommended) or newer from nvidia.com, reboot, and run this again." }
    }
    if ($have -lt [version]$need.Recommended) {
        return @{ Status = 'WARN'; Message = "NVIDIA driver $Driver is older than $($need.Recommended), the driver of CUDA $($need.Cuda); PyTorch usually still runs (CUDA minor version compatibility) and the GPU training test below decides, but updating the driver is safer." }
    }
    return @{ Status = 'OK'; Message = "NVIDIA driver $Driver is new enough for CUDA $($need.Cuda) ($($need.Recommended) or newer)." }
}

function Select-TorchVariant {
    # Chooses the PyTorch variant. Returns @{ Variant; Status = OK|WARN|FAIL; Message; Gpu }.
    # A GPU that is present but broken (lost, no driver contact, driver too old) is a FAIL, never a quiet CPU install.
    param([Parameter(Mandatory)] [hashtable] $Smi,
          [ValidateSet('auto', 'cu124', 'cu128', 'cpu')] [string] $Requested = 'auto',
          [switch] $RequireGpu)
    $gpu = $null
    if ($Smi.Gpus.Count -gt 0) { $gpu = $Smi.Gpus[0] }
    if ($Requested -eq 'cpu') {
        if ($RequireGpu) { return @{ Variant = $null; Status = 'FAIL'; Gpu = $gpu; Message = '-RequireGpu and -Torch cpu contradict each other: a GPU build is needed.' } }
        return @{ Variant = 'cpu'; Status = 'OK'; Gpu = $gpu; Message = 'The CPU build of PyTorch, as asked (-Torch cpu); training runs on the CPU.' }
    }
    switch ($Smi.Status) {
        'ok' { }
        { $_ -in 'missing', 'nodevice' } {
            if ($RequireGpu -or $Requested -ne 'auto') {
                return @{ Variant = $null; Status = 'FAIL'; Gpu = $gpu; Message = "$($Smi.Message) A GPU build was asked for, so nothing was installed. Install the NVIDIA driver (or enable the GPU), reboot, and run this again." }
            }
            return @{ Variant = 'cpu'; Status = 'WARN'; Gpu = $gpu; Message = "$($Smi.Message) Installing the CPU build; training will be slow. Use -RequireGpu on a PC that must train on its GPU." }
        }
        default {
            return @{ Variant = $null; Status = 'FAIL'; Gpu = $gpu; Message = "$($Smi.Message) Nothing was installed. Fix the GPU first, or run with -Torch cpu to install without it." }
        }
    }
    $cap = $null
    if ($gpu.Capability) { $cap = [version]$gpu.Capability }
    $suggest = 'cu124'
    if ($null -ne $cap -and $cap -ge $DY.Cu128From) { $suggest = 'cu128' }
    if ($null -ne $cap -and $cap -lt $DY.MinCapability) {
        if ($RequireGpu -or $Requested -ne 'auto') {
            return @{ Variant = $null; Status = 'FAIL'; Gpu = $gpu; Message = "$($gpu.Name) has compute capability $cap; PyTorch 2.6 needs $($DY.MinCapability) or higher, so this GPU cannot train." }
        }
        return @{ Variant = 'cpu'; Status = 'WARN'; Gpu = $gpu; Message = "$($gpu.Name) has compute capability $cap, below the $($DY.MinCapability) PyTorch 2.6 needs: installing the CPU build." }
    }
    $variant = $suggest
    $status = 'OK'
    $note = ''
    if ($Requested -ne 'auto') {
        $variant = $Requested
        if ($Requested -ne $suggest) {
            $status = 'WARN'
            $note = " The GPU calls for $suggest; $Requested was forced with -Torch and may not run on it."
        }
    }
    $capText = 'unknown'
    if ($null -ne $cap) { $capText = "$cap" } else { $status = 'WARN'; $note += ' The compute capability is unknown, so cu124 was assumed.' }
    $what = @{ cu124 = 'CUDA 12.4 build, tested'; cu128 = 'CUDA 12.8 build for compute capability 10.0 and up, not yet tested on a GPU' }[$variant]
    if ($variant -eq 'cu128' -and $status -eq 'OK') { $status = 'WARN' }
    return @{ Variant = $variant; Status = $status; Gpu = $gpu; Message = "$($gpu.Name), compute capability $capText, driver $($gpu.Driver): PyTorch $variant ($what).$note" }
}

function Get-TorchPins {
    # The torch, torchvision and pip pins of a variant's lock and the files it includes with -r:
    # @{ Torch = '2.6.0+cu124'; TorchVision = '0.21.0+cu124'; Pip = '25.3' (or $null); File = <the variant's lock> }.
    param([Parameter(Mandatory)] [string] $RequirementsDir, [Parameter(Mandatory)] [string] $Variant)
    $file = Join-Path $RequirementsDir "$Variant.txt"
    if (-not (Test-Path -LiteralPath $file)) { throw "The lock $file is missing." }
    $pins = @{}
    $queue = New-Object System.Collections.Generic.Queue[string]
    $queue.Enqueue($file)
    $seen = @{}
    while ($queue.Count -gt 0) {
        $f = $queue.Dequeue()
        if ($seen.ContainsKey($f) -or -not (Test-Path -LiteralPath $f)) { continue }
        $seen[$f] = $true
        foreach ($line in Get-Content -LiteralPath $f) {
            if ($line -match '^\s*(torch|torchvision|pip)==([^\s#;]+)') { $pins[$Matches[1]] = $Matches[2] }
            elseif ($line -match '^\s*-r\s+(\S+)') { $queue.Enqueue((Join-Path (Split-Path -Parent $f) $Matches[1])) }
        }
    }
    if (-not $pins.ContainsKey('torch') -or -not $pins.ContainsKey('torchvision')) { throw "$file pins no torch or torchvision." }
    return @{ Torch = $pins['torch']; TorchVision = $pins['torchvision']; Pip = $pins['pip']; File = $file }
}

# ----------------------------------------------------------------------------------------------- Python

function Test-PythonExe {
    # @{ Ok; Version; Bits; Path } for a python.exe: Ok when it is 3.11 and 64-bit.
    param([string] $Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return @{ Ok = $false } }
    try {
        $r = Invoke-Process -FilePath $Path -Arguments @('-c', 'import sys,struct;print(sys.version.split()[0], struct.calcsize("P")*8, sys.executable)') -TimeoutSeconds 60
    } catch { return @{ Ok = $false } }
    $line = @($r.Output | Where-Object { $_ -match '^\d+\.\d+\.\d+ \d+ ' })
    if ($r.ExitCode -ne 0 -or $line.Count -eq 0) { return @{ Ok = $false } }
    $parts = $line[0].Split(' ', 3)
    return @{ Ok = ($parts[0] -like '3.11.*' -and $parts[1] -eq '64'); Version = $parts[0]; Bits = $parts[1]; Path = $parts[2] }
}

function Find-Python311 {
    # A 64-bit Python 3.11: the py launcher, then the registry (all users first). Returns @{ Path; Version; AllUsers } or $null.
    $candidates = New-Object System.Collections.Generic.List[object]
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($py) {
        try {
            $r = Invoke-Process -FilePath $py.Source -Arguments @('-3.11', '-c', 'import sys;print(sys.executable)') -TimeoutSeconds 60
            if ($r.ExitCode -eq 0) { foreach ($l in $r.Output) { if ($l -match 'python\.exe$') { $candidates.Add($l.Trim()) } } }
        } catch { }
    }
    foreach ($hive in 'HKLM:', 'HKCU:') {
        $key = "$hive\SOFTWARE\Python\PythonCore\3.11\InstallPath"
        if (Test-Path $key) {
            $item = Get-ItemProperty -Path $key -ErrorAction SilentlyContinue
            if ($item.ExecutablePath) { $candidates.Add($item.ExecutablePath) }
            elseif ($item.'(default)') { $candidates.Add((Join-Path $item.'(default)' 'python.exe')) }
        }
    }
    foreach ($c in $candidates) {
        $t = Test-PythonExe $c
        if ($t.Ok) {
            $allUsers = -not ($t.Path -like "$env:USERPROFILE\*" -or $t.Path -like "$env:LOCALAPPDATA\*")
            return @{ Path = $t.Path; Version = $t.Version; AllUsers = $allUsers }
        }
    }
    return $null
}

# ----------------------------------------------------------------------------------------------- files

function Get-Sha256 {
    param([Parameter(Mandatory)] [string] $Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Save-Url {
    # Downloads to <OutFile>.part, checks the SHA-256, then moves it into place. Throws on a mismatch.
    param([Parameter(Mandatory)] [string] $Url, [Parameter(Mandatory)] [string] $OutFile, [string] $Sha256)
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $part = "$OutFile.part"
    if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part -Force }
    $old = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest -Uri $Url -OutFile $part -UseBasicParsing -TimeoutSec 600
    } finally { $ProgressPreference = $old }
    if ($Sha256) {
        $got = Get-Sha256 $part
        if ($got -ne $Sha256.ToLowerInvariant()) {
            Remove-Item -LiteralPath $part -Force
            throw "$Url downloaded with SHA-256 $got, not the pinned $Sha256."
        }
    }
    Move-Item -LiteralPath $part -Destination $OutFile -Force
}

function Get-WeightNames {
    param([string[]] $Sizes)
    $names = @()
    foreach ($s in $Sizes) {
        $s = $s.Trim().ToLowerInvariant()
        if ($s -notin 'n', 's', 'm') { throw "Unknown size '$s': use n, s or m." }
        $names += "yolo26$s-cls.pt", "yolo26$s-seg.pt", "yolo26$s.pt"
    }
    return $names
}

function Get-FullPathNormal {
    param([Parameter(Mandatory)] [string] $Path)
    $full = [System.IO.Path]::GetFullPath($Path)
    $root = [System.IO.Path]::GetPathRoot($full)
    if ($full.Length -gt $root.Length) { $full = $full.TrimEnd('\', '/') }
    return $full
}

function Assert-SafeRoot {
    # Throws unless $Path can be an install or data folder that is safe to delete inside: absolute, not a drive root,
    # not a system or profile folder.
    param([Parameter(Mandatory)] [AllowEmptyString()] [string] $Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { throw 'Refusing an empty path.' }
    if ($Path -notmatch '^[A-Za-z]:[\\/]') { throw "Refusing '$Path': a full local path such as C:\DefectYolo is needed." }
    $full = Get-FullPathNormal $Path
    if ($full -eq [System.IO.Path]::GetPathRoot($full)) { throw "Refusing '$full': it is a drive root." }
    $guarded = @($env:SystemRoot, $env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:ProgramData, $env:USERPROFILE,
                 $env:PUBLIC, $env:APPDATA, $env:LOCALAPPDATA, (Split-Path $env:USERPROFILE -Parent), $env:windir,
                 "$env:SystemDrive\Users", "$env:SystemDrive\Windows")
    foreach ($g in $guarded) {
        if ($g -and ($full -eq (Get-FullPathNormal $g))) { throw "Refusing '$full': it is a system or profile folder." }
    }
    return $full
}

function Assert-Inside {
    # Throws unless $Path is strictly inside $Root (after Assert-SafeRoot on the root).
    param([Parameter(Mandatory)] [AllowEmptyString()] [string] $Path, [Parameter(Mandatory)] [string] $Root)
    if ([string]::IsNullOrWhiteSpace($Path)) { throw 'Refusing an empty path.' }
    $r = Assert-SafeRoot $Root
    $p = Get-FullPathNormal $Path
    if (-not $p.StartsWith($r + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing '$p': it is not inside $r."
    }
    return $p
}

function Remove-DirectorySafe {
    # Deletes a folder that is inside $Root (or $Root itself with -RootItself). Links and junctions inside are removed
    # without following them, so nothing outside the folder is touched. Read-only files are deleted too.
    param([Parameter(Mandatory)] [string] $Path, [Parameter(Mandatory)] [string] $Root, [switch] $RootItself)
    if ($RootItself) {
        $full = Assert-SafeRoot $Path
        if ((Get-FullPathNormal $Path) -ne (Get-FullPathNormal $Root)) { throw "Refusing '$Path': it is not $Root." }
    } else {
        $full = Assert-Inside -Path $Path -Root $Root
    }
    if (-not (Test-Path -LiteralPath $full)) { return }
    $item = Get-Item -LiteralPath $full -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        [System.IO.Directory]::Delete($full, $false)
        return
    }
    Remove-TreeNoFollow ([System.IO.DirectoryInfo]$full)
}

function Remove-TreeNoFollow {
    param([System.IO.DirectoryInfo] $Dir)
    foreach ($entry in $Dir.GetFileSystemInfos()) {
        $isLink = ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0
        if ($entry -is [System.IO.DirectoryInfo]) {
            if ($isLink) { [System.IO.Directory]::Delete($entry.FullName, $false) }
            else { Remove-TreeNoFollow $entry }
        } else {
            if ($entry.Attributes -band [IO.FileAttributes]::ReadOnly) { $entry.Attributes = [IO.FileAttributes]::Normal }
            $entry.Delete()
        }
    }
    if ($Dir.Attributes -band [IO.FileAttributes]::ReadOnly) { $Dir.Attributes = [IO.FileAttributes]::Directory }
    $Dir.Delete($false)
}

function Write-TextFile {
    # UTF-8 without BOM, as the contract's JSON rules ask.
    param([Parameter(Mandatory)] [string] $Path, [Parameter(Mandatory)] [AllowEmptyString()] [string] $Text)
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding $false))
}

# ----------------------------------------------------------------------------------------------- HTTP

function Invoke-Http {
    # A local HTTP call without a proxy. Returns @{ Status; Json; Text; Error }; Status 0 when nothing answered.
    param([string] $Method = 'GET', [Parameter(Mandatory)] [string] $Url, [int] $TimeoutSec = 10)
    try {
        $req = [System.Net.HttpWebRequest]::Create($Url)
        $req.Method = $Method
        $req.Proxy = $null
        $req.Timeout = $TimeoutSec * 1000
        $req.ReadWriteTimeout = $TimeoutSec * 1000
        if ($Method -ne 'GET') { $req.ContentLength = 0 }
        try { $resp = $req.GetResponse() }
        catch {
            # PowerShell wraps the WebException; an HTTP error status still carries the response
            $ex = $_.Exception
            while ($ex -and -not ($ex -is [System.Net.WebException])) { $ex = $ex.InnerException }
            if ($ex -and $ex.Response) { $resp = $ex.Response } else { throw }
        }
        $reader = New-Object System.IO.StreamReader($resp.GetResponseStream(), [System.Text.Encoding]::UTF8)
        $text = $reader.ReadToEnd()
        $reader.Close()
        $status = [int]$resp.StatusCode
        $resp.Close()
        $json = $null
        try { $json = $text | ConvertFrom-Json } catch { }
        return @{ Status = $status; Json = $json; Text = $text; Error = $null }
    } catch {
        # the innermost message ("Unable to connect to the remote server"), not PowerShell's "Exception calling ..."
        $ex = $_.Exception
        while ($ex.InnerException) { $ex = $ex.InnerException }
        return @{ Status = 0; Json = $null; Text = ''; Error = $ex.Message }
    }
}

function Wait-TrainerHealth {
    # Polls GET /v1/health until the first readiness check has finished. Returns the last answer.
    param([int] $Port, [int] $TimeoutSec = 300)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $last = $null
    while ((Get-Date) -lt $deadline) {
        $last = Invoke-Http -Url "http://127.0.0.1:$Port/v1/health" -TimeoutSec 10
        if ($last.Status -eq 200 -and $last.Json -and -not $last.Json.checking) { return $last }
        Start-Sleep -Seconds 2
    }
    return $last
}

function Wait-InferenceHealth {
    param([int] $Port, [int] $TimeoutSec = 90)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    $last = $null
    while ((Get-Date) -lt $deadline) {
        $last = Invoke-Http -Url "http://127.0.0.1:$Port/v1/health" -TimeoutSec 10
        if ($last.Status -eq 200 -and $last.Json -and $last.Json.ok) { return $last }
        Start-Sleep -Seconds 2
    }
    return $last
}

function Get-PortOwner {
    # The process listening on a local TCP port, or $null.
    param([int] $Port)
    $conn = $null
    try { $conn = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction Stop | Select-Object -First 1 } catch { }
    if (-not $conn) { return $null }
    $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
    $path = $null
    if ($proc) { try { $path = $proc.Path } catch { } }
    return @{ Pid = $conn.OwningProcess; Name = $(if ($proc) { $proc.ProcessName } else { '?' }); Path = $path }
}

# ----------------------------------------------------------------------------------------------- autostart

function ConvertTo-XmlText {
    param([string] $Text)
    return [System.Security.SecurityElement]::Escape($Text)
}

function New-TrainerTaskXml {
    # The scheduled task that runs the trainer as SYSTEM: at boot (after one minute) and, as a watchdog, every five
    # minutes; a running instance makes the extra starts no-ops (IgnoreNew). No time limit, normal priority.
    param([Parameter(Mandatory)] [string] $PythonExe, [Parameter(Mandatory)] [string] $Arguments,
          [Parameter(Mandatory)] [string] $WorkingDirectory, [int] $Port = 5180)
    $desc = ConvertTo-XmlText "defect-yolo-service trainer on http://127.0.0.1:$Port, started with Windows by install\Install-DefectYolo.ps1."
    $lines = @(
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        '  <RegistrationInfo>'
        "    <Description>$desc</Description>"
        '  </RegistrationInfo>'
        '  <Triggers>'
        '    <BootTrigger><Enabled>true</Enabled><Delay>PT1M</Delay></BootTrigger>'
        '    <TimeTrigger>'
        '      <Repetition><Interval>PT5M</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition>'
        '      <StartBoundary>2026-01-01T00:00:00</StartBoundary>'
        '      <Enabled>true</Enabled>'
        '    </TimeTrigger>'
        '  </Triggers>'
        '  <Principals>'
        '    <Principal id="Author">'
        '      <UserId>S-1-5-18</UserId>'
        '      <RunLevel>HighestAvailable</RunLevel>'
        '    </Principal>'
        '  </Principals>'
        '  <Settings>'
        '    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>'
        '    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>'
        '    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>'
        '    <AllowHardTerminate>true</AllowHardTerminate>'
        '    <StartWhenAvailable>true</StartWhenAvailable>'
        '    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>'
        '    <IdleSettings><StopOnIdleEnd>false</StopOnIdleEnd><RestartOnIdle>false</RestartOnIdle></IdleSettings>'
        '    <AllowStartOnDemand>true</AllowStartOnDemand>'
        '    <Enabled>true</Enabled>'
        '    <Hidden>false</Hidden>'
        '    <RunOnlyIfIdle>false</RunOnlyIfIdle>'
        '    <WakeToRun>false</WakeToRun>'
        '    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>'
        '    <Priority>5</Priority>'
        '    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>'
        '  </Settings>'
        '  <Actions Context="Author">'
        '    <Exec>'
        "      <Command>$(ConvertTo-XmlText $PythonExe)</Command>"
        "      <Arguments>$(ConvertTo-XmlText $Arguments)</Arguments>"
        "      <WorkingDirectory>$(ConvertTo-XmlText $WorkingDirectory)</WorkingDirectory>"
        '    </Exec>'
        '  </Actions>'
        '</Task>'
    )
    return ($lines -join "`r`n")
}

function Get-AutostartPlan {
    # The exact actions that make both services start with Windows, as a list the installer runs or prints:
    #   @{ Kind = 'native'; File; Arguments; What }   or   @{ Kind = 'task'; Name; Xml; What }  or  @{ Kind = 'acl'; ... }
    param([Parameter(Mandatory)] [string] $InstallDir, [Parameter(Mandatory)] [string] $DataDir,
          [int] $TrainerPort = 5180, [int] $InferencePort = 5181, [switch] $RequireGpu, [switch] $ServiceExists)
    # [IO.Path]::Combine, not Join-Path: the plan can be made for a drive this PC does not have
    $exe = [System.IO.Path]::Combine($InstallDir, 'inference\DefectYolo.Inference.exe')
    $inferenceData = [System.IO.Path]::Combine($DataDir, 'inference')
    # binPath holds the whole command line; the program and the data root are always quoted
    $bin = '"{0}" --port {1} --data-root "{2}"' -f $exe, $InferencePort, $inferenceData
    $binArg = ConvertTo-ArgumentString @($bin)
    $display = '"Defect YOLO inference"'
    $plan = New-Object System.Collections.Generic.List[object]
    if ($ServiceExists) {
        $plan.Add(@{ Kind = 'native'; File = 'sc.exe'; What = 'update the inference service'
                     Arguments = "config $($DY.ServiceName) binPath= $binArg start= delayed-auto DisplayName= $display" })
    } else {
        $plan.Add(@{ Kind = 'native'; File = 'sc.exe'; What = 'create the inference service'
                     Arguments = "create $($DY.ServiceName) binPath= $binArg start= delayed-auto DisplayName= $display" })
    }
    $plan.Add(@{ Kind = 'native'; File = 'sc.exe'; What = 'describe the inference service'
                 Arguments = "description $($DY.ServiceName) `"Defect predictions over HTTP on 127.0.0.1:$InferencePort (defect-yolo-service).`"" })
    $plan.Add(@{ Kind = 'native'; File = 'sc.exe'; What = 'restart the inference service when it fails'
                 Arguments = "failure $($DY.ServiceName) reset= 86400 actions= restart/10000/restart/30000/restart/60000" })
    $plan.Add(@{ Kind = 'native'; File = 'sc.exe'; What = 'count a non-zero exit as a failure too'
                 Arguments = "failureflag $($DY.ServiceName) 1" })

    $python = [System.IO.Path]::Combine($InstallDir, 'trainer\.venv\Scripts\python.exe')
    $trainerArgs = @('-m', 'dys_trainer', 'serve', '--port', "$TrainerPort", '--data-root', [System.IO.Path]::Combine($DataDir, 'trainer'),
                     '--weights-dir', [System.IO.Path]::Combine($InstallDir, 'weights'), '--log-file', [System.IO.Path]::Combine($DataDir, 'logs\trainer.log'))
    if ($RequireGpu) { $trainerArgs += '--require-gpu' }
    $xml = New-TrainerTaskXml -PythonExe $python -Arguments (ConvertTo-ArgumentString $trainerArgs) -WorkingDirectory ([System.IO.Path]::Combine($InstallDir, 'trainer')) -Port $TrainerPort
    $plan.Add(@{ Kind = 'task'; Name = $DY.TaskName; Xml = $xml; What = 'register the trainer task (runs as SYSTEM at startup)' })
    $plan.Add(@{ Kind = 'native'; File = 'sc.exe'; What = 'start the inference service'; Arguments = "start $($DY.ServiceName)" })
    $plan.Add(@{ Kind = 'starttask'; Name = $DY.TaskName; What = 'start the trainer task now' })
    return $plan
}

function Invoke-AutostartPlan {
    # Runs the plan, or with -DryRun prints every action exactly and changes nothing. Returns $true when all succeeded.
    param([Parameter(Mandatory)] $Plan, [switch] $DryRun)
    $ok = $true
    foreach ($step in $Plan) {
        switch ($step.Kind) {
            'native' {
                if ($DryRun) { Write-Step INFO "dry run, would $($step.What): $($step.File) $($step.Arguments)"; continue }
                $r = Invoke-Process -FilePath $step.File -ArgumentString $step.Arguments -TimeoutSeconds 120
                $text = ($r.Output -join ' ').Trim()
                if ($r.ExitCode -eq 0) { Write-Step OK "$($step.What)." }
                elseif ($step.Arguments -like 'start *' -and $text -match '1056') { Write-Step OK "$($step.What): it was already running." }
                else { Write-Step FAIL "Could not $($step.What) (sc.exe exit code $($r.ExitCode)): $text"; $ok = $false }
            }
            'task' {
                if ($DryRun) {
                    Write-Step INFO "dry run, would $($step.What): Register-ScheduledTask -TaskName '$($step.Name)' -Xml <below> -Force"
                    foreach ($l in ($step.Xml -split "`r`n")) { Write-Host "       $l" -ForegroundColor DarkGray; Write-DyLog "       $l" }
                    continue
                }
                try {
                    Register-ScheduledTask -TaskName $step.Name -Xml $step.Xml -Force -ErrorAction Stop | Out-Null
                    Write-Step OK "$($step.What)."
                } catch { Write-Step FAIL "Could not $($step.What): $($_.Exception.Message)"; $ok = $false }
            }
            'starttask' {
                if ($DryRun) { Write-Step INFO "dry run, would $($step.What): Start-ScheduledTask -TaskName '$($step.Name)'"; continue }
                try { Start-ScheduledTask -TaskName $step.Name -ErrorAction Stop; Write-Step OK "$($step.What)." }
                catch { Write-Step FAIL "Could not $($step.What): $($_.Exception.Message)"; $ok = $false }
            }
        }
    }
    return $ok
}

function Stop-DefectYoloServices {
    # Stops the inference service, the trainer task and any process that runs from $InstallDir (workers included),
    # so their files can be replaced. Changes nothing that is not running.
    param([Parameter(Mandatory)] [string] $InstallDir, [switch] $DryRun)
    $svc = Get-Service -Name $DY.ServiceName -ErrorAction SilentlyContinue
    if ($svc -and $svc.Status -ne 'Stopped') {
        if ($DryRun) { Write-Step INFO "dry run, would stop the service $($DY.ServiceName): sc.exe stop $($DY.ServiceName)" }
        else {
            Write-Step INFO "Stopping the service $($DY.ServiceName) for the update."
            [void](Invoke-Process -FilePath 'sc.exe' -Arguments @('stop', $DY.ServiceName) -TimeoutSeconds 60)
            try { $svc.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(60)) } catch { Write-Step WARN "The service $($DY.ServiceName) did not stop within 60 s." }
        }
    }
    $task = Get-ScheduledTask -TaskName $DY.TaskName -ErrorAction SilentlyContinue
    if ($task -and $task.State -eq 'Running') {
        if ($DryRun) { Write-Step INFO "dry run, would stop the task $($DY.TaskName): Stop-ScheduledTask -TaskName $($DY.TaskName)" }
        else {
            Write-Step INFO "Stopping the task $($DY.TaskName) for the update."
            try { Stop-ScheduledTask -TaskName $DY.TaskName -ErrorAction Stop } catch { Write-Step WARN "Could not stop $($DY.TaskName): $($_.Exception.Message)" }
        }
    }
    $root = (Get-FullPathNormal $InstallDir) + '\'
    $procs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase) })
    foreach ($p in $procs) {
        if ($DryRun) { Write-Step INFO "dry run, would stop process $($p.ProcessId) ($($p.ExecutablePath))"; continue }
        Write-Step INFO "Stopping process $($p.ProcessId) ($($p.Name)) that runs from $InstallDir."
        try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch { }
    }
}
