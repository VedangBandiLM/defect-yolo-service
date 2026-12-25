<#
.SYNOPSIS
Tests for the installer's functions (install\DefectYolo.Common.ps1), without a GPU and without changing the machine:
nvidia-smi parsing on sample outputs, the PyTorch build choice, the driver minimums, argument quoting, the delete
guards, and the autostart plan and its dry run.

    powershell -NoProfile -ExecutionPolicy Bypass -File install\tests\Test-DefectYoloInstall.ps1

Exit 0 when every test passes.
#>
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent (Split-Path -Parent $here)
. (Join-Path $repo 'install\DefectYolo.Common.ps1')

$script:passed = 0
$script:failedTests = New-Object System.Collections.Generic.List[string]
$script:current = ''

function Test-Case {
    param([string] $Name, [scriptblock] $Body)
    $script:current = $Name
    try { & $Body; $script:passed++; Write-Host "  pass  $Name" -ForegroundColor Green }
    catch { $script:failedTests.Add("$Name`: $($_.Exception.Message)"); Write-Host "  FAIL  $Name`: $($_.Exception.Message)" -ForegroundColor Red }
}
function Assert-Equal {
    param($Expected, $Actual, [string] $What = '')
    if ($Expected -is [array] -or $Actual -is [array]) {
        $e = ($Expected | ForEach-Object { "$_" }) -join '|'
        $a = ($Actual | ForEach-Object { "$_" }) -join '|'
        if ($e -cne $a) { throw "$What expected [$e], got [$a]" }
        return
    }
    if ("$Expected" -cne "$Actual") { throw "$What expected '$Expected', got '$Actual'" }
}
function Assert-True { param($Condition, [string] $What) if (-not $Condition) { throw "not true: $What" } }
function Assert-Throws {
    param([scriptblock] $Body, [string] $Like = '*')
    $threw = $false
    try { & $Body } catch { $threw = $true; if ($_.Exception.Message -notlike $Like) { throw "threw '$($_.Exception.Message)', expected like '$Like'" } }
    if (-not $threw) { throw "did not throw (expected like '$Like')" }
}

# a 64-bit Python 3.11 to check argument quoting against the C runtime's parser
$py = Find-Python311
function Get-ParsedArgs {
    param([string] $ArgumentString)
    $r = Invoke-Process -FilePath $py.Path -ArgumentString ('-c "import sys,json;print(json.dumps(sys.argv[1:]))" ' + $ArgumentString) -TimeoutSeconds 60
    # Windows PowerShell 5.1 does not unroll a JSON array, so enumerate it here
    $array = ConvertFrom-Json -InputObject ($r.Output | Select-Object -Last 1)
    return @($array | ForEach-Object { $_ })
}

Write-Host 'nvidia-smi samples' -ForegroundColor Cyan
$samples = @{
    a2000   = 'NVIDIA RTX A2000 12GB, 553.24, 8.6'
    rtx5090 = 'NVIDIA GeForce RTX 5090, 576.80, 12.0'
    t550    = 'NVIDIA T550 Laptop GPU, 621.40, 7.5'
    two     = "NVIDIA RTX A4000, 560.94, 8.6`r`nNVIDIA T400 4GB, 560.94, 7.5"
    kepler  = 'NVIDIA Quadro K2200, 472.12, 5.0'
    old     = 'Tesla K40m, 470.82, 3.5'
    lost    = 'Unable to determine the device handle for GPU0000:01:00.0: GPU is lost.  Reboot the system to recover this GPU'
    none    = 'No devices were found'
    nodrv   = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running."
    nofield = 'Field "compute_cap" is not a valid field to query.'
    comma   = 'NVIDIA GeForce RTX 4090, D, 566.36, 8.9'
}

Test-Case 'a normal compute capability 8.6 card' {
    $r = ConvertFrom-NvidiaSmiOutput -Text $samples.a2000 -ExitCode 0
    Assert-Equal 'ok' $r.Status
    Assert-Equal 1 $r.Gpus.Count
    Assert-Equal 'NVIDIA RTX A2000 12GB' $r.Gpus[0].Name
    Assert-Equal '553.24' $r.Gpus[0].Driver
    Assert-Equal '8.6' $r.Gpus[0].Capability
}
Test-Case 'compute capability 12.0 and two GPUs' {
    Assert-Equal '12.0' (ConvertFrom-NvidiaSmiOutput -Text $samples.rtx5090).Gpus[0].Capability
    $r = ConvertFrom-NvidiaSmiOutput -Text $samples.two
    Assert-Equal 2 $r.Gpus.Count
    Assert-Equal 'NVIDIA T400 4GB' $r.Gpus[1].Name
}
Test-Case '"GPU is lost" means reboot' {
    $r = ConvertFrom-NvidiaSmiOutput -Text $samples.lost -ExitCode 15
    Assert-Equal 'lost' $r.Status
    Assert-True ($r.Message -like '*Reboot*') 'message says reboot'
}
Test-Case 'no devices, no driver contact, an old driver without compute_cap' {
    Assert-Equal 'nodevice' (ConvertFrom-NvidiaSmiOutput -Text $samples.none -ExitCode 6).Status
    Assert-Equal 'nodriver' (ConvertFrom-NvidiaSmiOutput -Text $samples.nodrv -ExitCode 9).Status
    Assert-Equal 'nofield' (ConvertFrom-NvidiaSmiOutput -Text $samples.nofield -ExitCode 2).Status
    Assert-Equal 'error' (ConvertFrom-NvidiaSmiOutput -Text '' -ExitCode 1).Status
    $r = ConvertFrom-NvidiaSmiOutput -Text 'Quadro P1000, 431.02' -ExitCode 0
    Assert-Equal 'ok' $r.Status
    Assert-Equal $null $r.Gpus[0].Capability
}
Test-Case 'nvidia-smi missing' {
    function Find-NvidiaSmi { return $null }
    $r = Get-NvidiaSmiResult
    Assert-Equal 'missing' $r.Status
    Assert-True ($r.Message -like '*not installed*') 'message'
}

Write-Host 'PyTorch build choice' -ForegroundColor Cyan
function Smi([string] $Name) { return ConvertFrom-NvidiaSmiOutput -Text $samples[$Name] -ExitCode 0 }
Test-Case 'auto: 8.6 and 7.5 get cu124, 12.0 gets cu128 (marked untested)' {
    $c = Select-TorchVariant -Smi (Smi a2000)
    Assert-Equal 'cu124' $c.Variant
    Assert-Equal 'OK' $c.Status
    Assert-Equal 'cu124' (Select-TorchVariant -Smi (Smi t550)).Variant
    $c = Select-TorchVariant -Smi (Smi rtx5090) -RequireGpu
    Assert-Equal 'cu128' $c.Variant
    Assert-Equal 'WARN' $c.Status
    Assert-True ($c.Message -like '*not yet tested*') 'cu128 says untested'
    Assert-Equal 'cu124' (Select-TorchVariant -Smi (Smi kepler)).Variant
}
Test-Case 'a GPU below compute capability 5.0' {
    $c = Select-TorchVariant -Smi (Smi old)
    Assert-Equal 'cpu' $c.Variant
    Assert-Equal 'WARN' $c.Status
    Assert-Equal 'FAIL' (Select-TorchVariant -Smi (Smi old) -RequireGpu).Status
}
Test-Case 'a lost GPU or no driver contact stops, also without -RequireGpu' {
    foreach ($s in 'lost', 'nodrv') {
        $c = Select-TorchVariant -Smi (ConvertFrom-NvidiaSmiOutput -Text $samples[$s] -ExitCode 9)
        Assert-Equal 'FAIL' $c.Status $s
        Assert-Equal $null $c.Variant $s
    }
    $c = Select-TorchVariant -Smi (ConvertFrom-NvidiaSmiOutput -Text $samples.lost -ExitCode 15) -Requested cpu
    Assert-Equal 'cpu' $c.Variant 'an explicit -Torch cpu still installs'
}
Test-Case 'no NVIDIA GPU: the CPU build, unless a GPU is required' {
    $missing = @{ Status = 'missing'; Gpus = @(); Message = 'nvidia-smi is not installed.' }
    $c = Select-TorchVariant -Smi $missing
    Assert-Equal 'cpu' $c.Variant
    Assert-Equal 'WARN' $c.Status
    Assert-Equal 'FAIL' (Select-TorchVariant -Smi $missing -RequireGpu).Status
    Assert-Equal 'FAIL' (Select-TorchVariant -Smi (ConvertFrom-NvidiaSmiOutput -Text $samples.none -ExitCode 6) -RequireGpu).Status
    Assert-Equal 'FAIL' (Select-TorchVariant -Smi $missing -Requested cu124).Status
}
Test-Case 'forced builds' {
    Assert-Equal 'cpu' (Select-TorchVariant -Smi (Smi a2000) -Requested cpu).Variant
    Assert-Equal 'FAIL' (Select-TorchVariant -Smi (Smi a2000) -Requested cpu -RequireGpu).Status
    $c = Select-TorchVariant -Smi (Smi rtx5090) -Requested cu124
    Assert-Equal 'cu124' $c.Variant
    Assert-Equal 'WARN' $c.Status
    Assert-True ($c.Message -like '*calls for cu128*') 'mismatch explained'
}

Write-Host 'driver minimums' -ForegroundColor Cyan
Test-Case 'cu124 and cu128 driver checks' {
    Assert-Equal 'OK' (Test-DriverForVariant -Driver '621.40' -Variant cu124).Status
    Assert-Equal 'OK' (Test-DriverForVariant -Driver '551.61' -Variant cu124).Status
    Assert-Equal 'WARN' (Test-DriverForVariant -Driver '537.13' -Variant cu124).Status
    Assert-Equal 'FAIL' (Test-DriverForVariant -Driver '472.12' -Variant cu124).Status
    Assert-Equal 'WARN' (Test-DriverForVariant -Driver '566.36' -Variant cu128).Status
    Assert-Equal 'OK' (Test-DriverForVariant -Driver '572.16' -Variant cu128).Status
    Assert-Equal 'WARN' (Test-DriverForVariant -Driver 'unknown' -Variant cu124).Status
    Assert-Equal 'OK' (Test-DriverForVariant -Driver $null -Variant cpu).Status
}

Write-Host 'locks, weights and pins' -ForegroundColor Cyan
Test-Case 'torch pins per variant come from the locks' {
    $req = Join-Path $repo 'trainer\requirements'
    Assert-Equal '2.6.0+cu124' (Get-TorchPins -RequirementsDir $req -Variant cu124).Torch
    Assert-Equal '0.21.0+cu124' (Get-TorchPins -RequirementsDir $req -Variant cu124).TorchVision
    Assert-Equal '2.7.1+cu128' (Get-TorchPins -RequirementsDir $req -Variant cu128).Torch
    Assert-Equal '0.22.1+cu128' (Get-TorchPins -RequirementsDir $req -Variant cu128).TorchVision
    Assert-Equal '2.6.0+cpu' (Get-TorchPins -RequirementsDir $req -Variant cpu).Torch
    Assert-Equal '25.3' (Get-TorchPins -RequirementsDir $req -Variant cu124).Pip
    Assert-Equal '25.3' (Get-TorchPins -RequirementsDir $req -Variant cu128).Pip
    Assert-Throws { Get-TorchPins -RequirementsDir $req -Variant cu999 } '*missing*'
}
Test-Case 'weight names and their pinned hashes' {
    $names = Get-WeightNames @('n', 's')
    Assert-Equal @('yolo26n-cls.pt', 'yolo26n-seg.pt', 'yolo26n.pt', 'yolo26s-cls.pt', 'yolo26s-seg.pt', 'yolo26s.pt') $names
    foreach ($n in (Get-WeightNames @('n', 's', 'm'))) { Assert-True ($DY.Weights[$n] -match '^[0-9a-f]{64}$') "pin for $n" }
    Assert-Throws { Get-WeightNames @('x') } "*Unknown size*"
    $ci = Get-Content -LiteralPath (Join-Path $repo '.github\workflows\trainer.yml') -Raw
    foreach ($n in 'yolo26n-cls.pt', 'yolo26n-seg.pt', 'yolo26n.pt') { Assert-True ($ci -match [regex]::Escape("`"$n`": `"$($DY.Weights[$n])`"")) "CI pin of $n agrees" }
}
Test-Case 'the scripts are ASCII only' {
    foreach ($f in Get-ChildItem -LiteralPath (Join-Path $repo 'install') -Filter '*.ps1' -Recurse) {
        $bytes = [System.IO.File]::ReadAllBytes($f.FullName)
        $bad = @($bytes | Where-Object { $_ -gt 127 }).Count
        Assert-Equal 0 $bad "non-ASCII bytes in $($f.Name)"
    }
}

Write-Host 'argument quoting' -ForegroundColor Cyan
if ($py) {
    Test-Case 'arguments survive the C runtime parser' {
        $cases = @('plain', 'with space', 'C:\Program Files\x\', 'quote"inside', 'trailing\\', '', 'a\"b', '--data-root=C:\a b\c')
        $parsed = Get-ParsedArgs (ConvertTo-ArgumentString $cases)
        Assert-Equal $cases.Count $parsed.Count 'count'
        for ($i = 0; $i -lt $cases.Count; $i++) { Assert-Equal $cases[$i] $parsed[$i] "argument $i" }
    }
} else { Write-Host '  skip  argument quoting (no Python 3.11 found)' -ForegroundColor Yellow }

Write-Host 'delete guards' -ForegroundColor Cyan
$scratch = Join-Path ([System.IO.Path]::GetTempPath()) ("dy-test-{0}" -f [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $scratch | Out-Null
try {
    Test-Case 'refuses empty paths, drive roots, relative paths and system folders' {
        Assert-Throws { Assert-SafeRoot '' } '*empty*'
        Assert-Throws { Assert-SafeRoot 'C:\' } '*drive root*'
        Assert-Throws { Assert-SafeRoot 'C:' } '*full local path*'
        Assert-Throws { Assert-SafeRoot 'relative\folder' } '*full local path*'
        Assert-Throws { Assert-SafeRoot '\\server\share\x' } '*full local path*'
        Assert-Throws { Assert-SafeRoot $env:SystemRoot } '*system or profile*'
        Assert-Throws { Assert-SafeRoot $env:USERPROFILE } '*system or profile*'
        Assert-Throws { Assert-SafeRoot $env:ProgramData } '*system or profile*'
        Assert-Throws { Assert-SafeRoot "$env:ProgramFiles\" } '*system or profile*'
        Assert-Equal 'C:\DefectYolo' (Assert-SafeRoot 'C:\DefectYolo\')
        Assert-Throws { Assert-Inside -Path 'C:\DefectYolo' -Root 'C:\DefectYolo' } '*not inside*'
        Assert-Throws { Assert-Inside -Path 'C:\DefectYoloX\a' -Root 'C:\DefectYolo' } '*not inside*'
        Assert-Throws { Assert-Inside -Path 'C:\DefectYolo\..\Windows' -Root 'C:\DefectYolo' } '*not inside*'
        Assert-Equal 'C:\DefectYolo\trainer' (Assert-Inside -Path 'C:\DefectYolo\trainer' -Root 'C:\DefectYolo')
    }
    Test-Case 'deletes inside the root, read-only files too, and never follows a junction' {
        $root = Join-Path $scratch 'install'
        $outside = Join-Path $scratch 'outside'
        New-Item -ItemType Directory -Path (Join-Path $root 'trainer\dys_trainer\sub') -Force | Out-Null
        New-Item -ItemType Directory -Path $outside -Force | Out-Null
        Set-Content -LiteralPath (Join-Path $outside 'keep.txt') -Value 'must survive'
        $ro = Join-Path $root 'trainer\dys_trainer\sub\ro.txt'
        Set-Content -LiteralPath $ro -Value 'read-only'
        (Get-Item -LiteralPath $ro).Attributes = 'ReadOnly'
        $junction = Join-Path $root 'trainer\dys_trainer\link'
        $r = Invoke-Process -FilePath 'cmd.exe' -Arguments @('/c', 'mklink', '/J', $junction, $outside) -TimeoutSeconds 30
        Assert-Equal 0 $r.ExitCode 'mklink /J'
        Assert-Throws { Remove-DirectorySafe -Path $root -Root $root } '*not inside*'
        Assert-Throws { Remove-DirectorySafe -Path $outside -Root $root } '*not inside*'
        Remove-DirectorySafe -Path (Join-Path $root 'trainer\dys_trainer') -Root $root
        Assert-True (-not (Test-Path -LiteralPath (Join-Path $root 'trainer\dys_trainer'))) 'folder deleted'
        Assert-True (Test-Path -LiteralPath (Join-Path $outside 'keep.txt')) 'the junction target survived'
        Assert-True (Test-Path -LiteralPath (Join-Path $root 'trainer')) 'the parent stays'
        Remove-DirectorySafe -Path $root -Root $root -RootItself
        Assert-True (-not (Test-Path -LiteralPath $root)) 'root deleted with -RootItself'
        Assert-Throws { Remove-DirectorySafe -Path $outside -Root $root -RootItself } '*is not*'
    }

    Write-Host 'autostart plan and dry run' -ForegroundColor Cyan
    Test-Case 'the exact sc.exe actions, and binPath parses back into one argument' {
        $plan = @(Get-AutostartPlan -InstallDir 'C:\Defect Yolo' -DataDir 'C:\ProgramData\DefectYolo' -TrainerPort 5180 -InferencePort 5181)
        $create = $plan | Where-Object { $_.Kind -eq 'native' -and $_.Arguments -like 'create *' }
        Assert-Equal 'create DefectYoloInference binPath= "\"C:\Defect Yolo\inference\DefectYolo.Inference.exe\" --port 5181 --data-root \"C:\ProgramData\DefectYolo\inference\"" start= delayed-auto DisplayName= "Defect YOLO inference"' $create.Arguments
        if ($py) {
            $argv = Get-ParsedArgs $create.Arguments
            Assert-Equal 'binPath=' $argv[2]
            Assert-Equal '"C:\Defect Yolo\inference\DefectYolo.Inference.exe" --port 5181 --data-root "C:\ProgramData\DefectYolo\inference"' $argv[3]
            Assert-Equal @('start=', 'delayed-auto', 'DisplayName=', 'Defect YOLO inference') $argv[4..7]
        }
        $all = ($plan | Where-Object { $_.Kind -eq 'native' } | ForEach-Object { $_.Arguments }) -join "`n"
        Assert-True ($all -match 'failure DefectYoloInference reset= 86400 actions= restart/10000/restart/30000/restart/60000') 'restart on failure'
        Assert-True ($all -match 'failureflag DefectYoloInference 1') 'failure flag'
        Assert-True ($all -match '(?m)^start DefectYoloInference$') 'start'
        $again = @(Get-AutostartPlan -InstallDir 'C:\DefectYolo' -DataDir 'C:\ProgramData\DefectYolo' -ServiceExists)
        Assert-True (@($again | Where-Object { $_.Arguments -like 'config DefectYoloInference binPath= *' }).Count -eq 1) 'an existing service is updated, not created again'
    }
    Test-Case 'the trainer task: SYSTEM, at startup, watchdog, restart on failure, --require-gpu when asked' {
        $plan = @(Get-AutostartPlan -InstallDir 'C:\DefectYolo' -DataDir 'D:\Data & Models' -TrainerPort 5280 -RequireGpu)
        $task = $plan | Where-Object { $_.Kind -eq 'task' }
        Assert-Equal 'DefectYoloTrainer' $task.Name
        [xml]$x = $task.Xml
        $ns = New-Object System.Xml.XmlNamespaceManager $x.NameTable
        $ns.AddNamespace('t', 'http://schemas.microsoft.com/windows/2004/02/mit/task')
        Assert-Equal 'S-1-5-18' $x.SelectSingleNode('//t:Principal/t:UserId', $ns).InnerText
        Assert-Equal 'PT1M' $x.SelectSingleNode('//t:BootTrigger/t:Delay', $ns).InnerText
        Assert-Equal 'PT5M' $x.SelectSingleNode('//t:TimeTrigger/t:Repetition/t:Interval', $ns).InnerText
        Assert-Equal 'IgnoreNew' $x.SelectSingleNode('//t:MultipleInstancesPolicy', $ns).InnerText
        Assert-Equal 'PT0S' $x.SelectSingleNode('//t:ExecutionTimeLimit', $ns).InnerText
        Assert-Equal '999' $x.SelectSingleNode('//t:RestartOnFailure/t:Count', $ns).InnerText
        Assert-Equal 'C:\DefectYolo\trainer\.venv\Scripts\python.exe' $x.SelectSingleNode('//t:Exec/t:Command', $ns).InnerText
        Assert-Equal 'C:\DefectYolo\trainer' $x.SelectSingleNode('//t:Exec/t:WorkingDirectory', $ns).InnerText
        $arguments = $x.SelectSingleNode('//t:Exec/t:Arguments', $ns).InnerText
        Assert-Equal '-m dys_trainer serve --port 5280 --data-root "D:\Data & Models\trainer" --weights-dir C:\DefectYolo\weights --log-file "D:\Data & Models\logs\trainer.log" --require-gpu' $arguments
        $plain = @(Get-AutostartPlan -InstallDir 'C:\DefectYolo' -DataDir 'C:\ProgramData\DefectYolo') | Where-Object { $_.Kind -eq 'task' }
        Assert-True ($plain.Xml -notmatch 'require-gpu') 'no --require-gpu unless asked'
    }
    Test-Case 'the dry run prints every action and runs none of them' {
        function Invoke-Process { throw 'the dry run ran a program' }
        function Register-ScheduledTask { throw 'the dry run registered a task' }
        function Start-ScheduledTask { throw 'the dry run started a task' }
        $plan = Get-AutostartPlan -InstallDir 'C:\DefectYolo' -DataDir 'C:\ProgramData\DefectYolo' -RequireGpu
        $out = & { Invoke-AutostartPlan -Plan $plan -DryRun } 6>&1 | Out-String -Width 4096
        Assert-True ($out -match 'True') 'returns true'
        Assert-True ($out -match 'would create the inference service: sc\.exe create DefectYoloInference binPath= ') 'sc.exe create printed'
        Assert-True ($out -match "Register-ScheduledTask -TaskName 'DefectYoloTrainer' -Xml") 'task registration printed'
        Assert-True ($out -match '<UserId>S-1-5-18</UserId>') 'task XML printed'
        Assert-True ($out -match "Start-ScheduledTask -TaskName 'DefectYoloTrainer'") 'task start printed'
        Assert-True ($null -eq (Get-Service -Name 'DefectYoloInference' -ErrorAction SilentlyContinue)) 'no service exists'
    }
    Test-Case 'the scripts start with powershell -File' {
        # powershell -File passes every argument as text and leaves $PSScriptRoot empty in param() defaults
        $ps = Join-Path $PSHOME 'powershell.exe'
        $common = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File')
        $r = Invoke-Process -FilePath $ps -Arguments ($common + @((Join-Path $repo 'install\Install-DefectYolo.ps1'), '-InstallDir', (Join-Path $scratch 'p'), '-DataDir', (Join-Path $scratch 'd'), '-Sizes', 'n,x')) -TimeoutSeconds 120
        Assert-Equal 1 $r.ExitCode 'installer exit code for a bad size'
        Assert-True (($r.Output -join ' ') -match "Unknown size 'x'") 'sizes given as one text n,x are split, and the installer stops'
        Assert-True (-not (Test-Path -LiteralPath (Join-Path $scratch 'p'))) 'nothing was made'
        $r = Invoke-Process -FilePath $ps -Arguments ($common + @((Join-Path $repo 'install\Uninstall-DefectYolo.ps1'), '-InstallDir', (Join-Path $scratch 'none'), '-DataDir', (Join-Path $scratch 'none-data'), '-WhatIf')) -TimeoutSeconds 120
        Assert-Equal 0 $r.ExitCode 'uninstaller -WhatIf exit code'
        $r = Invoke-Process -FilePath $ps -Arguments ($common + @((Join-Path $repo 'install\Check-DefectYolo.ps1'), '-InstallDir', (Join-Path $scratch 'none'), '-TrainerPort', '1', '-InferencePort', '2', '-NoRecheck')) -TimeoutSeconds 120
        Assert-Equal 1 $r.ExitCode 'check exit code with nothing installed'
        Assert-True (($r.Output -join ' ') -match 'NOT READY') 'check says NOT READY'
    }
} finally {
    if (Test-Path -LiteralPath $scratch) { Remove-DirectorySafe -Path $scratch -Root $scratch -RootItself }
}

Write-Host ''
if ($script:failedTests.Count -eq 0) {
    Write-Host "All $script:passed tests passed." -ForegroundColor Green
    exit 0
}
Write-Host ("{0} passed, {1} failed:" -f $script:passed, $script:failedTests.Count) -ForegroundColor Red
$script:failedTests | ForEach-Object { Write-Host "  $_" -ForegroundColor Red }
exit 1
