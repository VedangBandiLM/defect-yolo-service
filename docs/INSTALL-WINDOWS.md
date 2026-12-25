# Installing defect-yolo-service on a Windows PC

This guide is for the person who sets up a training PC at a site. The installer puts both services on the PC, picks
the PyTorch build that fits its GPU, proves with a short training run that the GPU really trains, and makes both
services start with Windows. Afterwards `Check-DefectYolo.ps1` tells you at any time whether the PC is ready.

## What the PC needs

- Windows 10 or 11, 64-bit, and an account with administrator rights.
- Free disk space: about 15 GB on the drive of the program folder for a GPU build of PyTorch (5 GB for the CPU build),
  and at least 5 GB on the drive of the data folder.
- For GPU training: an NVIDIA GPU with its driver installed (see the table below). Without one, training runs on the
  CPU, many times slower.
- Ports 5180 (trainer) and 5181 (inference) free on the PC. Other ports can be chosen.
- For the online installation: internet access to `www.python.org` (only if Python 3.11 is missing),
  `download.pytorch.org`, `pypi.org`, `files.pythonhosted.org` and `github.com` (base weights). Without internet,
  use an offline bundle.
- Python 3.11 (64-bit) is installed for all users by the installer when it is missing.

## Which GPU gets which build

The installer reads the GPU's *compute capability* and the driver version with `nvidia-smi` and chooses for you. To
see them yourself:

```
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
```

| Compute capability | Typical GPUs | PyTorch build | Windows driver | Status |
|---|---|---|---|---|
| below 5.0 | very old (Kepler) | none: the CPU build is installed, or the installer stops with `-RequireGpu` | | PyTorch 2.6 has no kernels for them |
| 5.0 to 9.x | GTX 900 to RTX 40 series, Quadro, RTX A series, T series, RTX Ada | `cu124`: torch 2.6.0+cu124 | 551.61 or newer; at least 525 | tested |
| 10.0 and higher | Blackwell: RTX 50 series, RTX PRO Blackwell | `cu128`: torch 2.7.1+cu128 | 570.65 or newer; at least 525 | **not yet tested on a GPU** |
| no NVIDIA GPU | | `cpu`: torch 2.6.0+cpu | none | tested |

The driver numbers come from NVIDIA's CUDA Toolkit release notes, section 2.2 "CUDA Driver"
(<https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>, read on 2026-12-25, release notes of CUDA
13.5 Update 1):

- Table 4, "Corresponding Driver Versions": CUDA 12.4 GA needs Windows driver 551.61 or newer, CUDA 12.8 GA needs
  570.65 or newer.
- Table 3, "Minimum Required Driver Version for CUDA Minor Version Compatibility": CUDA 12.x runs on driver 525 or
  newer.

So a driver below 525 stops the installation ("update the driver"). A driver between 525 and the toolkit's number
is a warning: PyTorch usually runs through CUDA minor version compatibility, and the installer's training test on the
GPU decides. Updating the driver is the safe choice.

The `cu128` build follows PyTorch's own wheels for CUDA 12.8 (`https://download.pytorch.org/whl/cu128`). Its package
versions are pinned and agree with what the packages declare, but nobody has trained with it yet. If you install it,
the doctor's training test (step 9) is the first real test; please report the result.

## Online installation

1. **Get the files.** Either an offline bundle zip (it works online too) or a copy of the repository. If you
   downloaded a zip, check it: `Get-FileHash <zip>` must print the number in the `.sha256` file beside it.
2. **Extract** it to a folder of its own, for example `C:\DefectYolo-setup`. Not into `C:\DefectYolo`, which the
   installer fills.
3. **Open Windows PowerShell as administrator**: Start menu, type `PowerShell`, right-click *Windows PowerShell*,
   *Run as administrator*.
4. **Run the installer** (`-RequireGpu` for a PC that must train on its GPU, which is the normal case):

   ```
   cd C:\DefectYolo-setup\defect-yolo-service-1.0.0
   powershell -NoProfile -ExecutionPolicy Bypass -File .\install\Install-DefectYolo.ps1 -RequireGpu
   ```

   `-ExecutionPolicy Bypass` lets this one run start the scripts even when Windows blocks downloaded scripts.
5. **Wait.** Each step prints one line: `[ OK ]`, `[WARN]` or `[FAIL]`, with a sentence that says what to do. The
   GPU build of PyTorch is about 2.5 GB, so the whole run takes 10 to 30 minutes, depending on the network. The
   installer ends with `READY` (exit code 0) or `NOT READY` (exit code 1). The full log is in
   `C:\ProgramData\DefectYolo\logs\install-<date>-<time>.log`.
6. **Check** that both services came up after a reboot too:

   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File C:\DefectYolo\install\Check-DefectYolo.ps1
   ```

### Installer options

| Option | Meaning | Default |
|---|---|---|
| `-RequireGpu` | Stop before installing anything when there is no usable NVIDIA GPU, fail when the GPU training test fails, and run the trainer with `--require-gpu`, so it never trains on the CPU | off |
| `-Torch auto\|cu124\|cu128\|cpu` | The PyTorch build; `auto` chooses from the table above | `auto` |
| `-Sizes n,s,m` | Base model sizes to install (nano, small, medium) | `n,s` |
| `-InstallDir` | Program folder | `C:\DefectYolo` |
| `-DataDir` | Jobs, models and logs | `C:\ProgramData\DefectYolo` |
| `-TrainerPort`, `-InferencePort` | Ports on 127.0.0.1 | 5180, 5181 |
| `-Offline` | Take wheels, weights and the Python installer only from the bundle | off |
| `-PythonInstaller <file>` | A `python-3.11.x-amd64.exe` to use when Python 3.11 is missing | |
| `-NoAutostart` | Register nothing; the final check starts both services briefly and stops them | off |
| `-AutostartDryRun` | Print the exact `sc.exe` and `Register-ScheduledTask` actions instead of running them | off |
| `-Source` | The extracted bundle or repository | the folder above `install\` |

## Offline installation

For a PC without internet. Build the bundle on any computer with internet, git, Python 3.11 and the .NET 10 SDK:

1. Get the repository and the base weights:

   ```
   git clone <the repository's URL> defect-yolo-service
   cd defect-yolo-service
   mkdir weights-download
   foreach ($n in 'yolo26n-cls.pt','yolo26n-seg.pt','yolo26n.pt','yolo26s-cls.pt','yolo26s-seg.pt','yolo26s.pt') {
       Invoke-WebRequest "https://github.com/ultralytics/assets/releases/download/v8.4.0/$n" -OutFile "weights-download\$n" -UseBasicParsing }
   Invoke-WebRequest https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe -OutFile python-3.11.9-amd64.exe -UseBasicParsing
   ```

2. Build the bundle for the GPU of the site PC (`cu124` for compute capability below 10.0, `cu128` from 10.0,
   `cpu` without a GPU; repeat `--wheelhouse` to carry more than one):

   ```
   python trainer/tools/build_bundle.py --out dist --wheelhouse cu124 --weights weights-download --python-installer python-3.11.9-amd64.exe
   ```

   It takes the files from the last commit, builds the inference service, downloads the wheels of that build
   (about 2.5 GB for a GPU build; nothing is installed), checks every weight file and the Python installer against
   the SHA-256 pinned in `install\DefectYolo.Common.ps1`, and writes the zip and its `.sha256` into `dist\`.
3. Copy the zip and the `.sha256` file to the site PC, check the zip with `Get-FileHash`, and extract it.
4. Run the installer with `-Offline`, as administrator:

   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File .\install\Install-DefectYolo.ps1 -Offline -RequireGpu
   ```

   With `-Offline` the installer stops with a clear message if the bundle lacks something (for example, wheels for
   the build this GPU needs) instead of trying the network.

## What "ready" means

The trainer is **ready** when it accepts jobs. It checks this itself when it starts, before every job, and when asked
(`POST /v1/health/check`). Ready means all of these hold:

- the Python packages are installed with exactly the pinned versions of the PyTorch build that is recorded;
- PyTorch and ONNX Runtime import;
- with `-RequireGpu`: PyTorch can use the GPU. The check creates a tensor on the GPU and multiplies a matrix there, so
  a driver that is too old or a build without kernels for this GPU shows as *not usable*, with the reason;
- there are base weights in the weights folder;
- the data folder is writable and has at least 5 GB free.

The inference service is ready when it answers. Neither service trains or predicts on the GPU without passing these
checks: a trainer started with `--require-gpu` refuses jobs while the GPU is not usable, and fails a job rather than
train it on the CPU.

### Reading Check-DefectYolo

```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\DefectYolo\install\Check-DefectYolo.ps1
```

It needs no administrator rights and prints sections:

- **Installation**: from `C:\DefectYolo\install.json`: versions, the PyTorch build, the GPU and driver at install
  time.
- **GPU (nvidia-smi)**: the GPU now, the driver against the build's minimum, the GPU memory in use and the programs
  using the GPU.
- **Start with Windows**: whether the service `DefectYoloInference` and the task `DefectYoloTrainer` are running.
- **Inference service** and **Trainer service**: their health. When the trainer is not ready and idle, the check
  first asks it to check again, so the answer is fresh.

It ends with `READY` (exit code 0) or `NOT READY` and the problems (exit code 1). Each `[FAIL]` line carries the
trainer's problem code (`gpu_required`, `packages`, `torch`, `onnxruntime`, `weights_missing`, `data_root`) and a
sentence saying what is wrong.

**Before a demo**, add `-Demo`: a usable GPU is then required even if the trainer was installed without
`-RequireGpu`, and other programs on the GPU are reported as warnings. It ends with `READY FOR THE DEMO`.

## Troubleshooting

| What you see | What it means | What to do |
|---|---|---|
| `GPU is lost` (nvidia-smi, the installer or the check) | The driver lost contact with the GPU | Reboot the PC. If it happens again, check the GPU's power and seating, and update the driver |
| `driver ... is too old` | The driver is below 525, or older than the build's toolkit (warning) | Install the current driver for the GPU from nvidia.com, reboot, run the installer again |
| `no kernel image is available for execution on the device`, or `has no kernels for ... (sm_120)` | The PyTorch build does not fit the GPU, usually a new GPU with the `cu124` build | Run the installer again with `-Torch auto` (or `-Torch cu128` for compute capability 10.0 and up) |
| `nvidia-smi is not installed` / `No devices were found` | No NVIDIA driver, or the GPU is disabled or not seen | Install the driver; check Device Manager; reboot |
| `Port 5180 is already used by ...` | Another program listens on the port | Stop that program, or install with `-TrainerPort` / `-InferencePort`; the client must then use the new port |
| The inference service does not start | | `sc.exe query DefectYoloInference`; Event Viewer, *Windows Logs*, *Application*; or start it by hand to see the error: `C:\DefectYolo\inference\DefectYolo.Inference.exe --port 5181 --data-root C:\ProgramData\DefectYolo\inference` |
| The trainer does not answer | | Task Scheduler, task `DefectYoloTrainer`, *Last Run Result* and *History*; the log `C:\ProgramData\DefectYolo\logs\trainer.log`; or start it by hand: `C:\DefectYolo\trainer\.venv\Scripts\python.exe -m dys_trainer serve --data-root C:\ProgramData\DefectYolo\trainer --weights-dir C:\DefectYolo\weights` from `C:\DefectYolo\trainer` |
| The doctor passed, but the running trainer says the GPU is not usable | The task runs as SYSTEM; on some PCs that account may not get the GPU | Not seen yet. Try: Task Scheduler, `DefectYoloTrainer`, *Properties*, *Change User or Group*, the operator's account, *Run whether user is logged on or not* |
| `pip could not install PyTorch` | Network, proxy or disk space | Behind a proxy, set it for pip in the same window before running the installer: `$env:HTTPS_PROXY = 'http://proxy:8080'` (the weights and Python downloads use the Windows proxy settings); or use an offline bundle |
| `GPU ran out of memory` in the training test | Another program holds the GPU's memory | Close it and run the installer again |

The installer's log (`C:\ProgramData\DefectYolo\logs\install-*.log`) holds every command and its full output.

## Security

- Both services listen on `127.0.0.1` only and have **no authentication**: any program on this PC can use them, and
  no other computer can reach them. Do not change the inference service's `Bind` setting or the trainer's `--host`.
- With autostart, the installer lets only administrators and SYSTEM write to the program and data folders; other
  users can read them. The trainer runs as SYSTEM, so nobody else may change what it runs.

## Update

Run the newer bundle's installer the same way. It stops both services, replaces the code, the inference service and
any package whose pinned version changed, keeps the virtual environment, the weights and all data (jobs, models,
logs), registers the services again and checks them. Changing the PyTorch build (for example after a GPU swap) is the
same: run the installer again; `-Torch auto` picks the new build.

## Uninstall

As administrator:

```
powershell -NoProfile -ExecutionPolicy Bypass -File C:\DefectYolo\install\Uninstall-DefectYolo.ps1               # service and task only
powershell -NoProfile -ExecutionPolicy Bypass -File C:\DefectYolo\install\Uninstall-DefectYolo.ps1 -RemoveFiles  # also C:\DefectYolo
powershell -NoProfile -ExecutionPolicy Bypass -File C:\DefectYolo\install\Uninstall-DefectYolo.ps1 -RemoveFiles -RemoveData
```

The data folder (trained models and jobs) is kept unless you add `-RemoveData`. A folder is deleted only when it holds
the marker file the installer wrote, after you confirm; `-WhatIf` shows what would happen. Python 3.11 stays
installed.

## Reference: what the installer does

1. Checks for administrator rights (needed to register the service and the task).
2. Checks Windows 10 or 11, 64-bit, and the free disk space.
3. Reads the GPU with `nvidia-smi`, chooses the PyTorch build and checks the driver. With `-RequireGpu` and no usable
   NVIDIA GPU it stops here, before installing anything. A GPU that is present but lost or without driver contact
   always stops the installation: it never falls back to the CPU build by itself.
4. Finds Python 3.11 (64-bit) with `py -3.11` or the registry, or installs it silently for all users from
   `-PythonInstaller`, the bundle's `python\` folder or python.org (pinned version 3.11.9, pinned SHA-256, signature
   checked).
5. Makes the virtual environment `C:\DefectYolo\trainer\.venv`, updates its pip to the pinned version, and installs
   torch and torchvision from the PyTorch index of the build (or the bundle's wheels), then the rest of that build's
   lock (`trainer\requirements\<build>.txt`).
6. Copies the trainer to `C:\DefectYolo\trainer` and records the build in `trainer\torch-variant.txt`, so the doctor
   and the service check against the right lock. Copies these scripts to `C:\DefectYolo\install`.
7. Puts the base weights in `C:\DefectYolo\weights`, from the bundle or from the Ultralytics release, each checked
   against its pinned SHA-256.
8. Installs the inference service in `C:\DefectYolo\inference`: the bundle's self-contained build, or one built with
   `dotnet publish` from a repository checkout.
9. Runs `python -m dys_trainer doctor --full`: every readiness check plus a one-epoch training run, on GPU 0 for a GPU
   build. A failure is `[FAIL]` with `-RequireGpu` and `[WARN]` without.
10. Registers autostart:
    - the inference service as the Windows service `DefectYoloInference`: delayed automatic start, restart after 10,
      30 and 60 seconds on failure, with `--port` and `--data-root C:\ProgramData\DefectYolo\inference`;
    - the trainer as the scheduled task `DefectYoloTrainer`: runs as SYSTEM one minute after startup, with no time
      limit, at normal priority, with
      `serve --port 5180 --data-root C:\ProgramData\DefectYolo\trainer --weights-dir C:\DefectYolo\weights`
      (plus `--require-gpu` when asked), logging to `C:\ProgramData\DefectYolo\logs\trainer.log`.

    Then it starts both.
11. Asks both services for their health, prints whether they are ready, the GPU and the addresses, writes
    `C:\DefectYolo\install.json` and exits 0 only when everything is ready.

**Why a scheduled task for the trainer?** The trainer is a Python program, and Windows can only run programs written
as services as services; Python would need a wrapper (pywin32 or a tool such as NSSM), which is one more thing to
install and update. A scheduled task needs none: Task Scheduler starts it as SYSTEM at boot, retries a start that
fails, and the same task also runs every five minutes as a watchdog. When the trainer is running, those extra starts
do nothing (the task allows one instance), and when it has stopped, the next one starts it again within five minutes.

Folders:

```
C:\DefectYolo\                     program folder (-InstallDir)
  install.json                     what was installed, for Check-DefectYolo
  install\                         Check-, Uninstall- and Install-DefectYolo.ps1
  trainer\  .venv\  dys_trainer\  requirements\  torch-variant.txt
  weights\                         the base .pt weights
  inference\                       DefectYolo.Inference.exe and its runtime
C:\ProgramData\DefectYolo\         data folder (-DataDir)
  trainer\                         the trainer's jobs
  inference\                       the model registry
  logs\                            install-*.log, doctor-*.json, trainer.log
```

## Test status

Tested on one PC: Windows 11, an NVIDIA T550 Laptop GPU (compute capability 7.5, driver 621.40), PowerShell 5.1, not
as administrator, so always with `-NoAutostart` or `-AutostartDryRun`:

- `-Torch auto -RequireGpu -Sizes n,s` from a repository checkout: it chose `cu124`, installed it from the PyTorch
  index, downloaded and checked the weights, built the inference service with `dotnet publish`, passed the doctor's
  training run on the GPU, and the final check found both services ready with the GPU required. About 21 minutes,
  most of it the download. Run again into the same folders, it updated them in place in under a minute.
- `-Torch cpu -Offline -Sizes n` from an offline bundle with the `cpu` wheels: ready in about 3.5 minutes, and again
  in place.
- With the trainer started with `--require-gpu`: a job asking for the CPU was refused (`400 gpu_required`), a job
  trained on `cuda:0`, and the inference service imported and verified its package. `Check-DefectYolo -Demo` printed
  `READY FOR THE DEMO`.
- The GPU detection, with sample `nvidia-smi` outputs: compute capability 8.6 and 12.0, "GPU is lost", "No devices
  were found" and a missing `nvidia-smi`.
- `Uninstall-DefectYolo -RemoveFiles -RemoveData` on a test installation, with `-WhatIf` and for real.

Not tested yet:

- registering the service and the task for real (only the printed plan), and the trainer running as SYSTEM on the GPU;
- the silent installation of Python, and installing as administrator;
- an offline bundle with GPU wheels;
- the `cu128` build, on any GPU.
