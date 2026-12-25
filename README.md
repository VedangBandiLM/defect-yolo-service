# defect-yolo-service

Two small local services for training and running Ultralytics YOLO models on images of surface defects:

- **trainer** (Python): reads a labelled dataset folder and trains classification, segmentation or detection. It
  returns a model package with an ONNX model, its manifest, a test report and a self-check.
- **inference** (.NET): imports packages, checks each one by re-running its test images, keeps versions with one
  active per model, and answers predictions over HTTP.

A client application sends a dataset, gets the package back, and asks the inference service for predictions. Both
services listen on localhost only. [docs/CONTRACT.md](docs/CONTRACT.md) holds the API, the dataset format and the
package format.

Status: work in progress, for internal research and testing. Nothing here has been shown to be fit for production
use.

## Installing on a Windows PC

[docs/INSTALL-WINDOWS.md](docs/INSTALL-WINDOWS.md) explains how to set up a training PC, online or from an offline
bundle: `install\Install-DefectYolo.ps1` picks the PyTorch build for the GPU, installs both services and starts them
with Windows, and `install\Check-DefectYolo.ps1` tells whether the PC is ready, for example before a demo.

## Layout

```
docs/       CONTRACT.md (the formats and APIs), INSTALL-WINDOWS.md, LICENSING.md
install/    the Windows installer, readiness check and uninstaller (PowerShell)
spec/       shared test vectors (golden files) both sides test against
trainer/    the trainer service (Python)
inference/  the inference service and engine (.NET)
```

## Licence

AGPL-3.0, see [LICENSE](LICENSE) and [docs/LICENSING.md](docs/LICENSING.md). The trainer uses Ultralytics YOLO, which
is AGPL-3.0. Third-party parts and their licences are listed in [NOTICE.md](NOTICE.md).
