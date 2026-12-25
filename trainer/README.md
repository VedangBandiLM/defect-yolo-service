# Trainer service

A local HTTP service that trains Ultralytics YOLO models on a labelled dataset folder and returns a model package: an
ONNX model, its manifest, a test report and a self-check for the inference service. It does image classification,
instance segmentation and object detection.

[../docs/CONTRACT.md](../docs/CONTRACT.md) is the reference for the dataset format, the API and the package. This file
covers installing, running and the choices the contract leaves open.

Status: work in progress, for internal research and testing.

## Install

Python 3.11, 64-bit.

```
python -m venv .venv
.venv\Scripts\activate                      (Linux: source .venv/bin/activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

For a machine without an NVIDIA GPU, use `https://download.pytorch.org/whl/cpu` instead. `requirements.lock.txt` holds
the exact version of every package as tested. For a machine without network access, build an offline bundle (below).

### Base weights

The service never downloads anything. Put the Ultralytics base weights it should offer into one folder and pass it
with `--weights-dir` or the `DYS_WEIGHTS_DIR` environment variable. The service offers, per task:

| Task | Weights |
|---|---|
| classify | `yolo26n-cls.pt`, `yolo26s-cls.pt`, `yolo26m-cls.pt`, `yolo11n-cls.pt`, `yolo11s-cls.pt` |
| segment | `yolo26n-seg.pt`, `yolo26s-seg.pt`, `yolo26m-seg.pt`, `yolo11n-seg.pt`, `yolo11s-seg.pt` |
| detect | `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo11n.pt`, `yolo11s.pt` |

`GET /v1/info` marks each one `available` when its file is in the folder. They are published by Ultralytics (for
example `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt`) under AGPL-3.0; see
[../docs/LICENSING.md](../docs/LICENSING.md).

### Check the installation

```
python -m dys_trainer doctor --weights-dir <weights>          # versions, GPU, ONNX Runtime, weights, data folder
python -m dys_trainer doctor --full --weights-dir <weights>   # also trains a tiny model for one epoch
```

A machine without a usable GPU is fine: training runs on the CPU, more slowly.

## Run

```
python -m dys_trainer serve --data-root <data> --weights-dir <weights> [--port 5180] [--host 127.0.0.1]
                            [--watchdog-minutes 20]
```

| Environment variable | Meaning |
|---|---|
| `DYS_DATA_ROOT` | default for `--data-root` (otherwise `./data`) |
| `DYS_WEIGHTS_DIR` | default for `--weights-dir` (otherwise `<data root>/weights`) |
| `DYS_DATALOADER_WORKERS` | data loader processes per job (default 2) |
| `DYS_HTTP_LOG` | `1` logs every HTTP request |

Jobs live in `<data root>/jobs/<id>/` with `request.json`, `state.json`, `progress.jsonl`, `log.txt`, `work/` (deleted
when the job ends) and `package.zip`.

### A job, step by step

1. **checking**: reads `dataset.json`, checks its SHA-256 against the request, the SHA-256 of every file, the classes,
   the items and the masks, and computes the split (`file-hash-1` or `given`). Every error names the item or field.
2. Builds the training set from the train and val items, cut into tiles exactly as the inference engine cuts them
   (native scale, overlapping tiles, nothing cut off or resized unless an image is larger than `maxTiles` allows).
   Segment labels are polygons traced from the masks per class (connected components, 8-connected); detect labels
   are the boxes of the same components, per tile. Test items are never trained on.
3. **training**: Ultralytics trains on the device chosen (below), with a progress line every few batches.
4. **exporting**: ONNX with dynamic axes, simplified, float32, on the CPU.
5. **evaluating**: runs the exported ONNX model, not the PyTorch weights, on every test item through a Python copy of
   the inference engine's pipeline (`dys_trainer/engine.py`), and writes `report.json` and `check.json`.
6. **done**: `package.zip` holds `manifest.json`, `model.onnx`, `report.json`, `check.json` and `check/<id>.<ext>`.

### Settings

| Setting | Values | Default |
|---|---|---|
| `trainingMode` | `quick`, `head`, `full` | `quick` |
| `epochs` | 1 to 300 | 40 |
| `patience` | 0 to 300 (0 = no early stop) | 15 |
| `batch` | 1 to 256 | 32 |
| `tileSize` | 160, 224, 256, 320, 416, 512, 640 | 320 |
| `seed` | 0 to 2147483647 | 0 |
| `device` | `auto`, `cpu`, `"0"` to `"7"` | `auto` |
| `cpuFallback` | true, false | true |
| `augment` | `fliplr`, `flipud`, `hsv_v`, each 0 to 1 | 0.5, 0.5, 0.2 |
| `watchdogMinutes` | 1 to 1440 | the service's `--watchdog-minutes` |

- **trainingMode**: `quick` freezes the first 8 layers for classification and the backbone for segment and detect
  (11 layers for YOLO26 and YOLO11); `head` freezes every layer but the last; `full` freezes nothing.
- **device**: the GPU check is the proof of concept's: CUDA available, kernels built for the GPU's architecture, and
  a small test operation. When the GPU fails it, the job runs on the CPU and records why, unless `cpuFallback` is
  false (then the job fails).
- **augment**: classification uses only flips and brightness (no scaling, erasing or colour changes, because the
  defect's size matters). Segment and detect add the Ultralytics defaults the proof of concept used (light scaling and
  translation, mosaic).

### Cancel, pause and the watchdog

- `POST /v1/jobs/{id}/cancel` stops a running job after the current batch; a queued job is cancelled at once.
- `PUT /v1/inspecting {"inspecting": true, "ttlSeconds": 10}` pauses training between batches while the lease is live,
  so a client can keep the machine free while it inspects. Renew it every few seconds; it ends by itself. The job shows
  `paused: true` and `pauseReason: "inspecting"`. `GET /v1/inspecting` shows the lease.
- A worker that writes no progress for `watchdogMinutes` is stopped with its child processes, and the job fails with
  "no progress". The watchdog waits while the lease is live.
- Workers run at below-normal priority. When the service starts, jobs it finds unfinished fail with "service
  restarted".

### Example

```
curl http://127.0.0.1:5180/v1/info
curl -X POST http://127.0.0.1:5180/v1/jobs -H "Content-Type: application/json" -d @job.json
curl http://127.0.0.1:5180/v1/jobs/<id>
curl -o package.zip http://127.0.0.1:5180/v1/jobs/<id>/package
```

`python -m dys_trainer samples <folder>` writes a small synthetic dataset (grey fabric with dots and lines, with masks)
to try the service with; it prints the dataset's SHA-256 for the request.

## Details the contract leaves open

- `GET /v1/jobs` answers `{"jobs": [...]}`.
- `POST /v1/jobs` with base weights that are not in the weights folder answers `400` with code `weights_missing`,
  instead of queuing a job that can only fail. A dataset folder without `dataset.json` answers `400`
  (`dataset_missing`), a `dataset.sha256` that does not match answers `400` (`dataset_changed`).
- Jobs still queued when the service stops are also marked failed with "service restarted".
- `check.json` status is `ok`, `uncertain` or `nothing_found` (segment and detect found no region); items also carry
  `margin` and `tiles`, and regions carry `classIndex` and `areaPixels`.
- `report.json` adds `skipped` (`noMask`, `classificationOnly`), per-class counts and Wilson intervals, `nothingFound`,
  `errors`, and for segment and detect a `(none)` row and column in the confusion matrix for images where nothing was
  found.
- Mask pixels of 255 are left out of every region; Ultralytics has no ignore label, so they count as background in
  training.
- In segment and detect, a mask value that belongs to a `classificationOnly` class is an error, because the class is
  not in the model.
- A dataset without val items trains with the train tiles as val; the report warns about it.
- The test images in `check/` are the original bytes. The inference service must decode them as the trainer did
  (OpenCV); for JPEG this is the one place two decoders could differ.
- The manifest has no `sourceWeights`: the package holds no PyTorch weights.

## Tests

Standard library `unittest`, from this folder:

```
python -m unittest discover -s tests -t .
```

- The end-to-end tests train real models through the HTTP API on the CPU. They need base weights:
  `DYS_TEST_WEIGHTS=<weights folder>` runs classify; adding `DYS_E2E_ALL=1` also runs segment and detect.
- `DYS_TEST_TMP=<folder>` puts the tests' temporary files there.

## Offline bundle

```
python tools/build_bundle.py --out <folder> [--commit HEAD] [--wheelhouse <folder of .whl files>]
```

Builds one zip from a git commit (never from the working folder; it refuses uncommitted changes), byte for byte the
same each time. It holds the trainer, the contract, the licences, `bundle.json` (commit and the SHA-256 of every
file), `requirements.lock.txt`, `INSTALL.md` and `notices.json`, with `<zip>.sha256` beside it. With `--wheelhouse` it
also carries those wheels and their licence files, for installing without network; it downloads nothing. It refuses to
build when a file contains the user name, the home folder path or a `--forbid` word.

## Licence

AGPL-3.0, like Ultralytics YOLO, which it uses. See [../LICENSE](../LICENSE) and [../NOTICE.md](../NOTICE.md).
