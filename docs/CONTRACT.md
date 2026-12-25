# Contract, version 1

This file is the contract between a client application, the **trainer service** and the **inference service**.
Both services and their tests follow it, and so does any client. Change it only on purpose: a field that changes
meaning needs a new `protocol` number. Adding an optional field does not.

- The **trainer service** (Python, `trainer/`) reads a dataset folder and trains an Ultralytics YOLO model for
  classification, segmentation or detection. It returns a model package: an ONNX model, its manifest, a report and the
  material for a check.
- The **inference service** (.NET, `inference/`) imports packages. It checks each one by re-running the package's test
  images, keeps several versions of each model, makes one version active, and answers predictions.

General rules:

- Both services listen on `127.0.0.1` by default: the trainer on port **5180**, inference on port **5181**. Both
  ports can be changed.
- JSON is UTF-8 without BOM and uses camelCase. Times are UTC ISO 8601 with `Z`, for example `2026-12-25T10:15:00Z`.
- A reader ignores fields it does not know.
- An error answer carries an HTTP status and `{ "error": "<message>", "code": "<code>" }`. The message names the field
  or file at fault.

## 1. Dataset version (client to trainer)

The client freezes a dataset version as a folder, and the trainer only reads it:

```
<dataset>\
  dataset.json
  images\<file>          the original image bytes: PNG, JPEG or BMP, 8-bit grey or colour (the trainer converts to grey)
  masks\<file>.png       optional, for segment and detect: 8-bit, the image's size,
                         0 = background, k = class index + 1, 255 = ignore
```

`dataset.json`:

```json
{
  "format": "dys-dataset-1",
  "name": "line3-coating",
  "version": 8,
  "createdUtc": "2026-12-24T05:25:00Z",
  "classes": [
    { "index": 0, "name": "Hole" },
    { "index": 1, "name": "Stain", "classificationOnly": true }
  ],
  "split": { "rule": "file-hash-1", "testPercent": 20, "valPercent": 10, "minImagesToTest": 10 },
  "items": [
    { "id": "0001", "file": "images/0001.png", "name": "roll12_0042.png", "sha256": "9f2c...",
      "class": "Hole", "split": "train", "group": "roll12", "mask": "masks/0001.png" }
  ]
}
```

Rules:

- **classes.** Indexes run from 0 to K-1 with no gaps, and names are unique. The model's class order is the index
  order. A class marked `classificationOnly` trains classification only; segment and detect jobs skip its items.
- **items.**
  - `id` is unique.
  - `file` is a relative path inside the folder.
  - `sha256` is the lower-case hex SHA-256 of the file's bytes. The trainer checks every file before training, and a
    mismatch fails the job.
  - `name` is the original file name; the split rule orders files by it.
  - `class` is a class name.
  - `group`, `mask` and `split` are optional.
  - The same bytes may appear in two classes. Each copy counts, and the report lists such pairs under `warnings`.
- **split.**
  - `rule: "given"`: every item carries `split`, one of `train`, `val` or `test`.
  - `rule: "file-hash-1"`: the trainer computes the split with the rule below. Items that already carry `split` are
    checked against it, and any disagreement fails the job with the list of items.
- **file-hash-1.** Each class is split on its own.
  - Its items are sorted by `name`, ordinal over UTF-16 code units, then by `id`.
  - Each item gets a bucket: `bucket = (little-endian uint32 of the first 4 bytes of sha256) % 10000 / 100`, from
    0.00 to 99.99.
  - A class with fewer than `max(2, minImagesToTest)` items goes entirely to train.
  - Otherwise, a bucket below `testPercent` means test, below `testPercent + valPercent` means val, and the rest
    means train.
  - If no item landed in test (and `testPercent > 0`), the train item with the lowest bucket moves to test; if there
    is none, the val item with the lowest bucket moves.
  - If no item is left in train, the item with the highest bucket moves to train.
  - Ties go to the earlier item.
  - `spec/golden/split-golden.json` holds the test vectors.
- **Segment and detect** use only items that have a mask. The report counts the items skipped.
- A class with no train item fails the job. The message names the classes.

## 2. Trainer API (port 5180)

| Method and path | Purpose |
|---|---|
| `GET /v1/info` | Service, protocol, package versions, tasks, base models, allowed settings, device check |
| `GET /v1/health` | Liveness, queue and readiness: see *Readiness* below |
| `POST /v1/health/check` | Runs the readiness checks again now and answers like `GET /v1/health` |
| `POST /v1/jobs` | Starts a job; `202 { "id", "state": "queued" }`, or `400` naming the bad field |
| `GET /v1/jobs` | All jobs, newest first: `id`, `model`, `task`, `state`, `createdUtc` |
| `GET /v1/jobs/{id}` | State, progress, epoch history, device, error, log tail |
| `POST /v1/jobs/{id}/cancel` | `202`; the worker stops after the current batch |
| `GET /v1/jobs/{id}/report` | `report.json`; `409` until the job is done |
| `GET /v1/jobs/{id}/package` | The package zip; `409` until the job is done |
| `DELETE /v1/jobs/{id}` | Removes the job's files; `409` while it runs |
| `PUT /v1/inspecting` | `{ "inspecting": true, "ttlSeconds": 10 }`: training pauses between batches while this lease is live |

`GET /v1/info`:

```json
{
  "service": "defect-yolo-trainer", "version": "1.0.0", "protocol": 1,
  "packages": { "python": "3.11.0", "ultralytics": "8.4.251", "torch": "2.6.0+cu124", "onnxruntime": "1.24.4" },
  "tasks": ["classify", "segment", "detect"],
  "baseModels": {
    "classify": [ { "name": "yolo26n-cls.pt", "size": "n", "description": "Nano: the fastest; the first choice for live inspection.", "available": true } ],
    "segment": [], "detect": []
  },
  "settings": {
    "trainingMode": { "allowed": ["quick", "head", "full"], "default": "quick" },
    "epochs": { "min": 1, "max": 300, "default": 40 },
    "patience": { "min": 0, "max": 300, "default": 15 },
    "batch": { "min": 1, "max": 256, "default": 32 },
    "tileSize": { "allowed": [160, 224, 256, 320, 416, 512, 640], "default": 320 },
    "seed": { "default": 0 },
    "augment": { "fliplr": 0.5, "flipud": 0.5, "hsv_v": 0.2 }
  },
  "device": { "cudaAvailable": false, "usable": false, "reason": "torch.cuda.is_available() is False", "gpu": null }
}
```

`available` means the base weights are on disk. A job with weights that are missing fails, because the service never
downloads anything while a job runs.

`POST /v1/jobs`:

```json
{
  "model": "line3-coating",
  "task": "classify",
  "baseModel": "yolo26n-cls.pt",
  "settings": {
    "trainingMode": "quick", "epochs": 40, "patience": 15, "batch": 32, "tileSize": 320, "seed": 0,
    "device": "auto", "cpuFallback": true,
    "augment": { "fliplr": 0.5, "flipud": 0.5, "hsv_v": 0.2 }
  },
  "dataset": { "path": "C:/data/datasets/line3-coating/v8", "sha256": "<SHA-256 of the dataset.json bytes>" },
  "requestedBy": "admin@PC1"
}
```

- **device.**
  - `auto`: the GPU when it passes the check (kernels for its architecture and a small test operation), otherwise the
    CPU.
  - `cpu`: always the CPU.
  - `"0"`: GPU 0. If it fails the check, the job runs on the CPU, unless `cpuFallback` is false, in which case the job
    fails.
  - Either way, the job records the device it used and why.
- **trainingMode.**
  - `quick` freezes the first layers: 8 for classification, as tested in the proof of concept.
  - `head` freezes everything except the head.
  - `full` freezes nothing.
  - The report records the number of frozen layers.
- **model** is the client's model name, `[A-Za-z0-9._ -]{1,64}`.

`GET /v1/jobs/{id}`:

```json
{
  "id": "20261225-101500-1a2b", "model": "line3-coating", "task": "classify", "baseModel": "yolo26n-cls.pt",
  "state": "training", "epoch": 12, "epochs": 40, "progress": 0.31,
  "device": "cpu", "deviceRequested": "auto", "deviceFallback": "torch.cuda.is_available() is False",
  "paused": false, "pauseReason": null,
  "history": [ { "epoch": 1, "trainLoss": 1.92, "valLoss": 1.71, "metrics": { "accuracy_top1": 0.71 }, "lr": 0.0009, "seconds": 25.7 } ],
  "createdUtc": "...", "startedUtc": "...", "finishedUtc": null, "error": null, "logTail": ["..."]
}
```

- **States:** `queued`, `checking` (dataset files and settings), `training`, `exporting`, `evaluating`, `done`,
  `failed`, `cancelled`. A failed or cancelled job has no package.
- **Jobs and workers:**
  - Jobs run one at a time, first in, first out.
  - Each job runs in its own worker process at below-normal priority.
  - A watchdog stops a worker that writes no progress for `watchdogMinutes` (default 20), and the job fails with
    "no progress".
  - When the service starts, jobs it finds running are marked failed with "service restarted". Version 1 does not
    resume them.
- **Job folder:** `<dataRoot>\jobs\<id>\` holds `request.json`, `state.json`, `progress.jsonl`, `log.txt`, `work\`
  (deleted when the job ends) and `package.zip`.


### Readiness

A machine that will train must be ready before the first job: the right packages, a usable GPU where one is
expected, the base weights and a writable data root. The service checks this itself.

- **When:** at start (in the background; the service answers at once), after `POST /v1/health/check`, and again
  before each job starts.
- **`GET /v1/health`:**

```json
{
  "ok": true, "busy": false, "queued": 0,
  "ready": false, "checking": false, "checkedUtc": "2026-12-26T08:00:00Z",
  "requireGpu": true,
  "gpu": { "usable": false, "name": "NVIDIA RTX A2000 12GB", "capability": "8.6", "driver": "553.24",
           "torchCuda": "12.4", "reason": "torch.cuda.is_available() is False" },
  "problems": [ { "code": "gpu_required", "message": "A GPU is required here, but PyTorch cannot use it: ..." } ],
  "warnings": [ { "code": "weights_partial", "message": "yolo26s-cls.pt is not in the weights folder." } ]
}
```

  - `ok` means the process answers. `ready` means jobs are accepted.
  - While the first check runs, `checking` is true and `ready` false.
  - Problem codes:
    - `checking`;
    - `packages`: a pinned package is missing or has another version;
    - `torch` or `onnxruntime`: the package does not import;
    - `weights_missing`: no base weights at all;
    - `data_root`: not writable, or less than 5 GB free;
    - `gpu_required`: see below.
  - A warning never blocks; for example, some base models are missing, or there is no usable GPU when none is
    required.
- **`POST /v1/jobs` while not ready:** `503 { "error", "code": "not_ready", "problems": [...] }`, and nothing is
  queued.
- **requireGpu.** It is set by the service option `--require-gpu` or by `DYS_REQUIRE_GPU=1`, for a machine bought to
  train on its GPU.
  - Without a usable GPU the service is not ready.
  - Jobs never fall back to the CPU: `device` `auto` means the GPU, and `cpu` is refused with `400`.
- **GPU check.** The service creates a CUDA tensor and runs a small matrix product on it. A driver that is present
  but too old, or a GPU too new for the installed PyTorch build, therefore shows as not usable, with the reason.

## 3. Model package (trainer to client to inference)

The package is one zip file with these files at its root:

```
manifest.json      the model's manifest (below)
model.onnx
report.json        the scores on the test images, from the ONNX model
check.json         the trainer's answer for every test image, for the inference service's check
check\<id>.<ext>   copies of those test images
```

**manifest.json** keeps the proof of concept's manifest, schema 1, field for field.

- Top level: `schemaVersion`, `name`, `task`, `purpose` (`"trained"`), `architecture`, `classNames`, `model`,
  `preprocess`, `decision`, `dataset`, `training`, `packages`, `createdUtc`, `notes`.
- `model`: `file`, `sha256`, `sizeBytes`, `opset`, `inputs`, `outputs`, `outputIsProbability`, `segFormat`,
  `maskChannels`, `detFormat`.
- `preprocess`: `version`, `mode`, `tileSize`, `overlap`, `maxTiles`, `padMode`, `padValue`, `resize`, `channels`,
  `divisor`, `mean`, `std`, `tileAggregation`.
- `decision`: `minConfidence` 0.5, `minMargin` 0.1, `segScoreThreshold`, `segNmsIou`, `segMaskThreshold`.

It adds one block:

```json
"package": {
  "format": "dys-package-1",
  "jobId": "20261225-101500-1a2b", "model": "line3-coating",
  "datasetName": "line3-coating", "datasetVersion": 8, "datasetSha256": "...",
  "baseModel": "yolo26n-cls.pt", "settings": { "...": "as in the job request" },
  "trainer": { "version": "1.0.0", "python": "3.11.0", "ultralytics": "8.4.251", "torch": "2.6.0+cu124" }
}
```

`classNames` is in model index order. For segment and detect it leaves out `classificationOnly` classes and keeps the
order of the others. The preprocessing is the proof of concept's, unchanged: native-scale overlapping tiles, no
resizing of the defect, and nothing cut off. The trainer and the inference engine must build bit-identical input
tensors from the same image.

**report.json**:

```json
{
  "format": "dys-report-1", "task": "classify", "classNames": ["Hole", "Stain"],
  "splits": { "train": 120, "val": 20, "test": 46 },
  "test": {
    "items": 46, "correct": 38, "accuracy": 0.826, "macroF1": 0.78, "uncertain": 5,
    "perClass": [ { "name": "Hole", "support": 4, "precision": 0.8, "recall": 1.0, "f1": 0.89 } ],
    "confusion": { "labels": ["Hole", "Stain"], "matrix": [[4, 0], [1, 41]] }
  },
  "boxes": null,
  "val": { "bestEpoch": 12, "metrics": { "accuracy_top1": 0.85 } },
  "training": { "epochsRun": 17, "bestEpoch": 12, "seconds": 5231, "device": "cpu", "deviceFallback": null, "frozenLayers": 8 },
  "warnings": []
}
```

- `boxes` holds segment and detect scores: `{ "map50", "map50_95", "precision", "recall", "perClassAp50": {} }`.
- Test scores come from the exported ONNX model with the package's preprocessing, not from the PyTorch weights.

**check.json**:

```json
{
  "format": "dys-check-1", "onnxSha256": "...",
  "items": [
    { "id": "0007", "file": "check/0007.png", "status": "ok", "predicted": "Hole", "confidence": 0.93,
      "scores": [0.93, 0.07], "regions": [ { "class": "Hole", "score": 0.88, "box": [12.0, 30.5, 40.0, 61.0] } ] }
  ]
}
```

`regions` is empty for classify. `box` is `[x0, y0, x1, y1]` in the image's pixels.

## 4. Inference API (port 5181)

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | `{ "ok": true, "models": 2 }` |
| `GET /v1/info` | Service, protocol, ONNX Runtime version, execution provider |
| `GET /v1/models` | Every model: `model`, `active`, the number of versions |
| `GET /v1/models/{model}` | The active version and all versions with their check results and report summary |
| `POST /v1/models/{model}/import` | Body: the package zip (`application/zip`), or `{ "path": "<package.zip>" }`. Stores, checks and answers the result |
| `POST /v1/models/{model}/activate` | `{ "version": 3, "by": "admin@PC1" }`; `409` if the version is not verified |
| `POST /v1/models/{model}/deactivate` | No active version: the client uses its other engine |
| `DELETE /v1/models/{model}/versions/{version}` | `409` if the version is active |
| `POST /v1/models/{model}/predict` | One image. `?version=N` tests a version that is not active |

**Import.**

- The package is stored as `<dataRoot>\registry\<model>\<version>\`, where version is the next whole number.
- The service checks the SHA-256 of `model.onnx` against the manifest, loads the model, and runs every `check.json`
  item through the engine.
- **classify:** the same predicted class on every item, and confidence within 0.001.
- **segment and detect:** for every item, the same number of regions, the same classes, box corners within 1 pixel,
  and scores within 0.001.
- The answer is
  `{ "model", "version", "task", "classNames", "verified", "check": { "items", "agree", "failures": [...], "worst": {...} } }`.
- A version that fails the check is kept for inspection, but it cannot be activated.
- `<model>\active.json` holds the active version and its history: `version`, `activatedUtc`, `by`.

**Predict.** The body is image bytes: PNG, JPEG or BMP with `Content-Type: image/*`. Raw 8-bit grey is also accepted,
as `application/octet-stream` with `?width=&height=`.

```json
{
  "label": 0, "predictedLabel": "Hole", "score": [0.93, 0.05, 0.02],
  "status": "ok", "confidence": 0.93, "margin": 0.88, "classes": ["Hole", "Stain", "Wrinkle"],
  "model": "line3-coating", "version": 3, "task": "classify", "regions": [], "tiles": 1,
  "timingsMs": { "preprocess": 1.2, "run": 6.1, "postprocess": 0.1, "total": 7.6 }
}
```

- **The first three fields** have the shape of a common classifier server's `/predict` answer
  (`{ label, predictedLabel, score[] }`), so an existing client can read them unchanged.
  - `label` is the index of `predictedLabel` in `classes`.
  - For classify, `score` holds the class probabilities in `classes` order. For segment and detect it holds each
    class's best region score, 0 when there is none.
- **status:**
  - `ok`.
  - `uncertain`: for classify, confidence below `decision.minConfidence` or margin below `minMargin`. For segment and
    detect, the best region's score below `minConfidence`; the margin does not count, because two different defects in
    one image are not a doubt.
  - `nothing_found`: segment or detect found no region; `predictedLabel` is then `""`.
  - `error`: answered with HTTP 500 and `{ "status": "error", "error": "..." }`.
- The service never answers with an earlier result after an error.
- With no active version, the answer is `404 { "status": "error", "code": "no_active_version" }`.
- **Concurrency.** Predictions run in parallel. Activation swaps the version atomically. A replaced version is disposed
  of after its last running prediction.

## 5. Not in version 1

There is no authentication, because both services are for localhost only. There is also no dataset upload over the
network, no resumption of interrupted jobs, and no GPU inference.
