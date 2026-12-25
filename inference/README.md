# Inference service

A local HTTP service that imports model packages made by the trainer, checks each one by re-running its test images,
keeps numbered versions with one active version per model, and answers predictions. The API is section 4 of
[docs/CONTRACT.md](../docs/CONTRACT.md); the package format is section 3.

- `src/DefectYolo.Engine/`: the inference engine (netstandard2.0): manifest, tiling, preprocessing, ONNX Runtime
  session, and the classify, segment and detect decoders.
- `src/DefectYolo.Inference/`: the service (ASP.NET Core minimal API, net10.0, x64): registry, check, HTTP API.
- `tests/DefectYolo.Tests/`: xunit tests. `tests/assets/make_models.py` writes the tiny synthetic ONNX models
  the tests use.

The service runs on **Windows only**: it decodes PNG, JPEG and BMP with the Windows Imaging Component. Inference runs
on the CPU.

## Run

Needs the .NET 10 SDK.

```
dotnet run --project inference/src/DefectYolo.Inference -- --port 5181 --data-root D:\defect-models
```

It listens on `http://127.0.0.1:5181` by default. Stop it with Ctrl+C.

### Configure

Settings come from `appsettings.json` next to the executable, then environment variables (`Inference__Port=5181`),
then the command line. The section is `Inference`:

| Setting | Command line | Default | Meaning |
|---|---|---|---|
| `Bind` | `--bind` | `127.0.0.1` | IP address to listen on. Keep it on localhost: there is no authentication. |
| `Port` | `--port` | `5181` | TCP port. |
| `DataRoot` | `--data-root` | `%ProgramData%\defect-yolo-service\inference` | Where the registry lives. |
| `IntraOpThreads` | `--intra-op-threads` | `2` | ONNX Runtime threads inside one prediction. |
| `MaxConcurrentPredictions` | `--max-concurrent` | `4` | Predictions running at the same time; more wait. |
| `MaxPackageBytes` | | 1 GiB | Largest package upload. |
| `MaxExtractedBytes`, `MaxPackageEntries` | | 4 GiB, 100000 | Limits on what a package may unpack to. |
| `MaxImageBytes`, `MaxImagePixels` | | 64 MiB, 64 million | Limits on one predicted image. |
| `MaxCachedTestVersions` | | `2` | Loaded versions kept per model for `?version=N`, besides the active one. |
| `AllowPathImport` | | `true` | Allows `{ "path": "..." }` imports of a zip on this PC. |

CPU use is about `IntraOpThreads × MaxConcurrentPredictions` cores at full load.

### Registry layout

```
<dataRoot>\registry\<model>\model.json        the model's name and its last version number
<dataRoot>\registry\<model>\active.json       the active version and the activation history
<dataRoot>\registry\<model>\<version>\        the unpacked package, plus import.json (the check result)
```

Versions are whole numbers counting up from 1 and are never reused, even after a delete. Model names are 1 to 64
characters of `A-Z a-z 0-9 . _ - ` and space, compared without regard to case.

## API examples

```
curl http://127.0.0.1:5181/v1/health
curl http://127.0.0.1:5181/v1/info
curl http://127.0.0.1:5181/v1/models
curl http://127.0.0.1:5181/v1/models/line3-coating
```

Import a package (the trainer's `package.zip`), by upload or by a path on this PC:

```
curl -X POST -H "Content-Type: application/zip" --data-binary @package.zip http://127.0.0.1:5181/v1/models/line3-coating/import
curl -X POST -H "Content-Type: application/json" -d "{\"path\": \"D:\\\\jobs\\\\package.zip\"}" http://127.0.0.1:5181/v1/models/line3-coating/import
```

```json
{
  "model": "line3-coating", "version": 3, "task": "classify", "classNames": ["Hole", "Stain", "Wrinkle"],
  "verified": true,
  "check": { "items": 40, "agree": 40, "failures": [],
             "worst": { "confidence": 0.0004, "score": 0.0004, "regionScore": 0, "boxCorner": 0 },
             "verifiable": true, "problems": [], "seconds": 1.4 },
  "reason": null, "importedUtc": "2026-01-05T09:46:33Z", "modelSha256": "...", "modelSizeBytes": 6278299,
  "packageSha256": "..."
}
```

Activate, roll back, deactivate, delete:

```
curl -X POST -H "Content-Type: application/json" -d "{\"version\": 3, \"by\": \"admin@PC1\"}" http://127.0.0.1:5181/v1/models/line3-coating/activate
curl -X POST -H "Content-Type: application/json" -d "{\"version\": 2, \"by\": \"admin@PC1\"}" http://127.0.0.1:5181/v1/models/line3-coating/activate
curl -X POST http://127.0.0.1:5181/v1/models/line3-coating/deactivate
curl -X DELETE http://127.0.0.1:5181/v1/models/line3-coating/versions/1
```

Predict one image with the active version, or try any stored version with `?version=N`, verified or not:

```
curl -X POST -H "Content-Type: image/png" --data-binary @crop.png http://127.0.0.1:5181/v1/models/line3-coating/predict
curl -X POST -H "Content-Type: image/png" --data-binary @crop.png "http://127.0.0.1:5181/v1/models/line3-coating/predict?version=4"
curl -X POST -H "Content-Type: application/octet-stream" --data-binary @crop.raw "http://127.0.0.1:5181/v1/models/line3-coating/predict?width=320&height=200"
```

```json
{
  "label": 0, "predictedLabel": "Hole", "score": [0.93, 0.05, 0.02],
  "status": "ok", "confidence": 0.93, "margin": 0.88, "classes": ["Hole", "Stain", "Wrinkle"],
  "model": "line3-coating", "version": 3, "task": "classify", "regions": [], "tiles": 1,
  "timingsMs": { "preprocess": 1.2, "run": 6.1, "postprocess": 0.1, "total": 7.8, "decode": 0.4 }
}
```

For segment and detect, `regions` lists `{ "class", "score", "box": [x0, y0, x1, y1] }` in the image's pixels, best
first, and `score` holds each class's best region score. With no region the status is `nothing_found`, `label` is -1
and `predictedLabel` is `""`.

### Errors

Every error is JSON `{ "error": "...", "code": "..." }`; predict errors also carry `"status": "error"`. A failed
prediction never returns an earlier answer.

| HTTP | Codes |
|---|---|
| 400 | `bad_request`, `bad_package`, `bad_image`, `invalid_model_name`, `unsafe_path`, `path_import_disabled` |
| 404 | `unknown_model`, `unknown_version`, `no_active_version` |
| 409 | `not_verified` (activating a version that failed or could not run its check), `version_active` (deleting the active version) |
| 413 | `too_large` |
| 415 | `unsupported_media_type` |
| 500 | `inference_failed`, `load_failed`, `active_version_unavailable`, `delete_failed`, `internal` |

## The import check

On import the service unpacks the zip (refusing absolute paths, `..`, duplicate names and device names), checks the
manifest and the model file's SHA-256, loads the model, and runs every `check.json` item through the engine:

- classify: the same predicted class, and confidence within 0.001;
- segment and detect: the same number of regions with the same classes, box corners within 1 pixel, and region
  scores, the item's confidence and its per-class scores within 0.001.

A version that fails is kept for inspection but cannot be activated (409). A package without `check.json`, or with
no items in it, is kept as **not verifiable** and cannot be activated either. `GET /v1/models/{model}` shows every
version's check result, its failures (expected and actual answers) and the package's test report.

## How an image is prepared

The same steps as the trainer's mirror of the engine, set by the manifest's `preprocess` block: the image is read as
8-bit grey (colour with the BT.601 weights, 16-bit keeping the high byte), cut into overlapping tiles at its native
scale (shrunk in 5 % steps only when it needs more than `maxTiles` tiles), small images padded (with the median
grey by default),
each tile scaled to the model's input with area averaging, and normalised. Classify answers are the mean (or maximum)
of the tiles' probabilities; detect boxes are merged across tiles.

## Test

```
dotnet test inference/DefectYolo.slnx
```

The tests need no trained model and no Python: they use the tiny ONNX models committed in `tests/assets/`. To rebuild those,
run `python inference/tests/assets/make_models.py` with `onnx`, `numpy` and `Pillow` installed.

## Publish

A self-contained 64-bit build that runs on a PC without .NET installed:

```
dotnet publish inference/src/DefectYolo.Inference -p:PublishProfile=win-x64
```

The folder `inference/src/DefectYolo.Inference/bin/publish/win-x64/` (about 150 MB) holds `DefectYolo.Inference.exe`
and `appsettings.json`. Copy the whole folder.

### As a Windows service

From an administrator prompt:

```
sc.exe create DefectYoloInference binPath= "\"C:\Program Files\defect-yolo-inference\DefectYolo.Inference.exe\" --data-root D:\defect-models" start= auto
sc.exe start DefectYoloInference
```

The service account needs write access to the data root. Remove it with `sc.exe stop DefectYoloInference` and
`sc.exe delete DefectYoloInference`.
