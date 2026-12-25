"""A stand-in worker for the API tests: python fake_worker.py <jobDir>.

It behaves like the real worker towards the service (state.json, progress.jsonl, cancel, the inspecting lease) but
trains nothing. The request's model name picks the behaviour: "fake ok", "fake slow", "fake hang", "fake crash".
"""
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dys_trainer.common import read_json, utc_now  # noqa: E402
from dys_trainer.control import Cancelled, Control, Reporter  # noqa: E402


def main(job_dir: Path) -> int:
    data_root = job_dir.parent.parent
    rep = Reporter(job_dir)
    ctl = Control(job_dir, data_root, rep, poll=0.05, heartbeat=0.5)
    mode = read_json(job_dir / "request.json")["model"]
    try:
        rep.update(event="state", state="checking", startedUtc=utc_now())
        rep.log(f"fake worker: {mode}")
        if "crash" in mode:
            return 3
        if "hang" in mode:
            time.sleep(600)
        rep.update(event="state", state="training", device="cpu")
        batches = 120 if "slow" in mode else 4
        for b in range(batches):
            time.sleep(0.05)
            rep.update(event="batch", epoch=1, epochs=1, progress=round(0.05 + 0.85 * (b + 1) / batches, 4))
            ctl.check()
        rep.update(event="epoch", history=[{"epoch": 1, "trainLoss": 1.0, "valLoss": 1.1, "metrics": {}, "lr": 0.001,
                                            "seconds": 0.2}])
        rep.update(event="state", state="exporting")
        with zipfile.ZipFile(job_dir / "package.zip", "w") as zf:
            zf.writestr("manifest.json", json.dumps({"schemaVersion": 1}))
            zf.writestr("model.onnx", b"not a model")
            zf.writestr("report.json", json.dumps({"format": "dys-report-1", "fake": True}))
            zf.writestr("check.json", json.dumps({"format": "dys-check-1", "items": []}))
        rep.update(event="state", state="done", progress=1.0, finishedUtc=utc_now())
    except Cancelled:
        rep.update(event="state", state="cancelled", finishedUtc=utc_now())
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
