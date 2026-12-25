"""defect-yolo-service trainer: trains Ultralytics YOLO on a labelled dataset folder and returns a model package.

See docs/CONTRACT.md at the repository root for the dataset format, the HTTP API and the package format.
"""

__version__ = "1.0.0"
SERVICE_NAME = "defect-yolo-trainer"
PROTOCOL = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5180
