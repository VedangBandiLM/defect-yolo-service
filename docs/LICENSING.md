# Licensing notes

This repository is published under the **GNU Affero General Public License v3.0** ([LICENSE](../LICENSE)). It
contains the complete source of both services, the trainer and the inference service.

## Ultralytics

The trainer uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, or an Ultralytics
Enterprise licence.

- Ultralytics' licence page says that "All Ultralytics YOLO trained models fall under the AGPL-3.0 License by
  default". It also says that compliance means publicly releasing the complete corresponding source code of the
  larger work, "and, where applicable, model weights".
- Exporting a model to ONNX does not by itself take it out of those terms. Neither does running it in a separate
  service or using it only internally.
- The AGPL-3.0 text puts no conditions on running or modifying a covered work that is not conveyed (section 2).
  Conveying a work, or offering it to users over a network (section 13), brings the source obligations with it.
  Ultralytics reads its terms more broadly than the licence text does. Anyone who passes models or software from this
  repository to others should decide which reading applies to them, or obtain an Enterprise licence.
- This repository does not ship any model weights. The base weights are downloaded from Ultralytics by whoever
  installs the trainer.

This file is a technical record, not legal advice.
