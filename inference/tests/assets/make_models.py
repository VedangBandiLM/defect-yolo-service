"""Makes the tiny synthetic ONNX models the .NET tests use.

Nothing here is trained and no Ultralytics weights are involved: every weight is written out below by hand. The
models only reproduce the input and output layouts of Ultralytics exports, so the engine, the import check and the
HTTP service can be tested end to end without real models.

  classify.onnx   images [N,3,H,W] float32 (H and W dynamic) -> output0 [N,3] float32, probabilities (softmax in the
                  graph), like an Ultralytics classify export. Classes: Dark, Mid, Bright. With m the tile's mean
                  value (0..1): logits = (-20 m + 7, 0, 20 m - 13). An all-black tile (m < 0.002) gives NaN, so the
                  tests can make the engine fail on purpose.
  detect.onnx     images [N,3,64,64] float32 -> output0 [N,6,16] float32, the raw Ultralytics detection layout
                  [N, 4 + classes, anchors]: cx, cy, w, h in tile pixels, then one score per class (already sigmoid).
                  The tile is cut into a 4 x 4 grid of 16 px cells; each cell is one anchor whose box is the cell.
                  Classes: Dark (score sigmoid(20 (1 - min - 0.6)) of the cell's darkest pixel) and Bright
                  (sigmoid(20 (max - 0.9)) of its brightest pixel).

It also writes two small JPEG files for the image decoder tests, when Pillow is installed:

  gradient.jpg    32 x 16 grey, a horizontal ramp 0, 8, 16, ... 248
  colour.jpg      16 x 16 colour, every pixel R 200, G 100, B 50

Run it with any Python that has the onnx package (1.14 or later):

    python make_models.py            writes the files next to this script
    python make_models.py --check    also runs the models with onnxruntime, if it is installed, and prints the outputs

The ONNX files are deterministic: running the script again gives the same bytes.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
IR_VERSION = 8
HERE = Path(__file__).resolve().parent


def const(name, array):
    return numpy_helper.from_array(np.asarray(array, dtype=np.float32), name)


def save(model, path):
    model.ir_version = IR_VERSION
    model.producer_name = "defect-yolo-service tests"
    model.producer_version = "1"
    onnx.checker.check_model(model)
    data = model.SerializeToString(deterministic=True)
    path.write_bytes(data)
    print(f"{path.name}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")


def make_classify():
    a = np.array([-20.0, 0.0, 20.0], dtype=np.float32)
    b = np.array([7.0, 0.0, -13.0], dtype=np.float32)
    # logits[k] = sum_c m_c * W[c, k] + b[k]; the three channels are equal, so each row is a / 3.
    w = np.stack([a / 3, a / 3, a / 3]).astype(np.float32)
    nodes = [
        helper.make_node("GlobalAveragePool", ["images"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["means"], axis=1),
        helper.make_node("MatMul", ["means", "W"], ["mw"]),
        helper.make_node("Add", ["mw", "B"], ["logits0"]),
        # 0 * log(m - 0.002): 0 for a normal tile, NaN for an all-black one.
        helper.make_node("ReduceMean", ["means"], ["m"], axes=[1], keepdims=1),
        helper.make_node("Sub", ["m", "nan_floor"], ["m_shift"]),
        helper.make_node("Log", ["m_shift"], ["m_log"]),
        helper.make_node("Mul", ["m_log", "zero"], ["nan_or_zero"]),
        helper.make_node("Add", ["logits0", "nan_or_zero"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["output0"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "classify",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, "height", "width"])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["batch", 3])],
        initializer=[const("W", w), const("B", b), const("nan_floor", [0.002]), const("zero", [0.0])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def make_detect():
    size, cell = 64, 16
    grid = size // cell
    anchors = grid * grid
    boxes = np.zeros((1, 4, anchors), dtype=np.float32)
    for i in range(grid):          # row
        for j in range(grid):      # column; MaxPool output flattens row by row
            a = i * grid + j
            boxes[0, :, a] = [j * cell + cell / 2, i * cell + cell / 2, cell, cell]
    nodes = [
        helper.make_node("Slice", ["images", "s_start", "s_end", "s_axes"], ["grey"]),
        helper.make_node("Sub", ["one", "grey"], ["dark"]),
        helper.make_node("MaxPool", ["dark"], ["dark_cells"], kernel_shape=[cell, cell], strides=[cell, cell]),
        helper.make_node("MaxPool", ["grey"], ["bright_cells"], kernel_shape=[cell, cell], strides=[cell, cell]),
        helper.make_node("Reshape", ["dark_cells", "flat"], ["dark_flat"]),
        helper.make_node("Reshape", ["bright_cells", "flat"], ["bright_flat"]),
        helper.make_node("Sub", ["dark_flat", "dark_level"], ["dark_d"]),
        helper.make_node("Mul", ["dark_d", "gain"], ["dark_g"]),
        helper.make_node("Sigmoid", ["dark_g"], ["dark_score"]),
        helper.make_node("Sub", ["bright_flat", "bright_level"], ["bright_d"]),
        helper.make_node("Mul", ["bright_d", "gain"], ["bright_g"]),
        helper.make_node("Sigmoid", ["bright_g"], ["bright_score"]),
        # boxes do not depend on the pixels; adding 0 * dark gives them the batch dimension
        helper.make_node("Mul", ["dark_flat", "zero"], ["zeros"]),
        helper.make_node("Add", ["zeros", "boxes"], ["box_rows"]),
        helper.make_node("Concat", ["box_rows", "dark_score", "bright_score"], ["output0"], axis=1),
    ]
    init = [
        numpy_helper.from_array(np.array([0], dtype=np.int64), "s_start"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "s_end"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "s_axes"),
        numpy_helper.from_array(np.array([0, 1, anchors], dtype=np.int64), "flat"),
        const("one", [1.0]),
        const("zero", [0.0]),
        const("gain", [20.0]),
        const("dark_level", [0.6]),
        const("bright_level", [0.9]),
        const("boxes", boxes),
    ]
    graph = helper.make_graph(
        nodes,
        "detect",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, size, size])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["batch", 6, anchors])],
        initializer=init,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def make_jpegs():
    try:
        from PIL import Image
    except ImportError:
        print("Pillow is not installed; the JPEG test images were not written")
        return
    ramp = np.tile((np.arange(32, dtype=np.uint8) * 8)[None, :], (16, 1))
    Image.fromarray(ramp, mode="L").save(HERE / "gradient.jpg", quality=95, subsampling=0)
    colour = np.zeros((16, 16, 3), dtype=np.uint8)
    colour[:, :] = (200, 100, 50)
    Image.fromarray(colour, mode="RGB").save(HERE / "colour.jpg", quality=95, subsampling=0)
    for name in ("gradient.jpg", "colour.jpg"):
        print(f"{name}: {(HERE / name).stat().st_size} bytes")


def check():
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime is not installed; skipping the run check")
        return
    cls = ort.InferenceSession(str(HERE / "classify.onnx"), providers=["CPUExecutionProvider"])
    for v in (0.2, 0.5, 0.8, 0.0):
        x = np.full((1, 3, 32, 48), v, dtype=np.float32)
        print("classify", v, cls.run(None, {"images": x})[0])
    det = ort.InferenceSession(str(HERE / "detect.onnx"), providers=["CPUExecutionProvider"])
    x = np.full((1, 3, 64, 64), 0.5, dtype=np.float32)
    x[:, :, 36:42, 20:26] = 0.0
    out = det.run(None, {"images": x})[0]
    print("detect", out.shape, "best dark anchor", int(out[0, 4].argmax()), float(out[0, 4].max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="run the models with onnxruntime afterwards")
    args = parser.parse_args()
    save(make_classify(), HERE / "classify.onnx")
    save(make_detect(), HERE / "detect.onnx")
    make_jpegs()
    if args.check:
        check()


if __name__ == "__main__":
    main()
