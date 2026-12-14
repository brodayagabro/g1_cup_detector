"""CUDA inference in the Jetson ONNX Runtime image over a local binary pipe."""

import argparse
import ast
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time
import uuid

import cv2
import numpy as np

from detector import Detection


IMAGE = "dustynv/onnxruntime:r35.3.1"
CUDA_PROVIDER = "CUDAExecutionProvider"
YOLOE_PROMPTS = (
    "cup", "coffee mug", "shot glass", "transparent shot glass",
    "plastic shot glass", "drinking glass",
)
LABELS = (*YOLOE_PROMPTS, "wine glass")
SIZE = struct.Struct("<I")
FRAME = struct.Struct("<II")
MAX_IMAGE_SIDE = 4096


def letterbox(bgr, input_shape):
    height, width = bgr.shape[:2]
    target_h, target_w = input_shape
    gain = min(target_w / width, target_h / height)
    resized_w, resized_h = round(width * gain), round(height * gain)
    pad_w, pad_h = target_w - resized_w, target_h - resized_h
    left, top = round(pad_w / 2 - 0.1), round(pad_h / 2 - 0.1)
    resized = cv2.resize(bgr, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None],
                                  dtype=np.float32) / np.float32(255)
    return tensor, gain, left, top


def keep_boxes(boxes, scores, groups, limit):
    """Suppress overlapping candidates within each group of related labels."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order) and len(keep) < limit:
        current, order = order[0], order[1:]
        keep.append(current)
        corner1 = np.maximum(boxes[current, :2], boxes[order, :2])
        corner2 = np.minimum(boxes[current, 2:], boxes[order, 2:])
        intersection = np.prod(np.maximum(corner2 - corner1, 0), axis=1)
        union = areas[current] + areas[order] - intersection
        order = order[(groups[order] != groups[current]) | (intersection <= 0.7 * union)]
    return keep


def decode_segments(output, prototypes, image_shape, gain, left, top, names, confidence,
                    max_detections=20):
    """Convert YOLO11 or YOLOE segmentation outputs to boxes and instance masks."""
    if output.ndim != 3 or output.shape[0] != 1 or prototypes.ndim != 4 or prototypes.shape[0] != 1:
        raise ValueError("Expected batch-one YOLO11 segmentation outputs")
    predictions = output[0].T
    proto = prototypes[0]
    nc = predictions.shape[1] - 4 - proto.shape[0]
    if nc <= 0 or max(names, default=-1) >= nc:
        raise ValueError("ONNX scores do not match model classes")
    class_scores = predictions[:, 4:4 + nc]
    classes = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(classes)), classes]
    class_ids = [cid for cid, label in names.items() if label in LABELS]
    chosen = (scores > confidence) & np.isin(classes, class_ids)
    predictions, classes, scores = predictions[chosen], classes[chosen], scores[chosen]
    if not len(predictions):
        return []

    xy, half = predictions[:, :2], predictions[:, 2:4] * 0.5
    boxes = np.column_stack((xy - half, xy + half))
    # YOLOE may call the same glass both "cup" and "drinking glass".
    # Suppress aliases before the detection limit but keep the winning label and mask.
    groups = np.array([-1 if names[c] in YOLOE_PROMPTS else c for c in classes])
    keep = keep_boxes(boxes, scores, groups, max_detections)
    boxes = (boxes[keep] - [left, top, left, top]) / gain
    height, width = image_shape
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)

    channels, mask_h, mask_w = proto.shape
    logits = (predictions[keep, 4 + nc:] @ proto.reshape(channels, -1)).reshape(-1, mask_h, mask_w)
    # Remove letterbox padding at the prototype resolution before restoring RGB pixels.
    mask_gain = min(mask_w / width, mask_h / height)
    pad_x = (mask_w - width * mask_gain) / 2
    pad_y = (mask_h - height * mask_gain) / 2
    rows = np.arange(height)[:, None]
    cols = np.arange(width)
    detections = []
    for index, box, mask_logits in zip(keep, boxes, logits):
        unpadded = mask_logits[int(pad_y):int(mask_h - pad_y), int(pad_x):int(mask_w - pad_x)]
        x1, y1, x2, y2 = box
        mask = cv2.resize(unpadded, (width, height), interpolation=cv2.INTER_LINEAR) > 0
        mask &= (cols >= x1) & (cols < x2) & (rows >= y1) & (rows < y2)
        detections.append(Detection(names[int(classes[index])], float(scores[index]),
                                    tuple(float(v) for v in box), mask))
    return detections


def write_message(destination, data):
    payload = json.dumps(data, allow_nan=False).encode("utf-8")
    destination.write(SIZE.pack(len(payload)))
    destination.write(payload)
    destination.flush()


def serve(model, confidence):
    import onnxruntime as ort

    cv2.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    cuda = (CUDA_PROVIDER, {"cudnn_conv_algo_search": "HEURISTIC"})
    session = ort.InferenceSession(str(model), sess_options=options,
                                   providers=[cuda, "CPUExecutionProvider"])
    if session.get_providers()[0] != CUDA_PROVIDER:
        raise RuntimeError(f"CUDA provider did not start: {session.get_providers()}")
    model_input, = session.get_inputs()
    shape = model_input.shape
    if (len(shape) != 4 or shape[:2] != [1, 3] or
            not all(isinstance(side, int) and 0 < side <= MAX_IMAGE_SIDE for side in shape[2:]) or
            model_input.type != "tensor(float)"):
        raise ValueError(f"Expected a static 1x3xHxW FP32 ONNX input, got {shape} {model_input.type}")
    labels = ast.literal_eval(session.get_modelmeta().custom_metadata_map.get("names", "{}"))
    names = {int(key): str(value) for key, value in labels.items()}
    active_labels = [name for name in names.values() if name in LABELS]
    if not active_labels:
        raise ValueError(f"ONNX model has no supported class. Expected one of: {LABELS}")
    session.run(None, {model_input.name: np.zeros(shape, dtype=np.float32)})
    source, destination = sys.stdin.buffer, sys.stdout.buffer
    write_message(destination, {"provider": CUDA_PROVIDER, "input_shape": shape[2:],
                                "labels": active_labels})

    while header := source.read(FRAME.size):
        width, height = FRAME.unpack(header)
        if not (0 < width <= MAX_IMAGE_SIDE and 0 < height <= MAX_IMAGE_SIDE):
            raise ValueError("Invalid input frame size")
        size = width * height * 3
        data = source.read(size)
        if len(data) != size:
            raise ValueError("Incomplete BGR frame")
        bgr = np.frombuffer(data, np.uint8).reshape(height, width, 3)
        tensor, gain, left, top = letterbox(bgr, shape[2:])
        output, proto = session.run(None, {model_input.name: tensor})
        detections = decode_segments(output, proto, bgr.shape[:2], gain, left, top,
                                     names, confidence)
        write_message(destination, [
            {"label": d.label, "confidence": d.confidence, "box": d.box}
            for d in detections
        ])
        for detection in detections:
            destination.write(np.packbits(detection.mask).tobytes())
        destination.flush()


def transfer(fd, data, deadline, *, write=False):
    """Timed reads and writes to the unbuffered Docker pipes."""
    if not write:
        data = bytearray(data)
    view = memoryview(data)
    while view:
        wait = max(0, deadline - time.monotonic())
        readable, writable, _ = select.select([] if write else [fd], [fd] if write else [], [], wait)
        if not (readable or writable):
            raise RuntimeError("Timed out waiting for Docker ONNX Runtime")
        try:
            if write:
                count = os.write(fd, view)
            else:
                chunk = os.read(fd, len(view))
                count = len(chunk)
                view[:count] = chunk
        except BlockingIOError:
            continue
        if not count:
            raise RuntimeError("Docker ONNX Runtime closed the inference pipe; see stderr")
        view = view[count:]
    return data


class DockerOnnxDetector:
    def __init__(self, model, confidence, image=IMAGE):
        if not 0 < confidence <= 1:
            raise ValueError("ONNX confidence must be in (0, 1]")
        self.model = model.resolve()
        self.confidence = confidence
        self.image = image
        self.name = f"g1-cup-onnx-{uuid.uuid4().hex[:12]}"
        self.process = None

    def __enter__(self):
        if not self.model.is_file():
            hint = "Run export_onnx.py first."
            if self.model.name == "yoloe-11s-seg-six.onnx":
                hint = ("The six-class ONNX ships with the repository. Check --model "
                        "and update the codex/g1-cup-detector branch with git pull --ff-only.")
            raise FileNotFoundError(f"ONNX model not found: {self.model}. {hint}")
        root = Path(__file__).resolve().parent
        command = ["docker", "run", "--rm", "--pull=never", "--runtime", "nvidia",
                   "--network", "none", "-i", "--name", self.name]
        for source, target in ((Path(__file__).resolve(), "/worker/onnx_detector.py"),
                               (root / "detector.py", "/worker/detector.py"),
                               (self.model, "/worker/model.onnx")):
            command += ["--mount", f"type=bind,src={source},dst={target},readonly"]
        command += ["--entrypoint", "python3", self.image, "-B", "/worker/onnx_detector.py",
                    "/worker/model.onnx", str(self.confidence)]
        # Close the input pipe from the host context before stopping Docker.
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        bufsize=0, start_new_session=True)
        try:
            os.set_blocking(self.process.stdin.fileno(), False)
            ready = self.read_message(time.monotonic() + 60)
            if not isinstance(ready, dict) or ready.get("provider") != CUDA_PROVIDER:
                raise RuntimeError("Docker ONNX Runtime did not confirm CUDA startup")
            print(f"ONNX Runtime: {ready['provider']}, input={ready['input_shape']}, "
                  f"labels={ready['labels']}",
                  file=sys.stderr, flush=True)
        except BaseException:
            self.close()
            raise
        return self

    def read_message(self, deadline):
        fd = self.process.stdout.fileno()
        size, = SIZE.unpack(transfer(fd, SIZE.size, deadline))
        if not 0 < size <= 65536:
            raise RuntimeError("Invalid Docker ONNX Runtime response")
        return json.loads(transfer(fd, size, deadline))

    def predict(self, bgr):
        height, width = bgr.shape[:2]
        fd = self.process.stdin.fileno()
        deadline = time.monotonic() + 5
        transfer(fd, FRAME.pack(width, height), deadline, write=True)
        rgb_bytes = memoryview(np.ascontiguousarray(bgr, dtype=np.uint8)).cast("B")
        transfer(fd, rgb_bytes, deadline, write=True)
        rows = self.read_message(deadline)
        if not isinstance(rows, list) or len(rows) > 20:
            raise RuntimeError("Invalid detections from Docker ONNX Runtime")
        size = (width * height + 7) // 8
        detections = []
        for row in rows:
            packed = transfer(self.process.stdout.fileno(), size, deadline)
            mask = np.unpackbits(np.frombuffer(packed, np.uint8), count=width * height)
            detections.append(Detection(row["label"], row["confidence"], tuple(row["box"]),
                                        mask.reshape(height, width).astype(bool)))
        return detections

    def close(self):
        if self.process is None:
            return
        self.process.stdin.close()
        self.process.stdout.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            # The Docker CLI can exit before the daemon removes an auto-remove container.
            subprocess.run(["docker", "rm", "-f", self.name], timeout=5, check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def __exit__(self, *_):
        self.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("confidence", type=float)
    args = parser.parse_args()
    try:
        serve(args.model, args.confidence)
    except BrokenPipeError:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ONNX Runtime worker: {error}\n")
