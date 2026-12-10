"""Export the cup segmentation checkpoint for Jetson ONNX Runtime 1.16."""

import argparse
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=ROOT / "models/yolo11n-seg.pt", type=Path)
    parser.add_argument("--image-size", default=640, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.image_size < 32 or args.image_size % 32:
        parser.error("--image-size must be a positive multiple of 32")
    if not args.weights.is_file():
        parser.error("Missing weights. Run download_model.py first.")
    output = args.output or ROOT / f"models/yolo11n-seg-{args.image_size}.onnx"
    if output.suffix != ".onnx":
        parser.error("--output must end in .onnx")
    output.parent.mkdir(parents=True, exist_ok=True)

    import onnx
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        checkpoint = Path(work) / "export.pt"
        shutil.copyfile(args.weights, checkpoint)
        exported = Path(YOLO(str(checkpoint)).export(
            format="onnx", imgsz=args.image_size, opset=12, dynamic=False, simplify=False,
            device="cpu", nms=False,
        ))
        onnx.checker.check_model(str(exported))
        exported.replace(output)
    print(f"ONNX model: {output.resolve()}")


if __name__ == "__main__":
    main()
