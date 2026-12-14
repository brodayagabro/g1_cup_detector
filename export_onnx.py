"""Export YOLO11 or a fixed six-prompt YOLOE model for Jetson ONNX Runtime."""

import argparse
import ast
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yoloe", action="store_true",
                        help="Embed the six drinkware prompts in YOLOE-11s-seg")
    parser.add_argument("--weights", type=Path, help="Override the local .pt checkpoint")
    parser.add_argument("--image-size", default=640, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.image_size < 32 or args.image_size % 32:
        parser.error("--image-size must be a positive multiple of 32")
    name = "yoloe-11s-seg" if args.yoloe else "yolo11n-seg"
    weights = args.weights or ROOT / "models" / f"{name}.pt"
    suffix = str(args.image_size)
    if args.yoloe:
        suffix = "six" if args.image_size == 640 else f"six-{args.image_size}"
    output = args.output or ROOT / "models" / f"{name}-{suffix}.onnx"
    if output.suffix != ".onnx":
        parser.error("--output must end in .onnx")
    if args.yoloe and args.weights is None and not weights.is_file():
        from ultralytics.utils.downloads import attempt_download_asset

        weights.parent.mkdir(parents=True, exist_ok=True)
        weights = Path(attempt_download_asset(str(weights)))
    if not weights.is_file():
        if not args.yoloe and args.weights is None:
            parser.error("Missing weights. Run download_model.py first.")
        parser.error(f"Missing weights: {weights}")
    output.parent.mkdir(parents=True, exist_ok=True)

    import onnx

    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        checkpoint = Path(work) / f"{name}.pt"
        shutil.copyfile(weights, checkpoint)
        if args.yoloe:
            from ultralytics import YOLOE
            from onnx_detector import YOLOE_PROMPTS

            model = YOLOE(str(checkpoint))
            model.set_classes(list(YOLOE_PROMPTS))
        else:
            from ultralytics import YOLO

            model = YOLO(str(checkpoint))
        exported = Path(model.export(
            format="onnx", imgsz=args.image_size, opset=12, dynamic=False, simplify=False,
            device="cpu", nms=False,
        ))
        onnx.checker.check_model(str(exported))
        if args.yoloe:
            metadata = {p.key: p.value for p in onnx.load(str(exported)).metadata_props}
            if ast.literal_eval(metadata.get("names", "{}")) != dict(enumerate(YOLOE_PROMPTS)):
                raise ValueError("The exported YOLOE classes do not match YOLOE_PROMPTS")
        exported.replace(output)
    print(f"ONNX model: {output.resolve()}")


if __name__ == "__main__":
    main()
