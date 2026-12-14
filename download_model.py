#!/usr/bin/env python3
"""Download verified Ultralytics checkpoints and optionally build the G1 YOLOE model."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
YOLO11 = ("yolo11n-seg.pt", 6182636, "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152")
YOLOE = (
    ("yoloe-11s-seg.pt", 27803986, "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3"),
    ("mobileclip_blt.ts", 599764649, "a67804d1b0f07b8b9a20c1761ec0847f34660f5fa338ec70e8f3fce68ed95e54"),
)
ONNX_NAME = "yoloe-11s-seg-six.onnx"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(name, size, expected):
    """Reuse verified files and resume interrupted transfers when the server allows."""
    MODELS.mkdir(parents=True, exist_ok=True)
    target = MODELS / name
    url = f"{RELEASE}/{name}"
    candidate = target
    if not target.exists():
        candidate = MODELS / (name + ".partial")
        offset = candidate.stat().st_size if candidate.exists() else 0
        if offset != size:
            headers = {"User-Agent": "g1-cup-detection"}
            if 0 < offset < size:
                headers["Range"] = f"bytes={offset}-"
            print(f"Downloading {name} ({size / 1e6:.1f} MB)", file=sys.stderr)
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                        raise ValueError(f"Unexpected byte range for {name}")
                    mode = "ab"
                else:
                    # A server ignoring Range sends the complete file from byte zero.
                    mode = "wb"
                with candidate.open(mode) as out:
                    progress = out.tell() * 10 // size
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        out.write(block)
                        step = out.tell() * 10 // size
                        if step > progress:
                            print(f"  {name}: {step * 10}%", file=sys.stderr)
                            progress = step
        if candidate.stat().st_size < size:
            raise OSError(f"Incomplete download of {name}. Run the same command to resume.")
    if (candidate.stat().st_size != size or sha256(candidate) != expected
            or not zipfile.is_zipfile(candidate)):
        if candidate != target:
            candidate.unlink()
            raise ValueError(f"Invalid download for {name}. Retry the command.")
        raise ValueError(f"Invalid existing file: {target}. Move it aside and retry.")
    if candidate != target:
        candidate.replace(target)
    return dict(filename=name, url=url, sha256=expected, bytes=size)


def export_python():
    """Use a compatible interpreter or install export tools in an isolated venv."""
    check = """
from importlib.util import find_spec
from importlib.metadata import version
packages = ("ultralytics", "clip", "torch", "torchvision", "onnx", "cv2")
if not all(find_spec(p) for p in packages):
    raise SystemExit(1)
raise SystemExit(version("ultralytics") != "8.3.200")
"""
    env = ROOT / ".venv-yoloe"
    python = env / "bin/python"
    for exe in (sys.executable, python):
        if Path(exe).is_file() and subprocess.run([exe, "-c", check]).returncode == 0:
            return exe
    if sys.version_info[:2] != (3, 10):
        raise ValueError("Use python3.10 download_model.py --yoloe --export")
    print(f"Preparing isolated export environment: {env}", file=sys.stderr)
    if not (env / "pyvenv.cfg").is_file() or not (env / "bin/pip").is_file() or not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    subprocess.run([python, "-m", "pip", "--require-virtualenv", "install",
                    "-r", ROOT / "requirements/yoloe.txt"],
                   check=True)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yoloe", action="store_true",
                        help="Download YOLOE-11s-seg and MobileCLIP instead of YOLO11n-seg")
    parser.add_argument("--export", action="store_true",
                        help="Build the six-class ONNX. Installs tools in .venv-yoloe if needed.")
    args = parser.parse_args()
    if args.export and not args.yoloe:
        parser.error("--export requires --yoloe")
    try:
        if not args.yoloe:
            metadata = download(*YOLO11)
            metadata["classes"] = ["cup", "wine glass"]
            text = json.dumps(metadata, indent=2)
            (MODELS / YOLO11[0]).with_suffix(".metadata.json").write_text(text + "\n", encoding="utf-8")
            print(text)
            return
        for asset in YOLOE:
            info = download(*asset)
            print(f"SHA-256 OK: {MODELS / info['filename']}", flush=True)
        if not args.export:
            print("For the robot ONNX, run: python3.10 download_model.py --yoloe --export")
            return
        # MobileCLIP looks for mobileclip_blt.ts in the current directory.
        subprocess.run([export_python(), ROOT / "src/export_onnx.py", "--yoloe"],
                       cwd=MODELS, check=True)
        model = MODELS / ONNX_NAME
        print(f"{sha256(model)}  models/{model.name}")
    except (OSError, ValueError, http.client.HTTPException, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Model preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
