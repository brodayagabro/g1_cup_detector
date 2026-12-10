"""Produce G1 cup measurements as JSON lines."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from depth import DepthSettings
from detector import CupDetector
from g1_geometry import WAIST_JOINTS, d435_from_color, urdf_path
from localize import load_torso_calibration, localize
from rgbd import Stream, latest_frames


ROOT = Path(__file__).resolve().parent
FRAME_ID = "base_link"
MAX_AGE_MS = 350
MAX_POSE_SKEW_MS = 250
DEFAULT_ZONE_MIN = (0.29, -0.17, 0.11)
DEFAULT_ZONE_MAX = (0.47, 0.18, 0.285)


def now_ms():
    return time.time_ns() / 1_000_000


def emit(row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def waist_sample(path, timestamp_ms, frame_age_ms):
    if not 0 <= frame_age_ms <= MAX_AGE_MS:
        return "stale_frame", None
    pose = json.loads(path.read_text(encoding="utf-8"))
    angles = np.asarray(pose["waist_rad"], dtype=float)
    speeds = np.asarray(pose["waist_speed_rad_s"], dtype=float)
    if (angles.shape != (3,) or speeds.shape != (3,)
            or not np.isfinite(angles).all() or not np.isfinite(speeds).all()):
        raise ValueError("Invalid waist joint telemetry")
    pose_stamp_ms = float(pose["read_unix_ms"])
    if not np.isfinite(pose_stamp_ms) or abs(pose_stamp_ms - timestamp_ms) > MAX_POSE_SKEW_MS:
        return "stale_pose", None
    if pose["mode_machine"] != 5 or pose["mode_pr"] != 0:
        return "invalid_pose", None
    if np.any(np.abs(speeds) > 0.08):
        return "waist_moving", None
    return None, dict(zip(WAIST_JOINTS, angles))


@contextmanager
def input_stream(args):
    if args.capture is None:
        yield sys.stdin.buffer
        return
    command = [str(args.capture.resolve()), "1" if args.once else "0"]
    if args.serial:
        command.append(args.serial)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=0)
    try:
        yield process.stdout
        if not args.once:
            raise RuntimeError(f"Camera stream ended (exit {process.wait(timeout=2)})")
        result = process.wait(timeout=2)
        if result:
            raise RuntimeError(f"Camera capture failed (exit {result})")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()


def run(args):
    cv2.setNumThreads(1)
    if (args.zone_min is None) != (args.zone_max is None):
        raise ValueError("Specify both --zone-min and --zone-max")
    zone = np.asarray((args.zone_min or DEFAULT_ZONE_MIN, args.zone_max or DEFAULT_ZONE_MAX))
    if not np.isfinite(zone).all() or np.any(zone[0] >= zone[1]) or zone[0, 0] <= 0:
        raise ValueError("Invalid working zone")

    robot = ET.parse(args.urdf).getroot()
    if args.calibration is None:
        mount_frame, transform_source = "d435_link", "urdf_nominal"
    else:
        mount_frame, transform_source = "torso_link", "measured"
    # Check the selected kinematic chain before opening the camera.
    urdf_path(robot, "pelvis", mount_frame, dict.fromkeys(WAIST_JOINTS, 0.0))
    detector = CupDetector(args.model, device=args.device,
                           confidence=args.confidence, image_size=args.image_size)
    # Warm the model up before any camera timestamps are consumed.
    detector.predict(np.zeros((480, 640, 3), dtype=np.uint8))
    settings = DepthSettings(min_m=0.25, max_m=2.0)

    with input_stream(args) as source:
        stream = Stream(source)
        if stream.color_profile is not None:
            if stream.color_profile.frame_id != "camera_color_optical_frame":
                raise ValueError("Expected RGB-D in camera_color_optical_frame")
        elif "D435I" not in stream.model.upper():
            raise ValueError(f"Expected a RealSense D435i, got {stream.model}")
        if args.serial and stream.serial != args.serial:
            raise ValueError("Unexpected RealSense serial")
        if args.calibration is None:
            mount_from_color = d435_from_color(stream.depth_to_color)
        else:
            mount_from_color = load_torso_calibration(args.calibration)
        emitted = False
        for frame in latest_frames(stream):
            age_ms = now_ms() - frame.timestamp_ms
            status, joints = waist_sample(args.waist, frame.timestamp_ms, age_ms)
            result = {"status": status}
            if status is None:
                base_from_color = urdf_path(robot, "pelvis", mount_frame, joints) @ mount_from_color
                bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
                detections = detector.predict(bgr)
                result = localize(frame, detections, stream.depth_to_color, base_from_color,
                                  settings, zone, color_profile=stream.color_profile)
            age_ms = now_ms() - frame.timestamp_ms
            if not 0 <= age_ms <= MAX_AGE_MS:
                result = {"status": "stale_frame"}
            emit(dict(frame_id=FRAME_ID, timestamp_ms=frame.timestamp_ms, age_ms=round(age_ms),
                      transform_source=transform_source, **result))
            emitted = True
            if args.once:
                break
        if not emitted:
            raise RuntimeError("RGB-D source returned no frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=ROOT / "models/yolo11n-seg.pt", type=Path)
    parser.add_argument("--calibration", type=Path,
                        help="Use a measured camera mount from an explicit calibration JSON")
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--waist", required=True, type=Path)
    parser.add_argument("--capture", type=Path, help="Camera executable. Defaults to reading RGB-D from stdin.")
    parser.add_argument("--serial", help="librealsense serial of the calibrated camera")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", default=0.4, type=float)
    parser.add_argument("--image-size", default=640, type=int)
    parser.add_argument("--zone-min", type=float, nargs=3)
    parser.add_argument("--zone-max", type=float, nargs=3)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except BrokenPipeError:
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError,
            subprocess.SubprocessError, ET.ParseError, cv2.error) as error:
        print(f"G1 cup: {error}", file=sys.stderr)
        emit({"frame_id": FRAME_ID, "status": "error"})
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    sys.exit(main())
