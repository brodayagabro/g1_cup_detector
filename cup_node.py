#!/usr/bin/python3
"""Publish measured cup positions from the G1 RGB-D pipeline."""

from collections import deque
from contextlib import suppress
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import String

from rgbd import MAX_AGE_MS
from ros_rgbd_capture import RgbdCapture


APP = Path(__file__).resolve().parent
MODELS = {"onnx": "yoloe-11s-seg-six.onnx", "pytorch": "yolo11n-seg.pt"}


def make_cup_pose(row, stamp):
    """The detector measures one surface point. Orientation is unspecified."""
    xyz = row["xyz_m"]
    if (row["frame_id"] != "base_link" or len(xyz) != 3
            or not all(math.isfinite(value) for value in xyz)):
        raise ValueError("Invalid cup coordinates in base_link")
    msg = PoseStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = "base_link"
    msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, xyz)
    msg.pose.orientation.w = 1.0
    return msg


class CupNode(RgbdCapture):
    def __init__(self):
        super().__init__(None, node_name="cup_detector")
        self.poses = self.create_publisher(PoseStamped, "cv/cup_pose", 1)
        self.errors = self.create_publisher(String, "cv/error", 10)
        self.worker = None
        self.ready = False
        self.pending = b""
        self.last_warning = None
        self.last_warning_time = 0.0
        # The worker echoes float milliseconds. Preserve the exact RGB stamp for ROS.
        self.stamps = deque(maxlen=16)

    def start(self):
        backend = self.declare_parameter("backend", "onnx").value
        if backend not in MODELS:
            raise ValueError("backend must be onnx or pytorch")
        model = self.declare_parameter("model", "").value or "models/" + MODELS[backend]
        confidence = self.declare_parameter("confidence", 0.40).value
        calibration = self.declare_parameter("calibration", "").value
        command = ["bash", str(APP / "collect_acceptance.sh"), "--ros-worker",
                   "--backend", backend, "--model", str(APP / model),
                   "--confidence", str(confidence)]
        for key, default in (("zone_min", [0.20, -0.50, -0.50]),
                             ("zone_max", [0.47, 0.50, 0.285])):
            values = self.declare_parameter(key, default).value
            if len(values) != 3 or not all(map(math.isfinite, values)):
                raise ValueError(f"{key} must contain three finite numbers")
            command.extend(["--" + key.replace("_", "-"), *map(str, values)])
        if calibration:
            command.extend(["--calibration", str(APP / calibration)])
        self.get_logger().info(f"Starting {backend} ({model}), output {self.poses.topic_name}")
        self.worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       start_new_session=True)
        self.output = self.worker.stdin
        os.set_blocking(self.worker.stdout.fileno(), False)
        self.create_timer(0.02, self.read_results)

    def stop(self):
        if self.worker is None:
            return
        # The wrapper owns the model, telemetry and temporary files.
        self.worker.terminate()
        with suppress(BrokenPipeError):
            self.worker.stdin.close()
        try:
            self.worker.wait(timeout=12)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(self.worker.pid, signal.SIGKILL)
            self.worker.wait()
        self.worker.stdout.close()

    def report(self, reason, error=True):
        now = time.monotonic()
        if reason == self.last_warning and now - self.last_warning_time < 5:
            return
        self.last_warning, self.last_warning_time = reason, now
        if error:
            self.get_logger().error(reason)
            self.errors.publish(String(data="cup_detector: " + reason))
        else:
            self.get_logger().info(reason)

    def write_frame(self, rgb, depth, info):
        if not self.ready:
            return
        before = self.frames
        super().write_frame(rgb, depth, info)
        if self.frames != before:
            self.stamps.append((self.last_stamp / 1_000_000, rgb.header.stamp))

    def read_results(self):
        if self.worker.poll() is not None:
            raise RuntimeError(f"Cup detector exited with code {self.worker.returncode}")
        if self.ready and time.monotonic() - self.last_frame > 5:
            self.report("Missing depth-to-color TF" if self.waiting_for_tf and not self.frames
                        else "No synchronized RGB, aligned depth and CameraInfo")
        data = self.worker.stdout.read()
        if not data:
            return
        self.pending += data
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            if not line.startswith(b"{"):  # PyTorch may print startup notices.
                self.get_logger().info(line.decode(errors="replace"))
                continue
            self.handle_result(json.loads(line))

    def handle_result(self, row):
        status = row["status"]
        if status == "ready":
            self.ready = True
            self.last_frame = time.monotonic()
            self.get_logger().info("Detector ready, waiting for RGB-D")
            return
        if status != "detected":
            self.report(status, error=status in ("error", "stale_frame", "stale_pose", "invalid_pose"))
            return
        timestamp = row["timestamp_ms"]
        while self.stamps and self.stamps[0][0] < timestamp:
            self.stamps.popleft()
        if not self.stamps or self.stamps[0][0] != timestamp:
            return
        _, stamp = self.stamps.popleft()
        if not 0 <= time.time_ns() / 1_000_000 - timestamp <= MAX_AGE_MS:
            self.report("stale_frame")
            return
        try:
            msg = make_cup_pose(row, stamp)
        except (KeyError, TypeError, ValueError) as error:
            self.report(str(error))
            return
        self.poses.publish(msg)


def main():
    rclpy.init()
    node = None
    try:
        node = CupNode()
        node.start()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        if node is not None and rclpy.ok():
            node.report(str(error))
        else:
            print(error, file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.stop()
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
