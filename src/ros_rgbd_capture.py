#!/usr/bin/python3
"""Read synchronized RGB-D topics in system ROS Python and write G1RGBD02."""

import argparse
import sys
import time

import message_filters
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from rgbd import (CAPTURE_RETRY_EXIT, ColorProfile, validate_extrinsics,
                  write_aligned_frame, write_aligned_header)


COLOR_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
CAMERA_INFO_TOPIC = "/camera/camera/aligned_depth_to_color/camera_info"
DEPTH_OPTICAL_FRAME = "camera_depth_optical_frame"


def unpack_image(msg, dtype, channels=1):
    if not (0 < msg.width <= 4096 and 0 < msg.height <= 4096):
        raise ValueError("Invalid ROS image dimensions")
    dtype = np.dtype(dtype).newbyteorder(">" if msg.is_bigendian else "<")
    row_size = msg.width * channels * dtype.itemsize
    if msg.step < row_size or len(msg.data) != msg.step * msg.height:
        raise ValueError("Invalid ROS image stride or buffer size")
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
    shape = (msg.height, msg.width)
    if channels != 1:
        shape += (channels,)
    return np.ascontiguousarray(rows[:, :row_size]).view(dtype).reshape(shape)


def aligned_images(rgb, depth, info):
    if not rgb.header.frame_id or not (
        rgb.header.frame_id == depth.header.frame_id == info.header.frame_id
    ):
        raise ValueError("RGB, aligned depth and CameraInfo must share the optical frame")
    if (depth.width, depth.height) != (rgb.width, rgb.height) or (
        info.width, info.height
    ) != (rgb.width, rgb.height):
        raise ValueError("RGB, aligned depth and CameraInfo dimensions disagree")
    if info.binning_x > 1 or info.binning_y > 1 or info.roi.x_offset or info.roi.y_offset:
        raise ValueError("Cropped or binned CameraInfo requires adjusted intrinsics")
    if rgb.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"Unsupported RGB encoding: {rgb.encoding}")
    image = unpack_image(rgb, "u1", 3)
    if rgb.encoding == "bgr8":
        image = image[:, :, ::-1]
    if depth.encoding == "16UC1":
        depth_m = unpack_image(depth, "u2").astype(np.float32) * np.float32(0.001)
    elif depth.encoding == "32FC1":
        depth_m = unpack_image(depth, "f4")
    else:
        raise ValueError(f"Unsupported depth encoding: {depth.encoding}")
    profile = ColorProfile(info.header.frame_id, tuple(info.k), tuple(info.d),
                           info.distortion_model)
    return image, depth_m, profile


def depth_to_color_from_tf(transform):
    q = transform.rotation
    xyz = np.array([q.x, q.y, q.z], dtype=float)
    norm = np.linalg.norm([q.x, q.y, q.z, q.w])
    if not np.isfinite(norm) or not np.isclose(norm, 1.0, atol=1e-3):
        raise ValueError("Invalid depth-to-color quaternion")
    x, y, z = xyz / norm
    w = q.w / norm
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = (2 * w * w - 1) * np.eye(3) + 2 * np.outer([x, y, z], [x, y, z]) + 2 * w * cross
    t = transform.translation
    return validate_extrinsics(np.r_[rotation.ravel(order="F"), [t.x, t.y, t.z]])


class RgbdCapture(Node):
    def __init__(self, output, node_name="g1_cup_rgbd_capture"):
        super().__init__(node_name)
        self.output = output
        self.frames = 0
        self.last_frame = time.monotonic()
        self.profile = None
        self.size = None
        self.last_stamp = 0
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.waiting_for_tf = False
        # Keep a few arrivals while Python handles the other RGB-D topics.
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscribers = [
            message_filters.Subscriber(self, msg, topic, qos_profile=qos)
            for msg, topic in ((Image, COLOR_TOPIC), (Image, DEPTH_TOPIC),
                               (CameraInfo, CAMERA_INFO_TOPIC))
        ]
        self.sync = message_filters.ApproximateTimeSynchronizer(
            self.subscribers, queue_size=10, slop=0.03
        )
        self.sync.registerCallback(self.write_frame)

    def write_frame(self, rgb, depth, info):
        now = time.monotonic()
        if self.frames and now - self.last_frame < 0.2:
            return
        stamp = rgb.header.stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if stamp_ns <= self.last_stamp:
            return
        if self.profile is None:
            try:
                optical_tf = self.tf_buffer.lookup_transform(
                    rgb.header.frame_id, DEPTH_OPTICAL_FRAME, Time()
                )
            except TransformException:
                self.waiting_for_tf = True
                return
            extrinsics = depth_to_color_from_tf(optical_tf.transform)
        image, depth_m, profile = aligned_images(rgb, depth, info)
        size = (rgb.width, rgb.height)
        if self.profile is None:
            write_aligned_header(self.output, *size, profile, extrinsics)
            self.profile, self.size = profile, size
        elif (profile, size) != (self.profile, self.size):
            raise ValueError("Camera profile changed; restart capture with the new profile")
        write_aligned_frame(self.output, stamp_ns / 1_000_000, image, depth_m)
        self.frames += 1
        self.last_stamp, self.last_frame = stamp_ns, now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=int, nargs="?", default=0,
                        help="Number of frames, or 0 for continuous capture")
    parser.add_argument("serial", nargs="?", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.frames < 0:
        parser.error("frames must be non-negative")
    if args.serial:
        parser.error("Select the camera serial in the ROS RealSense driver")
    rclpy.init(args=[])
    capture = RgbdCapture(sys.stdout.buffer)
    try:
        while rclpy.ok() and (args.frames == 0 or capture.frames < args.frames):
            rclpy.spin_once(capture, timeout_sec=0.2)
            deadline = 5 if capture.frames else 12
            if time.monotonic() - capture.last_frame > deadline:
                if capture.waiting_for_tf and not capture.frames:
                    reason = ("No static TF camera_depth_optical_frame → color optical frame. "
                              "Start the RealSense driver with publish_tf:=true.")
                else:
                    reason = ("No synchronized messages on "
                              f"{COLOR_TOPIC}, {DEPTH_TOPIC}, {CAMERA_INFO_TOPIC}")
                print(f"ROS RGB-D capture: {reason}", file=sys.stderr)
                return CAPTURE_RETRY_EXIT
    except (BrokenPipeError, KeyboardInterrupt, ExternalShutdownException):
        return 0
    except (ValueError, RuntimeError) as error:
        print(f"ROS RGB-D capture: {error}", file=sys.stderr)
        return 1
    finally:
        capture.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
