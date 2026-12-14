"""Exercise RGB-D ingestion and ROS publication with a deterministic model response."""

import io
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import Mock, patch

try:
    import rclpy
except ModuleNotFoundError as error:
    if error.name != "rclpy":
        raise
    raise unittest.SkipTest("Source ROS 2 Humble to run the ROS transport tests") from error

from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from cup_node import CupNode
from rgbd import Stream
from ros_rgbd_capture import CAMERA_INFO_TOPIC, COLOR_TOPIC, DEPTH_OPTICAL_FRAME, DEPTH_TOPIC


class CupNodeTest(unittest.TestCase):
    def setUp(self):
        # Keep test traffic away from the workcell even on a robot.
        args = ["--ros-args"]
        for i, topic in enumerate((COLOR_TOPIC, DEPTH_TOPIC, CAMERA_INFO_TOPIC,
                                   "cv/cup_pose", "cv/error", "/tf", "/tf_static")):
            args.extend(["-r", f"{topic}:=/cup_test_{os.getpid()}/t{i}"])
        rclpy.init(args=args)
        self.addCleanup(rclpy.try_shutdown)
        self.node = CupNode()
        self.addCleanup(self.node.destroy_node)
        self.received = []
        self.node.create_subscription(PointStamped, "cv/cup_pose", self.received.append, 1)

    def spin_until(self, predicate):
        deadline = time.monotonic() + 4
        while not predicate() and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        self.assertTrue(predicate())

    def test_from_camera_to_point(self):
        reader, writer = os.pipe()
        self.addCleanup(os.close, writer)
        output = io.BytesIO()
        worker = Mock(stdin=output, stdout=os.fdopen(reader, "rb"))
        worker.poll.return_value = None
        with patch("cup_node.subprocess.Popen", return_value=worker) as spawn:
            self.node.start()
            self.addCleanup(self.node.stop)
            command = spawn.call_args.args[0]
            root = Path(__file__).resolve().parents[1]
            self.assertEqual(Path(command[1]), root / "collect_acceptance.sh")
            self.assertEqual(Path(command[command.index("--model") + 1]),
                             root / "models/yoloe-11s-seg-six.onnx")
        frame = "camera_color_optical_frame"
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id = frame, DEPTH_OPTICAL_FRAME
        tf.transform.rotation.w = 1.0
        self.node.tf_buffer.set_transform_static(tf, "fixture")
        rgb = Image(width=4, height=2, encoding="rgb8", step=12, data=bytes(24))
        depth = Image(width=4, height=2, encoding="16UC1", step=8, data=b"\xf4\x01" * 8)
        info = CameraInfo(width=4, height=2, k=[4., 0., 2., 0., 4., 1., 0., 0., 1.])
        pubs = [(self.node.create_publisher(type(msg), topic, qos_profile_sensor_data), msg)
                for topic, msg in ((COLOR_TOPIC, rgb), (DEPTH_TOPIC, depth), (CAMERA_INFO_TOPIC, info))]
        self.node.write_frame(rgb, depth, info)
        self.assertFalse(output.getvalue())  # warm-up never blocks a ROS callback
        os.write(writer, b'{"status":"ready"}\n')
        self.spin_until(lambda: self.node.ready and self.node.points.get_subscription_count()
                        and all(p.get_subscription_count() for p, _ in pubs))
        stamp = self.node.get_clock().now().to_msg()
        for publisher, msg in pubs:
            msg.header.frame_id = frame
            msg.header.stamp = stamp
            publisher.publish(msg)
        self.spin_until(lambda: self.node.frames == 1)
        image, = Stream(io.BytesIO(output.getvalue()))
        self.assertAlmostEqual(image.depth_m[0, 0], 0.5)
        row = dict(status="detected", timestamp_ms=image.timestamp_ms,
                   frame_id="base_link", xyz_m=[0.35, -0.02, 0.18])
        payload = json.dumps(row).encode() + b"\n"
        os.write(writer, payload[:7])
        self.node.read_results()
        self.assertFalse(self.received)
        os.write(writer, payload[7:])
        self.spin_until(lambda: len(self.received) == 1)
        msg = self.received[0]
        self.assertEqual(msg.header.stamp, stamp)
        self.assertEqual(msg.header.frame_id, "base_link")
        self.assertEqual(set(msg.get_fields_and_field_types()), {"header", "point"})
        self.assertEqual([msg.point.x, msg.point.y, msg.point.z], row["xyz_m"])
        with patch.object(self.node.points, "publish") as publish:
            self.node.handle_result(row)
            publish.assert_not_called()

    def test_missing_ambiguous_stale_or_invalid_result(self):
        stamp = self.node.get_clock().now().to_msg()
        timestamp = time.time_ns() / 1e6
        row = dict(status="detected", timestamp_ms=timestamp,
                   frame_id="base_link", xyz_m=[0.35, -0.02, 0.18])
        with patch.object(self.node.points, "publish") as publish:
            for status in ("no_cup", "no_depth", "multiple_cups", "outside_zone",
                           "stale_pose", "waist_moving", "stale_frame"):
                self.node.stamps.append((timestamp, stamp))
                self.node.handle_result(dict(row, status=status))
            for change in (dict(frame_id="camera"), dict(xyz_m=[0.4, float("nan"), 0.1]),
                           dict(xyz_m=[1]), dict(timestamp_ms=timestamp - 2000)):
                sample = dict(row, **change)
                self.node.stamps.clear()
                self.node.stamps.append((sample["timestamp_ms"], stamp))
                self.node.handle_result(sample)
            publish.assert_not_called()
