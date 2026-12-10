import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from depth import DepthSettings, surface_sample
from detector import Detection
from g1_geometry import d435_from_color
from live_cup import MAX_AGE_MS, CameraUnavailable, input_stream, waist_sample
from localize import load_torso_calibration, localize
from rgbd import (CAPTURE_RETRY_EXIT, ColorProfile, Frame, Stream, write_aligned_frame,
                  write_aligned_header)


IDENTITY_EXTRINSICS = np.r_[np.eye(3).ravel(), np.zeros(3)].astype("<f4")
ROOT = Path(__file__).resolve().parents[1]


def fixture():
    column, row = np.meshgrid(np.arange(32), np.arange(32))
    pixels = np.column_stack((column.ravel(), row.ravel())).astype("<f4")
    cloud = np.column_stack(((pixels - 16) / 30, np.full(len(pixels), 0.7))).astype("<f4")
    return Frame(1796918400123.0, np.zeros((32, 32, 3), dtype=np.uint8), cloud, pixels / 32)


class CupServiceTest(unittest.TestCase):
    def test_reads_palm_capture_wire_format(self):
        frame = fixture()
        labels = (b"Intel RealSense D435I", b"sample")
        header = b"G1RGBD01" + struct.pack("<4I", 32, 32, 32, 32)
        header += b"".join(struct.pack("<I", len(label)) + label for label in labels)
        header += IDENTITY_EXTRINSICS.tobytes()
        data = (struct.pack("<d", frame.timestamp_ms) + frame.rgb.tobytes()
                + frame.vertices.tobytes() + frame.uv.tobytes())
        stream = Stream(io.BytesIO(header + data))
        self.assertEqual(stream.serial, "sample")
        self.assertEqual(len(list(stream)), 1)
        with self.assertRaisesRegex(ValueError, "Incomplete RGB-D"):
            list(Stream(io.BytesIO(header + data[:-1])))

    def test_valid_detection_has_measured_coordinate(self):
        frame = fixture()
        calibration = load_torso_calibration(ROOT / "calibration/keks.json")
        detection = Detection("cup", 0.9, (2, 2, 30, 30))
        result = localize(frame, [detection], IDENTITY_EXTRINSICS, calibration,
                          DepthSettings(), None)
        self.assertEqual(result["status"], "detected")
        self.assertEqual(result["pixel"], [16, 27])
        expected = calibration[:3, :3] @ [0, 11 / 30, 0.7] + calibration[:3, 3]
        np.testing.assert_allclose(result["xyz_m"], expected, atol=1e-6)

    def test_ros_aligned_depth_deprojects_in_color_frame(self):
        frame = fixture()
        profile = ColorProfile("camera_color_optical_frame",
                               (40., 0., 10., 0., 30., 10., 0., 0., 1.), (), "plumb_bob")
        raw = io.BytesIO()
        write_aligned_header(raw, 32, 32, profile)
        z = np.full((32, 32), 0.7, dtype=np.float32)
        write_aligned_frame(raw, frame.timestamp_ms, frame.rgb, z)
        raw.seek(0)
        stream = Stream(raw)
        self.assertEqual(stream.color_profile, profile)
        self.assertIsNone(stream.depth_to_color)
        aligned, = list(stream)
        np.testing.assert_array_equal(aligned.depth_m, z)

        detection = Detection("cup", 0.9, (2, 2, 30, 30))
        result = localize(aligned, [detection], stream.depth_to_color, np.eye(4),
                          DepthSettings(), None, color_profile=stream.color_profile)
        self.assertEqual(result["status"], "detected")
        self.assertEqual(result["pixel"], [16, 27])
        np.testing.assert_allclose(result["xyz_m"], [0.105, 17 * 0.7 / 30, 0.7], atol=1e-6)

    def test_ros_stream_carries_factory_extrinsics_for_nominal_mount(self):
        profile = ColorProfile("camera_color_optical_frame",
                               (40., 0., 10., 0., 30., 10., 0., 0., 1.), (), "plumb_bob")
        raw = io.BytesIO()
        extrinsics = IDENTITY_EXTRINSICS.copy()
        extrinsics[9:] = (0.015, 0, 0)
        write_aligned_header(raw, 32, 32, profile, extrinsics)
        raw.seek(0)
        stream = Stream(raw)
        np.testing.assert_array_equal(stream.depth_to_color, extrinsics)
        expected = [0.7, 0.015, 0.]
        np.testing.assert_allclose(d435_from_color(stream.depth_to_color) @ [0., 0., .7, 1.],
                                   [*expected, 1.], atol=1e-6)

    def test_multiple_valid_cups_return_no_coordinates(self):
        frame = fixture()
        detection = Detection("cup", 0.9, (2, 2, 30, 30))
        result = localize(frame, [detection, detection], IDENTITY_EXTRINSICS,
                          np.eye(4), DepthSettings(), None)
        self.assertEqual(result["status"], "multiple_cups")
        self.assertEqual(result["detected_2d"], 2)
        self.assertNotIn("xyz_m", result)

    def test_invalid_depth_is_reported_without_point(self):
        frame = fixture()
        frame.vertices.fill(0)
        detection = Detection("cup", 0.9, (2, 2, 30, 30))
        result = localize(frame, [detection], IDENTITY_EXTRINSICS, np.eye(4),
                          DepthSettings(), None)
        self.assertEqual(result["status"], "no_depth")
        self.assertEqual(result["detected_2d"], 1)
        self.assertNotIn("xyz_m", result)

    def test_depth_uses_the_full_width_of_the_bottom_band(self):
        depth = np.full((100, 100), 1.2, dtype=np.float32)
        depth[78:90, 5:95] = 0.5
        depth[78:90, 35:65] = 0.0

        sample = surface_sample(depth, (5, 10, 95, 90), DepthSettings())

        self.assertAlmostEqual(sample["depth_m"], 0.5)
        self.assertEqual(sample["valid_pixels"], 12 * 60)
        self.assertEqual(sample["pixel"], (65, 83))

    def test_old_frames_and_waist_motion_never_return_joints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "waist.json"
            stamp = 1796918400123.0
            self.assertEqual(waist_sample(path, stamp, MAX_AGE_MS + 1), ("stale_frame", None))
            row = dict(read_unix_ms=stamp, mode_machine=5, mode_pr=0,
                       waist_rad=[0.1, 0, 0], waist_speed_rad_s=[0.09, 0, 0])
            path.write_text(json.dumps(row), encoding="utf-8")
            self.assertEqual(waist_sample(path, stamp, 100), ("waist_moving", None))
            row["waist_speed_rad_s"] = [0, 0, 0]
            path.write_text(json.dumps(row), encoding="utf-8")
            status, joints = waist_sample(path, stamp, 100)
            self.assertIsNone(status)
            self.assertEqual(joints["waist_yaw_joint"], 0.1)
            self.assertIsNone(waist_sample(path, stamp + 1000, 0)[0])
            self.assertEqual(waist_sample(path, stamp + 1000, 1), ("stale_pose", None))
            self.assertEqual(waist_sample(path, stamp - 1001, 100), ("stale_pose", None))

    def test_selects_waist_sample_at_frame_time_and_checks_latest(self):
        stamp = 1796918400123.0
        frame_pose = dict(read_unix_ms=stamp, mode_machine=5, mode_pr=0,
                          waist_rad=[0.1, 0, 0], waist_speed_rad_s=[0, 0, 0])
        latest = dict(frame_pose, read_unix_ms=stamp + 300, waist_rad=[0.15, 0, 0],
                      history=[frame_pose])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "waist.json"
            path.write_text(json.dumps(latest), encoding="utf-8")
            status, joints = waist_sample(path, stamp, 320)
            self.assertIsNone(status)
            self.assertEqual(joints["waist_yaw_joint"], 0.1)
            latest["waist_speed_rad_s"] = [0.09, 0, 0]
            path.write_text(json.dumps(latest), encoding="utf-8")
            self.assertEqual(waist_sample(path, stamp, 320), ("waist_moving", None))

    def test_retryable_capture_can_end_before_header_or_after_frames(self):
        profile = ColorProfile("camera_color_optical_frame",
                               (40., 0., 10., 0., 30., 10., 0., 0., 1.), (), "plumb_bob")
        raw = io.BytesIO()
        frame = fixture()
        z = np.full((32, 32), 0.7, dtype=np.float32)
        write_aligned_header(raw, 32, 32, profile)
        write_aligned_frame(raw, frame.timestamp_ms, frame.rgb, z)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "frame").write_bytes(raw.getvalue())
            capture = folder / "capture"
            args = SimpleNamespace(capture=capture, backend="onnx", once=False, serial=None)
            for before_header in (True, False):
                with self.subTest(before_header=before_header):
                    send = '' if before_header else 'cat -- "$(dirname -- "$0")/frame"\n'
                    capture.write_text(f"#!/bin/sh\n{send}exit {CAPTURE_RETRY_EXIT}\n")
                    capture.chmod(0o755)
                    with self.assertRaises(CameraUnavailable):
                        with input_stream(args) as source:
                            frames = list(Stream(source))
                            self.assertEqual(len(frames), 1)
