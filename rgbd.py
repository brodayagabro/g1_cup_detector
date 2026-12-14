"""Read native point clouds and ROS-aligned images from capture subprocesses."""

from dataclasses import dataclass
import json
import struct
from threading import Condition, Thread

import numpy as np


MAX_AGE_MS = 1000
CAPTURE_RETRY_EXIT = 75  # EX_TEMPFAIL


class IncompleteStream(ValueError):
    pass


def read_exact(source, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = source.readinto(view)
        if not count:
            raise IncompleteStream("Incomplete RGB-D stream")
        view = view[count:]
    return data


@dataclass
class Frame:
    timestamp_ms: float
    rgb: np.ndarray
    vertices: np.ndarray
    uv: np.ndarray


@dataclass(frozen=True)
class ColorProfile:
    frame_id: str
    k: tuple
    d: tuple
    distortion_model: str

    def __post_init__(self):
        if (not self.frame_id or len(self.k) != 9 or not np.isfinite(self.k).all()
                or min(self.k[0], self.k[4]) <= 0):
            raise ValueError("Invalid color camera intrinsics")
        if not np.isfinite(self.d).all():
            raise ValueError("Invalid color distortion coefficients")
        if any(self.d):
            supported = {"plumb_bob": (4, 5), "rational_polynomial": (8, 12, 14)}
            if len(self.d) not in supported.get(self.distortion_model, ()):
                raise ValueError(f"Unsupported color distortion: {self.distortion_model}")

    def deproject(self, u, v, z):
        if any(self.d):
            import cv2
            pixel = np.array([[[u, v]]], dtype=float)
            k = np.array(self.k, dtype=float).reshape((3, 3))
            x, y = cv2.undistortPoints(pixel, k, np.array(self.d, dtype=float))[0, 0]
        else:
            x = (u - self.k[2]) / self.k[0]
            y = (v - self.k[5]) / self.k[4]
        return np.array([x * z, y * z, z])


@dataclass
class AlignedFrame:
    timestamp_ms: float
    rgb: np.ndarray
    depth_m: np.ndarray


ALIGNED_MAGIC = b"G1RGBD02"


def write_aligned_header(output, width, height, profile, depth_to_color=None):
    metadata = dict(vars(profile))
    if depth_to_color is not None:
        metadata["depth_to_color"] = validate_extrinsics(depth_to_color).tolist()
    metadata = json.dumps(metadata, allow_nan=False).encode("utf-8")
    output.write(ALIGNED_MAGIC + struct.pack("<3I", width, height, len(metadata)) + metadata)


def write_aligned_frame(output, timestamp_ms, rgb, depth_m):
    output.write(struct.pack("<d", timestamp_ms))
    output.write(memoryview(np.ascontiguousarray(rgb, dtype=np.uint8)).cast("B"))
    output.write(memoryview(np.ascontiguousarray(depth_m, dtype="<f4")).cast("B"))
    output.flush()


def validate_extrinsics(values):
    extrinsics = np.asarray(values, dtype=float)
    if extrinsics.shape != (12,) or not np.isfinite(extrinsics).all():
        raise ValueError("Invalid factory depth-to-color extrinsics")
    rotation = extrinsics[:9].reshape((3, 3), order="F")
    if (not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
        raise ValueError("Invalid factory depth-to-color rotation")
    return extrinsics


class Stream:
    def __init__(self, source):
        self.source = source
        magic = read_exact(source, 8)
        self.color_profile = None
        self.depth_to_color = None
        self.model = self.serial = None
        if magic == ALIGNED_MAGIC:
            self.width, self.height, size = struct.unpack("<3I", read_exact(source, 12))
            if not (0 < self.width <= 4096 and 0 < self.height <= 4096 and 0 < size <= 4096):
                raise ValueError("Invalid aligned RGB-D header")
            metadata = json.loads(read_exact(source, size))
            self.color_profile = ColorProfile(metadata["frame_id"], tuple(metadata["k"]),
                                              tuple(metadata["d"]), metadata["distortion_model"])
            if "depth_to_color" in metadata:
                self.depth_to_color = validate_extrinsics(metadata["depth_to_color"])
            return
        if magic != b"G1RGBD01":
            raise ValueError("Unknown RGB-D stream format")
        self.width, self.height, depth_width, depth_height = struct.unpack(
            "<4I", read_exact(source, 16)
        )
        if not all(0 < n <= 4096 for n in (self.width, self.height, depth_width, depth_height)):
            raise ValueError("Invalid RGB-D dimensions")
        self.count = depth_width * depth_height
        self.model, self.serial = self._label(), self._label()
        factory_extrinsics = np.frombuffer(read_exact(source, 48), dtype="<f4")
        self.depth_to_color = validate_extrinsics(factory_extrinsics)

    def _label(self):
        size, = struct.unpack("<I", read_exact(self.source, 4))
        if not 0 < size <= 256:
            raise ValueError("Invalid RGB-D header label")
        return read_exact(self.source, size).decode()

    def __iter__(self):
        while timestamp := self.source.read(8):
            if len(timestamp) < 8:
                timestamp += read_exact(self.source, 8 - len(timestamp))
            timestamp_ms, = struct.unpack("<d", timestamp)
            if not np.isfinite(timestamp_ms):
                raise ValueError("Invalid RGB-D timestamp")
            rgb = np.frombuffer(
                read_exact(self.source, self.width * self.height * 3), dtype=np.uint8
            ).reshape(self.height, self.width, 3)
            if self.color_profile is not None:
                depth = np.frombuffer(
                    read_exact(self.source, self.width * self.height * 4), dtype="<f4"
                ).reshape(self.height, self.width)
                yield AlignedFrame(timestamp_ms, rgb, depth)
                continue
            vertices = np.frombuffer(
                read_exact(self.source, self.count * 12), dtype="<f4"
            ).reshape(-1, 3)
            uv = np.frombuffer(
                read_exact(self.source, self.count * 8), dtype="<f4"
            ).reshape(-1, 2)
            yield Frame(timestamp_ms, rgb, vertices, uv)


def latest_frames(stream, timeout=6):
    """Keep one unread frame so inference never builds a queue of old frames."""
    condition = Condition()
    pending, ended, error = None, False, None

    def receive():
        nonlocal pending, ended, error
        try:
            for frame in stream:
                with condition:
                    pending = frame
                    condition.notify()
        except (OSError, ValueError) as exc:
            error = exc
        finally:
            with condition:
                ended = True
                condition.notify()

    Thread(target=receive, daemon=True).start()
    while True:
        with condition:
            if not condition.wait_for(lambda: pending is not None or ended, timeout=timeout):
                raise RuntimeError("RGB-D source stopped sending frames")
            frame, pending = pending, None
            if frame is None:
                if error is not None:
                    raise error
                return
        yield frame


def probe(source):
    stream = Stream(source)
    if stream.color_profile is None:
        profile = {"model": stream.model, "serial": stream.serial}
    else:
        profile = {"frame_id": stream.color_profile.frame_id, "source": "ros"}
    profile.update(rgb_size=[stream.width, stream.height],
                   depth_to_color=stream.depth_to_color.tolist()
                   if stream.depth_to_color is not None else None)
    counts = []
    for frame in stream:
        depth = frame.vertices[:, 2] if isinstance(frame, Frame) else frame.depth_m
        counts.append(int(np.count_nonzero(np.isfinite(depth) & (depth > 0))))
    print(json.dumps({"profile": profile, "frames": len(counts), "valid_depth_points": counts}))
    return 0 if counts and all(counts) else 1


if __name__ == "__main__":
    import sys

    try:
        sys.exit(probe(sys.stdin.buffer))
    except (OSError, ValueError, KeyError) as error:
        print(f"RGB-D probe: {error}", file=sys.stderr)
        sys.exit(1)
