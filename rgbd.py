"""Read the G1RGBD01 stream produced by the RealSense capture process."""

from dataclasses import dataclass
import struct
from threading import Condition, Thread

import numpy as np


def read_exact(source, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = source.readinto(view)
        if not count:
            raise ValueError("Incomplete RGB-D stream")
        view = view[count:]
    return data


@dataclass
class Frame:
    timestamp_ms: float
    rgb: np.ndarray
    vertices: np.ndarray
    uv: np.ndarray


class Stream:
    def __init__(self, source):
        self.source = source
        if read_exact(source, 8) != b"G1RGBD01":
            raise ValueError("Unknown RGB-D stream format")
        self.width, self.height, depth_width, depth_height = struct.unpack(
            "<4I", read_exact(source, 16)
        )
        if not all(0 < n <= 4096 for n in (self.width, self.height, depth_width, depth_height)):
            raise ValueError("Invalid RGB-D dimensions")
        self.count = depth_width * depth_height
        self.model, self.serial = self._label(), self._label()
        self.depth_to_color = np.frombuffer(read_exact(source, 48), dtype="<f4")
        rotation = self.depth_to_color[:9].reshape((3, 3), order="F")
        if (not np.isfinite(self.depth_to_color).all()
                or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3)):
            raise ValueError("Invalid factory depth-to-color extrinsics")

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
            vertices = np.frombuffer(
                read_exact(self.source, self.count * 12), dtype="<f4"
            ).reshape(-1, 3)
            uv = np.frombuffer(
                read_exact(self.source, self.count * 8), dtype="<f4"
            ).reshape(-1, 2)
            yield Frame(timestamp_ms, rgb, vertices, uv)


def latest_frames(stream):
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
            if not condition.wait_for(lambda: pending is not None or ended, timeout=6):
                raise RuntimeError("RGB-D source stopped sending frames")
            frame, pending = pending, None
            if frame is None:
                if error is not None:
                    raise error
                return
        yield frame
