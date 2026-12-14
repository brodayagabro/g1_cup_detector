"""Localize cup detections in the color camera and robot frames."""

import json

import numpy as np

from depth import InvalidDepth, surface_sample


def load_torso_calibration(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data.get("accepted") is not True or data.get("base_frame") != "torso_link"
            or data.get("camera_frame") != "camera_color_optical_frame"):
        raise ValueError("Expected accepted torso_link to camera_color_optical_frame calibration")
    matrix = np.asarray(data["T_base_camera_optical"], dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-3)):
        raise ValueError("Invalid camera calibration matrix")
    return matrix


def aligned_depth(frame, depth_to_color, boxes):
    """Align the portion of the point cloud that projects into the detections."""
    height, width = frame.rgb.shape[:2]
    depth = np.full(height * width, np.inf, dtype=np.float32)
    lo = (boxes[:, :2].min(axis=0) - 0.5) / [width, height]
    hi = (boxes[:, 2:].max(axis=0) + 0.5) / [width, height]
    uv = frame.uv
    projected = ((uv[:, 0] >= max(0, lo[0])) & (uv[:, 0] <= min(1, hi[0]))
                 & (uv[:, 1] >= max(0, lo[1])) & (uv[:, 1] <= min(1, hi[1])))
    points = frame.vertices[projected]
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)

    rotation = depth_to_color[:9].reshape((3, 3), order="F")
    vertices = points[valid] @ rotation.T + depth_to_color[9:]
    pixels = np.floor(uv[projected][valid] * [width, height] + 0.5).astype(np.intp)
    inside = (pixels[:, 0] < width) & (pixels[:, 1] < height) & (vertices[:, 2] > 0)
    vertices = vertices[inside]
    pixel_ids = pixels[inside, 1] * width + pixels[inside, 0]
    np.minimum.at(depth, pixel_ids, vertices[:, 2])
    return depth.reshape(height, width), pixel_ids, vertices


def localize(frame, detections, depth_to_color, base_from_color, settings, zone,
             color_profile=None):
    row = {"detected_2d": len(detections), "status": "no_cup"}
    if not detections:
        return row

    usable_boxes = [d.box for d in detections if len(d.box) == 4 and np.isfinite(d.box).all()]
    if not usable_boxes:
        row.update(status="no_depth", depth_rejections=["invalid_bbox"])
        return row
    if color_profile is None:
        depth, pixel_ids, vertices = aligned_depth(frame, depth_to_color, np.array(usable_boxes))
    else:
        depth = frame.depth_m
    candidates = []
    failures = []
    outside_zone = False

    for detection in detections:
        try:
            sample = surface_sample(depth, detection.box, settings, detection.mask)
        except InvalidDepth as exc:
            failures.append(str(exc))
            continue
        u, v = sample["pixel"]
        if color_profile is None:
            pixel_indices = np.flatnonzero(pixel_ids == v * depth.shape[1] + u)
            nearest = pixel_indices[np.argmin(vertices[pixel_indices, 2])]
            measured = vertices[nearest]
            camera_point = measured * (sample["depth_m"] / measured[2])
        else:
            camera_point = color_profile.deproject(u, v, sample["depth_m"])
        base_point = base_from_color[:3, :3] @ camera_point + base_from_color[:3, 3]
        if zone is not None and not np.all((zone[0] <= base_point) & (base_point <= zone[1])):
            outside_zone = True
            continue
        candidates.append((detection, base_point, sample))

    if not candidates:
        row["status"] = "outside_zone" if outside_zone else "no_depth"
        if failures:
            row["depth_rejections"] = failures
        return row

    if len(candidates) > 1:
        row["status"] = "multiple_cups"
        return row

    detection, base_point, sample = candidates[0]
    row.update(status="detected", xyz_m=base_point.tolist(), pixel=list(sample["pixel"]),
               label=detection.label, confidence=detection.confidence)
    return row
