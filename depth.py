"""Cup depth filtering adapted from g1_cup_detection (see NOTICE.md)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthSettings:
    min_m: float = 0.15
    max_m: float = 3.0
    minimum_pixels: int = 20
    min_valid_fraction: float = 0.6
    roi_fraction: float = 0.3
    max_roi_size_px: int = 31
    max_mad_m: float = 0.015
    max_spread_m: float = 0.06
    mask_erosion_px: int = 2

    def __post_init__(self):
        numbers = [self.min_m, self.max_m, self.min_valid_fraction,
                   self.roi_fraction, self.max_mad_m, self.max_spread_m]
        if (not np.isfinite(numbers).all() or not 0 < self.min_m < self.max_m
                or not 0 < self.min_valid_fraction <= 1
                or not 0 < self.roi_fraction <= 1
                or min(self.minimum_pixels, self.max_roi_size_px) < 1
                or self.mask_erosion_px < 0 or min(self.max_mad_m, self.max_spread_m) <= 0):
            raise ValueError('Invalid depth quality settings')


class InvalidDepth(ValueError):
    """No reliable surface depth for this detection."""


def surface_sample(depth, box, settings, mask=None):
    """Robust depth inside a small central ROI, restricted to an instance mask.

    Dense background behind transparent glass can still pass these checks.
    Missing depth is never interpolated or replaced with a constant.
    """
    if depth.ndim != 2:
        raise ValueError('Expected a 2D metric depth image')
    h, w = depth.shape
    if len(box) != 4 or not np.isfinite(box).all():
        raise InvalidDepth('invalid_bbox')
    x1, y1, x2, y2 = map(float, box)
    if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
        raise InvalidDepth('bbox_outside_image')
    # Clip before choosing the central region of the visible detection.
    x1, y1, x2, y2 = max(0., x1), max(0., y1), min(float(w), x2), min(float(h), y2)
    cx, cy = (x1+x2)/2, (y1+y2)/2
    rw = max(1, min(settings.max_roi_size_px, int((x2-x1)*settings.roi_fraction)))
    rh = max(1, min(settings.max_roi_size_px, int((y2-y1)*settings.roi_fraction)))
    left, top = max(0, int(cx-rw/2)), max(0, int(cy-rh/2))
    right, bottom = min(w, left+rw), min(h, top+rh)
    region = depth[top:bottom, left:right]
    allowed = np.ones(region.shape, dtype=bool)
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError('Instance mask and depth dimensions disagree')
        mask = np.asarray(mask, dtype=np.uint8)
        if settings.mask_erosion_px:
            import cv2
            width = 2*settings.mask_erosion_px+1
            mask = cv2.erode(mask, np.ones((width, width), dtype=np.uint8))
        allowed = mask[top:bottom, left:right].astype(bool)
    area = int(allowed.sum())
    if area < settings.minimum_pixels:
        raise InvalidDepth('insufficient_object_pixels')
    good = allowed & np.isfinite(region) & (region >= settings.min_m) & (region <= settings.max_m)
    values = region[good]
    fraction = float(values.size/area)
    if values.size < settings.minimum_pixels or fraction < settings.min_valid_fraction:
        raise InvalidDepth('insufficient_valid_depth')
    median = float(np.median(values))
    mad = float(np.median(np.abs(values-median)))
    spread = float(np.percentile(values, 90)-np.percentile(values, 10))
    if mad > settings.max_mad_m or spread > settings.max_spread_m:
        raise InvalidDepth('mixed_or_noisy_depth')
    inliers = good & (np.abs(region-median) <= max(0.002, 3*mad))
    rows, cols = np.nonzero(inliers)
    if len(rows) < settings.minimum_pixels:
        raise InvalidDepth('insufficient_depth_inliers')
    nearest = np.argmin((cols+left-cx)**2+(rows+top-cy)**2)
    u, v = int(cols[nearest]+left), int(rows[nearest]+top)
    return dict(pixel=(u, v), depth_m=median,
                valid_fraction=fraction, mad_m=mad, spread_m=spread,
                valid_pixels=int(values.size), inlier_pixels=int(len(rows)))
