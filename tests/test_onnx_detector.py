import unittest

import numpy as np

from onnx_detector import decode_segments, letterbox


class SegmentationOutputsTest(unittest.TestCase):
    def test_letterbox_and_unpad_return_original_mask_coordinates(self):
        image = np.zeros((32, 64, 3), dtype=np.uint8)
        image[:, :, 2] = 255
        data, gain, left, top = letterbox(image, (64, 64))
        self.assertEqual((gain, left, top), (1.0, 0, 16))
        np.testing.assert_array_equal(data[0, :, 16, 0], [1, 0, 0])
        self.assertAlmostEqual(float(data[0, 0, 0, 0]), 114 / 255, places=6)

        # [cx, cy, w, h, cup, bottle, mask coefficient] for three anchors.
        predictions = np.array([
            [26, 32, 20, 16, 0.9, 0.05, 2],
            [27, 32, 20, 16, 0.8, 0.05, 2],
            [53, 32, 14, 14, 0.7, 0.95, 2],
        ], dtype=np.float32).T[None]
        proto = np.ones((1, 1, 16, 16), dtype=np.float32)
        detected, = decode_segments(predictions, proto, image.shape[:2], gain, left, top,
                                     {0: "cup", 1: "bottle"}, 0.4)
        self.assertEqual(detected.label, "cup")
        self.assertEqual(detected.box, (16, 8, 36, 24))
        self.assertEqual(detected.mask.shape, (32, 64))
        self.assertEqual(int(detected.mask.sum()), 20 * 16)
        self.assertTrue(detected.mask[8, 16])
        self.assertFalse(detected.mask[8, 15])

    def test_keeps_overlapping_candidates_of_different_classes(self):
        predictions = np.array([
            [20, 20, 10, 10, 0.9, 0.1, 1],
            [20, 20, 10, 10, 0.1, 0.8, 1],
        ], dtype=np.float32).T[None]
        proto = np.ones((1, 1, 16, 16), dtype=np.float32)
        detected = decode_segments(predictions, proto, (64, 64), 1.0, 0, 0,
                                   {0: "cup", 1: "wine glass"}, 0.4)
        self.assertEqual([d.label for d in detected], ["cup", "wine glass"])
