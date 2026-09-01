import unittest

import cv2
import numpy as np

from bigjpg.core.processing import PostProcessParams, apply_post_processing, blend_restoration


class ProcessingTests(unittest.TestCase):
    def test_strength_zero_is_cubic_baseline(self):
        source = np.zeros((4, 5, 3), dtype=np.uint8)
        source[:, :, 2] = 100
        enhanced = np.full((8, 10, 3), 220, dtype=np.uint8)
        result = blend_restoration(source, enhanced, 0.0)
        expected = cv2.resize(source, (10, 8), interpolation=cv2.INTER_CUBIC)
        np.testing.assert_array_equal(result, expected)

    def test_strength_one_is_model_output(self):
        source = np.zeros((4, 5, 3), dtype=np.uint8)
        enhanced = np.full((8, 10, 3), 173, dtype=np.uint8)
        result = blend_restoration(source, enhanced, 1.0)
        np.testing.assert_array_equal(result, enhanced)

    def test_unsharp_does_not_brighten_constant_image(self):
        image = np.full((32, 32, 3), 120, dtype=np.uint8)
        result = apply_post_processing(image, PostProcessParams(sharpen=0.5))
        np.testing.assert_array_equal(result, image)

    def test_bloom_ignores_dark_image(self):
        image = np.full((32, 32, 3), 40, dtype=np.uint8)
        result = apply_post_processing(image, PostProcessParams(bloom=100))
        np.testing.assert_array_equal(result, image)

    def test_temperature_changes_red_and_blue_gains(self):
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        warm = apply_post_processing(image, PostProcessParams(temperature=20))
        self.assertLess(int(warm[0, 0, 0]), 100)
        self.assertGreater(int(warm[0, 0, 2]), 100)


if __name__ == "__main__":
    unittest.main()
