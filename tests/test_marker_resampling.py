import unittest

import numpy as np

from pose import getUpsampledMarkers


class MarkerResamplingTests(unittest.TestCase):
    def test_one_second_trajectory_stops_at_last_frame(self):
        time = np.arange(31) / 30
        offsets = np.arange(6).reshape(3, 2, 1)
        samples = offsets + 2 * time
        result = getUpsampledMarkers(samples, 30)
        self.assertEqual(result.shape, (3, 2, 101))
        np.testing.assert_allclose(result, offsets + 2 * np.arange(101) / 100)

    def test_non_grid_endpoint_is_not_extrapolated(self):
        time = np.arange(10) / 29.97
        result = getUpsampledMarkers(time.reshape(1, 1, -1), 29.97)
        np.testing.assert_allclose(result[0, 0], np.arange(31) / 100)
        self.assertLessEqual(result[0, 0, -1], time[-1])

    def test_already_at_target_rate(self):
        samples = np.arange(3 * 2 * 30).reshape(3, 2, 30)
        np.testing.assert_array_equal(getUpsampledMarkers(samples, 100), samples)

    def test_single_frame_is_preserved(self):
        samples = np.arange(6).reshape(3, 2, 1)
        np.testing.assert_array_equal(getUpsampledMarkers(samples, 30), samples)

    def test_invalid_frame_rate(self):
        for rate in (0, -1, np.nan):
            with self.subTest(rate=rate):
                with self.assertRaisesRegex(ValueError, "frameRate"):
                    getUpsampledMarkers(np.ones((3, 1, 5)), rate)
