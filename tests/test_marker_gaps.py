import unittest

import numpy as np

from triangulation import spline3dPoints


class MarkerGapTests(unittest.TestCase):
    def test_short_gaps_use_only_observations_from_the_same_segment(self):
        # At 30 Hz the pipeline fills internal gaps shorter than six frames.
        mask = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0])
        confidence = mask[None, None, :].astype(float)
        position = 0.02 * np.arange(len(mask)) + 1
        position[10:] += 5
        samples = np.tile(position * mask, (3, 1, 1))
        original = samples.copy()
        expected = samples.copy()
        missing = [2, 11, 12]
        expected[:, 0, missing] = position[missing]

        result = spline3dPoints(samples, confidence, splineMaxFrames=6)

        np.testing.assert_allclose(result, expected)
        np.testing.assert_array_equal(samples, original)
        np.testing.assert_array_equal(confidence[0, 0], mask)

    def test_unobserved_and_single_observation_stay_unchanged(self):
        confidence = np.zeros((1, 2, 5))
        confidence[0, 1, 2] = 1
        samples = np.zeros((3, 2, 5))
        samples[:, 1, 2] = 3
        np.testing.assert_array_equal(spline3dPoints(samples, confidence), samples)
