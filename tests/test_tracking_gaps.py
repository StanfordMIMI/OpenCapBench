import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, sosfiltfilt

from tracking import (
    filterKeypointsButterworth,
    synchronizeVideoKeypoints,
    synchronizeVideos,
)


class TrackingGapTests(unittest.TestCase):
    def test_missing_frame_does_not_corrupt_the_camera(self):
        # loadPklVideo returns NaN coordinates for a frame with no detection.
        points = np.full((2, 31, 2), 100.0)
        points[:, 15] = np.nan
        points[:, 16:] = 200
        scores = np.ones((2, 31))
        scores[:, 15] = 0
        result, confidence, _, _ = synchronizeVideoKeypoints(
            [points],
            [scores],
            filtFreqs={"default": 6},
            CameraDirectories={"Cam0": "."},
        )
        np.testing.assert_allclose(result[0][:, :15], 100)
        np.testing.assert_allclose(result[0][:, 16:], 200)
        np.testing.assert_array_equal(result[0][:, 15], 0)
        np.testing.assert_array_equal(confidence[0], scores)
        self.assertTrue(np.isnan(points[:, 15]).all())

    def test_nonfinite_coordinate_disables_only_that_observation(self):
        points = np.random.default_rng(42).normal(size=(3, 31, 2))
        points[0, 2, 1] = np.inf
        points[1] = np.nan
        scores = np.ones((3, 31))
        result, confidence, _, _ = synchronizeVideoKeypoints(
            [points],
            [scores],
            filtFreqs={"default": 6},
            CameraDirectories={"Cam0": "."},
        )
        expected = np.isfinite(points).all(axis=-1)
        np.testing.assert_array_equal(confidence[0], expected)
        np.testing.assert_array_equal(scores, 1)
        np.testing.assert_array_equal(result[0][~expected], 0)
        np.testing.assert_array_equal(result[0][0, :2], points[0, :2])
        sos = butter(2, 0.4, output="sos")
        for marker, start in [(0, 3), (2, 0)]:
            np.testing.assert_allclose(
                result[0][marker, start:],
                sosfiltfilt(sos, points[marker, start:], axis=0),
            )

    def test_short_clip_keeps_observations(self):
        points = np.arange(12.0).reshape(2, 3, 2)
        with self.assertWarnsRegex(UserWarning, "too short"):
            filtered = filterKeypointsButterworth(points, 6, 30)
        np.testing.assert_array_equal(filtered, points)

    @patch("tracking.cv2.VideoCapture")
    @patch("tracking.loadPklVideo")
    def test_unusable_trials_stop_before_triangulation(self, load, video):
        video.return_value.get.return_value = 30
        cameras = {"Cam0": ".", "Cam1": "."}
        poses = np.ones((2, 20, 2))
        scores = np.ones((2, 20))
        valid = (poses, scores)
        empty = (poses * np.nan, scores * 0)
        cases = [
            ([empty, empty], "No detections"),
            ([valid, empty], "two cameras"),
            ([valid, (poses * np.nan, scores)], "two cameras"),
            ([(poses[:, :1], scores[:, :1])] * 2, "two frames"),
        ]
        for axis in (0, 1):
            # Views never agree on the same marker, or never overlap in time.
            first = poses.copy()
            np.split(first, 2, axis=axis)[0][:] = np.nan
            other = np.flip(first, axis=axis)
            cases.append(([(first, scores), (other, scores)], "two cameras"))
        for i, (views, message) in enumerate(cases):
            with self.subTest(case=i):
                load.side_effect = views
                with self.assertRaisesRegex(ValueError, message):
                    synchronizeVideos(
                        cameras,
                        "test.avi",
                        None,
                        CamParamDict=cameras,
                        filtFreqs={"default": 6},
                        trialName="test",
                    )

        # An excluded camera does not define the synchronized duration.
        load.side_effect = [(poses[:, :1], scores[:, :1] * 0), valid, valid]
        cameras = {"Cam0": ".", "Cam1": ".", "Cam2": "."}
        points, confidence, *_ = synchronizeVideos(
            cameras,
            "test.avi",
            None,
            CamParamDict=cameras,
            filtFreqs={"default": 6},
            trialName="test",
        )
        self.assertEqual(points["Cam0"].shape, poses.shape)
        np.testing.assert_array_equal(confidence["Cam0"], 0)
