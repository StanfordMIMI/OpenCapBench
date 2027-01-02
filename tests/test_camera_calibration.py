import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from calibration import getCameraParameters


class CameraCalibrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.session = Path(temp.name).resolve()
        self.metadata = {
            "checkerBoard": {
                "black2BlackCornersWidth_n": 11,
                "black2BlackCornersHeight_n": 8,
                "squareSideLength_mm": 60,
            },
            "iphoneModel": {"Cam0": "phone", "Cam1": "phone", "Cam2": "phone"},
        }
        self.dirs = [self.session / "Videos" / f"Cam{i}" for i in range(3)]
        for folder in self.dirs:
            folder.mkdir(parents=True)
        for i in (0, 2):
            self.save(i, {"id": i})

    def save(self, index, params):
        path = self.dirs[index] / "cameraIntrinsicsExtrinsics.pickle"
        path.write_bytes(pickle.dumps(params))

    def test_absent_camera_file_never_reuses_previous_parameters(self):
        for dirs in (self.dirs, self.dirs[1:] + self.dirs[:1]):
            with patch("calibration.glob.glob", return_value=list(map(str, dirs))):
                params, _ = getCameraParameters(self.metadata, self.session)
            self.assertEqual(
                params, {"Cam0": {"id": 0}, "Cam1": None, "Cam2": {"id": 2}}
            )

    def test_relative_session_and_unselected_camera(self):
        relative = os.path.relpath(self.session)
        (self.session / "Videos" / "CameraNotes.txt").touch()
        params, paths = getCameraParameters(self.metadata, relative, ["Cam0", "Cam2"])
        self.assertEqual(params["Cam2"], {"id": 2})
        self.assertEqual(Path(paths["Cam0"]).resolve(), self.dirs[0].resolve())

    def test_selected_camera_must_have_its_own_parameters(self):
        for selected in (["all"], ["Cam0", "Cam1"]):
            with self.assertRaisesRegex(ValueError, "Cam1.*cameraIntrinsicsExtrinsics"):
                getCameraParameters(self.metadata, self.session, selected)
        self.save(1, None)
        with self.assertRaisesRegex(ValueError, "Cam1"):
            getCameraParameters(self.metadata, self.session, ["all"])

    def test_missing_directory_names_requested_camera(self):
        with self.assertRaisesRegex(ValueError, "Cam3"):
            getCameraParameters(self.metadata, self.session, ["Cam0", "Cam3"])

    def test_empty_camera_set(self):
        for selected in ([], ["all"]):
            with self.assertRaisesRegex(ValueError, "No cameras"):
                getCameraParameters(self.metadata, self.session / "absent", selected)
