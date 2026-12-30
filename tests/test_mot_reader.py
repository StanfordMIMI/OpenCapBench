import tempfile
import unittest
from pathlib import Path

import pandas as pd

from benchmarking.metrics import mot_to_df


class MotReaderTests(unittest.TestCase):
    def read_motion(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "walk.mot"
            path.write_text("walk\ninDegrees=yes\nendheader\ntime\tknee_angle_r\n" + data)
            return mot_to_df(path)

    def test_numeric_time_and_coordinates(self):
        frame = self.read_motion("0.00\t-4.2\n0.01\t1.25e1\n")
        self.assertEqual(frame.index.name, "time")
        self.assertEqual(list(frame.index), [0.0, 0.01])
        self.assertEqual(frame["knee_angle_r"].tolist(), [-4.2, 12.5])

    def test_missing_coordinates_are_numeric_nan(self):
        frame = self.read_motion("0.00  NaN\n0.01  7.5\n")
        self.assertTrue(pd.isna(frame.iloc[0, 0]))
        self.assertEqual(frame["knee_angle_r"].mean(), 7.5)

    def test_malformed_coordinate_identifies_the_file(self):
        with self.assertRaisesRegex(ValueError, r"walk\.mot"):
            self.read_motion("0.00\tbroken\n")


if __name__ == "__main__":
    unittest.main()
