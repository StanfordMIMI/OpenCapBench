import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from benchmarking import metrics


class MetricsCliTests(unittest.TestCase):
    def test_passes_both_roots_and_creates_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            pred = root / "my predictions"
            pred.mkdir()
            output = root / "new" / "reports"
            reference = root / "subject2/OpenSimData/Mocap/IK/squat.mot"
            prediction = pred / "subject2_Session0/OpenSimData/Kinematics/squat.mot"
            for path in (reference, prediction):
                path.parent.mkdir(parents=True)
                path.touch()

            columns = [
                "pelvis_tx", "pelvis_ty", "pelvis_tz", "knee_angle_l_beta",
                "knee_angle_r_beta", "mtp_angle_l", "mtp_angle_r",
                "knee_angle_l", "knee_angle_r", "lumbar_rotation",
            ]
            angles = pd.DataFrame({name: range(100) for name in columns})
            trials = {str(reference): angles, str(prediction): angles + 3}
            with patch.object(metrics, "mot_to_df", side_effect=trials.__getitem__):
                metrics.main([str(pred), "--gt-dir", str(root), "--output", str(output)])

            shifts = json.loads((output / "shifts.json").read_text())
            self.assertEqual(shifts["subject2"]["squat.mot"], [3, 97, 100])
            for suffix, expected in [("", 0), ("_no_shift", 3)]:
                report = output / f"my predictionsmean_rmses{suffix}.csv"
                values = pd.read_csv(report, index_col=0)
                self.assertEqual(values.loc["knee_angle"].iloc[0], expected)

    def test_defaults_to_the_prediction_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            pred = Path(tmp).resolve() / "predictions"
            pred.mkdir()
            with patch.object(metrics, "get_metrics") as evaluate:
                metrics.main([str(pred), "--gt-dir", tmp])
                evaluate.assert_called_once_with(tmp, str(pred), str(pred))

    def test_parent_of_link_selects_the_actual_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "data/subdir").mkdir(parents=True)
            pred = root / "data/model"
            pred.mkdir()
            (root / "model").mkdir()
            link = root / "redirect"
            try:
                link.symlink_to(root / "data/subdir", target_is_directory=True)
            except OSError as exc:
                self.skipTest(str(exc))

            with patch.object(metrics, "get_metrics") as evaluate:
                metrics.main([str(link / "../model") + os.sep, "--gt-dir", tmp])
                evaluate.assert_called_once_with(tmp, str(pred), str(pred))

    def test_linked_report_cannot_overwrite_an_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            pred = Path(tmp) / "model"
            pred.mkdir()
            source = pred / "walk.mot"
            source.write_text("angles")
            try:
                os.link(source, pred / "modelmean_rmses_no_shift.csv")
            except OSError as exc:
                self.skipTest(str(exc))

            with patch.object(metrics, "get_metrics") as evaluate:
                with patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
                    metrics.main([str(pred), "--gt-dir", tmp])
                self.assertEqual(exc.exception.code, 2)
                evaluate.assert_not_called()
            self.assertEqual(source.read_text(), "angles")
