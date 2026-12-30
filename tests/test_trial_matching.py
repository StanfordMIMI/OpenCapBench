import tempfile
import unittest
from pathlib import Path

from benchmarking.metrics import build_exercises_dict


class TrialMatchingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.gt = Path(temp.name) / "gt"
        self.pred = Path(temp.name) / "pred"
        self.create(self.gt / "subject2/OpenSimData/Mocap/IK/walk.mot")
        self.create(self.gt / "subject3/OpenSimData/Mocap/IK/walk.mot")

    def create(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return str(path)

    def test_partial_run_with_unrelated_predictions(self):
        walk = self.create(self.pred / "subject2_Session1/OpenSimData/Kinematics/walk.mot")
        self.create(self.pred / "subject99_Session0/OpenSimData/Kinematics/walk.mot")
        self.create(self.pred / "subject3_Session0/OpenSimData/Kinematics/drop.mot")
        with self.assertWarns(UserWarning) as warning:
            trials = build_exercises_dict(self.gt, self.pred)
        self.assertEqual(trials["subject2"]["walk.mot"]["predicted"], walk)
        self.assertNotIn("predicted", trials["subject3"]["walk.mot"])
        self.assertNotIn("subject99", trials)
        self.assertIn("subject99_Session0", str(warning.warning))
        self.assertIn("drop.mot", str(warning.warning))

    def test_no_pairs_reports_both_directories(self):
        with self.assertRaises(ValueError) as error:
            build_exercises_dict(self.gt, self.pred)
        self.assertIn(str(self.gt), str(error.exception))
        self.assertIn(str(self.pred), str(error.exception))

    def test_ambiguous_trials_cannot_overwrite_each_other(self):
        for session in ("Session0", "Session1"):
            self.create(self.pred / f"subject2_{session}/OpenSimData/Kinematics/walk.mot")
        with self.assertRaisesRegex(ValueError, "walk.mot") as error:
            build_exercises_dict(self.gt, self.pred)
        self.assertIn("Session0", str(error.exception))
        self.assertIn("Session1", str(error.exception))

    def test_two_subjects_can_share_a_trial_name(self):
        for subject in ("subject2", "subject3"):
            self.create(self.pred / f"{subject}_Session1/OpenSimData/Kinematics/walk.mot")
        trials = build_exercises_dict(self.gt, self.pred)
        for subject in ("subject2", "subject3"):
            self.assertIn(subject, trials[subject]["walk.mot"]["predicted"])
