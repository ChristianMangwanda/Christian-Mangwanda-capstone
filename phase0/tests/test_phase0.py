import csv
import importlib.util
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("run_phase0", ROOT / "phase0" / "src" / "run_phase0.py")
PHASE0 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PHASE0)


class Phase0Tests(unittest.TestCase):
    def test_source_metadata(self):
        self.assertEqual(PHASE0.source_metadata("aria_c_25_1"), ("ARIA", "aria_c_25", "ARIA:aria_c_25"))
        self.assertEqual(PHASE0.source_metadata("(0001)aria_d_26"), ("ARIA", "aria_d_26", "ARIA:aria_d_26"))
        self.assertEqual(PHASE0.source_metadata("im0103"), ("STARE", "", "STARE:im0103"))
        self.assertEqual(PHASE0.source_metadata("348"), ("RFMiD", "", "RFMiD:348"))

    def test_preprocessing_inclusive_crop_and_odd_padding(self):
        array = np.zeros((9, 7, 3), dtype=np.uint8)
        array[2:8, 1:6] = 200
        output, metadata = PHASE0.preprocess_image(Image.fromarray(array))
        self.assertEqual(output.size, (224, 224))
        self.assertEqual(metadata["crop_left"], 1)
        self.assertEqual(metadata["crop_right_inclusive"], 5)
        self.assertEqual(metadata["crop_top"], 2)
        self.assertEqual(metadata["crop_bottom_inclusive"], 7)
        self.assertEqual(metadata["crop_width"], 5)
        self.assertEqual(metadata["crop_height"], 6)

    def test_phase0_artifacts_when_present(self):
        cohort_path = ROOT / "phase0" / "artifacts" / "cohort.csv"
        inner_paths = [
            ROOT / "phase0" / "artifacts" / "inner" / f"outer_fold_{fold}_assignments.csv"
            for fold in range(1, 6)
        ]
        if not cohort_path.exists() or not all(path.exists() for path in inner_paths):
            self.skipTest("Final Phase 0 artifacts are not present yet")
        with cohort_path.open(newline="", encoding="utf-8") as handle:
            cohort = list(csv.DictReader(handle))
        self.assertEqual(len(cohort), 1489)
        self.assertEqual(len({row["image_id"] for row in cohort}), 1489)
        self.assertEqual(len({row["sha256"] for row in cohort}), 1489)
        for path in inner_paths:
            with path.open(newline="", encoding="utf-8") as handle:
                assignments = list(csv.DictReader(handle))
            self.assertEqual(sum(row["inner_role"] == "fit_pool" for row in assignments), 1044)


if __name__ == "__main__":
    unittest.main()
