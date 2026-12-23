import unittest
from src.data_gen import generate_hide_panel
from src.qc_pipeline import LeatherDefectDetector


class TestLeatherQC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clean_refs = [
            generate_hide_panel(seed=1 + i, num_scratches=0, num_pinholes=0, num_stains=0)[0]
            for i in range(3)
        ]
        cls.detector = LeatherDefectDetector(z_threshold=4.2, min_area_px=18).fit_clean_reference(clean_refs)

    def test_clean_hide_grades_a(self):
        img, _, _ = generate_hide_panel(seed=99, num_scratches=0, num_pinholes=0, num_stains=0)
        res = self.detector.inspect(img)
        self.assertGreaterEqual(res.usable_yield_pct, 96.0)
        self.assertIn("Grade A", res.grade)

    def test_defective_hide_flags_defects(self):
        img, _, _ = generate_hide_panel(seed=205, num_scratches=2, num_pinholes=3, num_stains=1)
        res = self.detector.inspect(img)
        self.assertGreaterEqual(res.defect_count, 3)
        self.assertLess(res.usable_yield_pct, 96.0)


if __name__ == "__main__":
    unittest.main()
