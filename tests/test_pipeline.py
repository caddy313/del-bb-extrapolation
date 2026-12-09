"""End-to-end tests for Stage 1 (A/B matching) and Stage 2 (seed extrapolation)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from step1_match import run_step1
from del_extrapolate.extrapolate import run_extrapolation


class TestTwoStagePipeline(unittest.TestCase):
    def _write_demo_inputs(self, base: Path):
        fragments_csv = base / "fragments.csv"
        pd.DataFrame([
            {"pool": "A", "fragment_id": "A01", "smiles": "Nc1ccccc1"},
            {"pool": "A", "fragment_id": "A02", "smiles": "Nc1ccc(F)cc1"},
            {"pool": "B", "fragment_id": "B01", "smiles": "O=C(N)c1ccccc1"},
            {"pool": "B", "fragment_id": "B02", "smiles": "Cc1ccccc1C(=O)N"},
            {"pool": "B", "fragment_id": "B03", "smiles": "CCCCCCCCC(=O)N"},
        ]).to_csv(fragments_csv, index=False)

        library_csv = base / "library.csv"
        pd.DataFrame([
            {"Identifier": "A01_B02", "A": "A01", "B": "B02", "NSC": 18.5},  # High-read seed
            {"Identifier": "A01_B01", "A": "A01", "B": "B01", "NSC": 4.2},   # Low-read analog (should be rescued)
            {"Identifier": "A01_B03", "A": "A01", "B": "B03", "NSC": 2.0},   # Dissimilar low-read
            {"Identifier": "A02_B01", "A": "A02", "B": "B01", "NSC": 3.1},   # Dual-swap / fixB target
            {"Identifier": "A02_B02", "A": "A02", "B": "B02", "NSC": 1.5},
        ]).to_csv(library_csv, index=False)
        return fragments_csv, library_csv

    def test_step1_and_step2_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fragments_csv, library_csv = self._write_demo_inputs(base)

            pair_csv, pairs_df = run_step1(
                fragments_csv=fragments_csv,
                output_dir=base / "step1",
                workers=1,
            )
            self.assertTrue(pair_csv.is_file())
            self.assertTrue((base / "step1" / "fragment_conformers.sdf").is_file())
            # 1 pair in pool A + 3 pairs in pool B = 4 pairs
            self.assertEqual(len(pairs_df), 4)

            # Check A01-A02 and B01-B02 score well, and run Stage 2 (2-metric & 3-metric)
            lib_df = pd.read_csv(library_csv)
            summary_2m, _, _, rescued_2m = run_extrapolation(
                pairs_df, lib_df, base / "step2_2m",
                shape_min=0.80, pharm_min=0.75, density_min=0.0, seed_min_read=10.0,
            )
            self.assertGreaterEqual(summary_2m["deduplicated_low_read_candidates"], 1)
            self.assertIn("A01_B01", set(rescued_2m["target_id"]))
            self.assertNotIn("A01_B03", set(rescued_2m["target_id"]))

            # Inject synthetic density scores and verify 3-metric gating
            pairs_df["density_score"] = 0.95
            summary_3m, _, _, rescued_3m = run_extrapolation(
                pairs_df, lib_df, base / "step2_3m",
                shape_min=0.80, pharm_min=0.75, density_min=0.90, seed_min_read=10.0,
            )
            self.assertEqual(summary_3m["cutoffs"]["density_min"], 0.90)
            self.assertIn("A01_B01", set(rescued_3m["target_id"]))

    def test_cli_two_step_and_unified(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fragments_csv, library_csv = self._write_demo_inputs(base)

            subprocess.run(
                [sys.executable, str(ROOT / "step1_match.py"),
                 "--fragments-csv", str(fragments_csv),
                 "--output-dir", str(base / "cli_step1"),
                 "--workers", "1"],
                check=True,
            )
            subprocess.run(
                [sys.executable, str(ROOT / "step2_extrapolate.py"),
                 "--pair-scores", str(base / "cli_step1" / "bb_pair_scores.csv.gz"),
                 "--library-csv", str(library_csv),
                 "--output-dir", str(base / "cli_step2"),
                 "--shape-min", "0.80", "--pharm-min", "0.75", "--density-min", "0.0"],
                check=True,
            )
            summary = json.loads((base / "cli_step2" / "summary.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(summary["deduplicated_low_read_candidates"], 1)

            subprocess.run(
                [sys.executable, str(ROOT / "run_pipeline.py"),
                 "--fragments-csv", str(fragments_csv),
                 "--library-csv", str(library_csv),
                 "--output-dir", str(base / "cli_unified"),
                 "--workers", "1",
                 "--shape-min", "0.80", "--pharm-min", "0.75", "--density-min", "0.0"],
                check=True,
            )
            self.assertTrue((base / "cli_unified" / "step2_extrapolation" / "rescued_candidates.csv").is_file())


if __name__ == "__main__":
    unittest.main()
