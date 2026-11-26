"""Unit tests for Illumina IDAT v3 Binary Parser, BeadChip QC, Epigenetic Clock & CNV Engine."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from idat_io import IdatRecord, read_idat_v3, write_idat_v3  # noqa: E402
from generate_infinium_idat import generate_cohort_idats  # noqa: E402
from run_methylation_pipeline import run_full_pipeline  # noqa: E402


class TestInfiniumMethylationPipeline(unittest.TestCase):
    """Validate binary IDAT v3 round-trip, physical QC quarantine, epigenetic clock & CNV calling."""

    def test_idat_v3_binary_write_and_read_roundtrip(self) -> None:
        """Writing and reading an Illumina IDAT v3 binary file must preserve arrays and metadata exactly."""
        with tempfile.TemporaryDirectory() as tmp:
            idat_path = Path(tmp) / "207419580042_R01C01_Grn.idat"
            rec = IdatRecord(
                illumina_ids=np.array([100001, 100002, 100003], dtype="<i4"),
                mean_intensities=np.array([12450, 320, 48900], dtype="<u2"),
                sd_intensities=np.array([210, 45, 520], dtype="<u2"),
                n_beads=np.array([15, 18, 12], dtype="<u1"),
                barcode="207419580042",
                chip_type="Infinium MethylationEPIC v2.0",
                sentrix_position="R01C01",
            )
            write_idat_v3(idat_path, rec)
            parsed = read_idat_v3(idat_path)

            np.testing.assert_array_equal(parsed.illumina_ids, rec.illumina_ids)
            np.testing.assert_array_equal(parsed.mean_intensities, rec.mean_intensities)
            np.testing.assert_array_equal(parsed.sd_intensities, rec.sd_intensities)
            np.testing.assert_array_equal(parsed.n_beads, rec.n_beads)
            self.assertEqual(parsed.barcode, "207419580042")
            self.assertEqual(parsed.sentrix_position, "R01C01")

    def test_end_to_end_qc_clock_and_cnv_detection(self) -> None:
        """End-to-end pipeline must quarantine QC_FAIL_01, accurately predict age, and call tumor CNVs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "raw"
            out_dir = tmp_path / "results"

            generate_cohort_idats(data_dir, seed=42)
            summary = run_full_pipeline(data_dir, out_dir)

            # Physical BeadChip QC must quarantine QC_FAIL_01
            self.assertEqual(summary["total_idat_pairs"], 16)
            self.assertEqual(summary["qc_pass_samples"], 15)
            self.assertEqual(summary["qc_fail_samples"], 1)
            self.assertIn("QC_FAIL_01", summary["failed_sample_ids"])

            # Epigenetic clock must fit healthy controls accurately & separate accelerated aging
            self.assertGreater(float(summary["control_clock_pearson_r"]), 0.96)
            self.assertLess(float(summary["control_clock_mae_yrs"]), 2.5)
            self.assertGreater(float(summary["mean_eaa_accelerated_yrs"]), 6.0)
            self.assertLess(float(summary["mannwhitney_eaa_pval"]), 0.01)

            # Conumee-style CNV segmentation must detect oncogenic chromosomal aberrations
            self.assertGreaterEqual(int(summary["total_cnv_segments_detected"]), 6)


if __name__ == "__main__":
    unittest.main()
