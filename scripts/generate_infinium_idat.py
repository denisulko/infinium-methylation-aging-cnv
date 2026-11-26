"""Simulate an Illumina iScan Infinium MethylationEPIC v2.0 BeadChip Cohort (Binary IDAT v3).

Generates:
  - data/raw/SampleSheet.csv           (Standard Illumina GenomeStudio/iScan manifest)
  - data/raw/infinium_manifest.csv     (1,600 CpG probes [Type I & II] + 32 Internal Control probes)
  - data/raw/idat/*_{Red,Grn}.idat     (32 genuine binary IDAT v3 files across two 8-sample BeadChips)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from idat_io import IdatRecord, write_idat_v3

ROOT = Path(__file__).resolve().parents[1]

# Approximate GRCh38 chromosome lengths (Mb) for realistic genome-wide CNV tiling
CHROM_LENGTHS_MB: dict[str, int] = {
    "chr1": 249, "chr2": 242, "chr3": 198, "chr4": 190, "chr5": 182,
    "chr6": 171, "chr7": 159, "chr8": 145, "chr9": 138, "chr10": 134,
    "chr11": 135, "chr12": 133, "chr13": 114, "chr14": 107, "chr15": 102,
    "chr16": 90, "chr17": 83, "chr18": 80, "chr19": 59, "chr20": 64,
    "chr21": 47, "chr22": 51,
}

AGING_CLOCK_GENES = [
    "ELOVL2", "FHL2", "KLF14", "TRIM59", "PENK", "EDARADD",
    "SST", "C1orf132", "ASPA", "ITGA2B", "PDE4C", "OTUD7A",
]

ONCO_PROMOTER_GENES = [
    ("MLH1", "chr3", 37_034_841),
    ("MGMT", "chr10", 129_467_183),
    ("BRCA1", "chr17", 43_125_364),
    ("CDKN2A", "chr9", 21_974_826),
    ("RASSF1", "chr3", 50_340_855),
    ("APC", "chr5", 112_737_888),
]


def build_infinium_manifest(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the 1,600-CpG probe manifest (Type I & Type II) and 32 Illumina internal control probes."""
    cpg_rows: list[dict[str, object]] = []
    addr_cursor = 10_000_000
    cpg_idx = 1

    # 1. 60 Epigenetic Clock CpGs (known Elastic-Net weights + baseline intercepts)
    for i in range(60):
        gene = AGING_CLOCK_GENES[i % len(AGING_CLOCK_GENES)]
        chrom = f"chr{(i % 22) + 1}"
        pos = int(rng.integers(5_000_000, max(6_000_000, CHROM_LENGTHS_MB[chrom] * 1_000_000 - 2_000_000)))
        design = "I" if i % 4 == 0 else "II"
        color = "Grn" if (design == "I" and i % 8 == 0) else ("Red" if design == "I" else "Both")
        # Direction of methylation drift with age: half hypermethylate (e.g., ELOVL2), half hypomethylate (e.g., EDARADD)
        direction = 1.0 if i % 2 == 0 else -1.0
        slope_per_year = round(float(direction * rng.uniform(0.0045, 0.0095)), 5)
        intercept_age0 = round(float(rng.uniform(0.10, 0.25) if direction > 0 else rng.uniform(0.68, 0.85)), 4)

        addr_a = addr_cursor
        addr_cursor += 1
        addr_b = addr_cursor if design == "I" else -1
        if design == "I":
            addr_cursor += 1

        cpg_rows.append(
            {
                "probe_id": f"cg{cpg_idx:08d}",
                "chrom": chrom,
                "pos": pos,
                "gene": gene,
                "design_type": design,
                "color_channel": color,
                "address_a": addr_a,
                "address_b": addr_b,
                "probe_category": "EPIGENETIC_CLOCK",
                "clock_slope_per_yr": slope_per_year,
                "clock_intercept": intercept_age0,
            }
        )
        cpg_idx += 1

    # 2. 24 Oncology Tumor-Suppressor Promoter CpGs (4 CpG island probes per gene)
    for gene, chrom, tss in ONCO_PROMOTER_GENES:
        for offset in (-420, -180, 90, 260):
            design = "I" if offset < 0 else "II"
            color = "Grn" if design == "I" else "Both"
            addr_a = addr_cursor
            addr_cursor += 1
            addr_b = addr_cursor if design == "I" else -1
            if design == "I":
                addr_cursor += 1
            cpg_rows.append(
                {
                    "probe_id": f"cg{cpg_idx:08d}",
                    "chrom": chrom,
                    "pos": tss + offset,
                    "gene": gene,
                    "design_type": design,
                    "color_channel": color,
                    "address_a": addr_a,
                    "address_b": addr_b,
                    "probe_category": "ONCO_PROMOTER",
                    "clock_slope_per_yr": 0.0,
                    "clock_intercept": 0.08,
                }
            )
            cpg_idx += 1

    # 3. 1,516 Genome-Wide CNV & Methylation Backbone Probes distributed proportionally across chr1-chr22
    total_mb = sum(CHROM_LENGTHS_MB.values())
    remaining = 1600 - len(cpg_rows)
    chrom_list = list(CHROM_LENGTHS_MB.keys())
    allocations = [max(25, int(round(remaining * CHROM_LENGTHS_MB[c] / total_mb))) for c in chrom_list]
    diff = remaining - sum(allocations)
    allocations[0] += diff

    for chrom, n_chr in zip(chrom_list, allocations):
        positions = np.sort(rng.integers(1_500_000, CHROM_LENGTHS_MB[chrom] * 1_000_000 - 1_500_000, size=n_chr))
        for p in positions:
            design = "I" if rng.random() < 0.18 else "II"
            color = ("Grn" if rng.random() < 0.5 else "Red") if design == "I" else "Both"
            addr_a = addr_cursor
            addr_cursor += 1
            addr_b = addr_cursor if design == "I" else -1
            if design == "I":
                addr_cursor += 1
            # Bimodal beta baseline (typical mammalian methylome: unmethylated CGI + methylated gene body)
            base_beta = float(rng.beta(1.2, 8.0)) if rng.random() < 0.45 else float(rng.beta(8.0, 1.5))
            cpg_rows.append(
                {
                    "probe_id": f"cg{cpg_idx:08d}",
                    "chrom": chrom,
                    "pos": int(p),
                    "gene": "INTERGENIC",
                    "design_type": design,
                    "color_channel": color,
                    "address_a": addr_a,
                    "address_b": addr_b,
                    "probe_category": "GENOME_BACKBONE",
                    "clock_slope_per_yr": 0.0,
                    "clock_intercept": round(base_beta, 4),
                }
            )
            cpg_idx += 1

    # 4. 32 Illumina iScan Internal Control Probes
    control_specs = [
        ("STAINING_DNP_HIGH", "Red", 4),
        ("STAINING_BIOTIN_HIGH", "Grn", 4),
        ("EXTENSION_A_T", "Red", 4),
        ("EXTENSION_C_G", "Grn", 4),
        ("HYBRIDIZATION_HIGH", "Grn", 4),
        ("BISULFITE_CONVERSION_I", "Grn", 4),
        ("BISULFITE_CONVERSION_II", "Red", 4),
        ("NEGATIVE_BACKGROUND", "Both", 4),
    ]
    ctrl_rows: list[dict[str, object]] = []
    for ctype, expected_ch, count in control_specs:
        for k in range(1, count + 1):
            ctrl_rows.append(
                {
                    "control_id": f"CTRL_{ctype}_{k}",
                    "control_type": ctype,
                    "expected_channel": expected_ch,
                    "address": addr_cursor,
                }
            )
            addr_cursor += 1

    return pd.DataFrame(cpg_rows), pd.DataFrame(ctrl_rows)


def get_cnv_multiplier(sample_id: str, chrom: str, pos: int) -> float:
    """Return total DNA copy-number intensity multiplier (1.0 = diploid 2n) for oncology CNV simulation."""
    if sample_id == "TUMOR_01":
        # Glioblastoma-like: chr7 gain (+0.58 log2R), focal EGFR amp (chr7:55Mb), chr10 loss (-0.62 log2R)
        if chrom == "chr7":
            if 50_000_000 <= pos <= 60_000_000:
                return 2.75  # Focal EGFR amplification (~5.5 copies)
            return 1.50  # Whole chr7 trisomy
        if chrom == "chr10":
            return 0.64  # Whole chr10 monosomy / PTEN loss
    elif sample_id == "TUMOR_02":
        # HER2+ Breast-like: focal ERBB2 amp (chr17q12: 35-44Mb), chr17p loss (TP53: <22Mb)
        if chrom == "chr17":
            if pos < 22_000_000:
                return 0.66  # chr17p deletion (TP53)
            if 34_000_000 <= pos <= 45_000_000:
                return 2.95  # Focal ERBB2 (HER2) amplification
        if chrom == "chr8" and pos > 55_000_000:
            return 1.48  # chr8q gain
    elif sample_id == "TUMOR_03":
        # MSI-H Colorectal-like: chr8q gain (MYC), chr18q loss (SMAD4)
        if chrom == "chr8" and pos > 55_000_000:
            return 1.46
        if chrom == "chr18" and pos > 20_000_000:
            return 0.67
    elif sample_id == "TUMOR_04":
        # NSCLC-like: focal CDKN2A homozygous deletion (chr9:18-26Mb), chr3p loss (<90Mb)
        if chrom == "chr9" and 18_000_000 <= pos <= 28_000_000:
            return 0.42  # Focal CDKN2A deep deletion
        if chrom == "chr3" and pos < 90_000_000:
            return 0.68  # chr3p loss
    return 1.0


def generate_cohort_idats(output_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Create manifest, Illumina SampleSheet.csv, and 32 binary IDAT v3 files (16 Red + 16 Grn)."""
    rng = np.random.default_rng(seed)
    cpg_df, ctrl_df = build_infinium_manifest(rng)

    output_dir.mkdir(parents=True, exist_ok=True)
    idat_dir = output_dir / "idat"
    idat_dir.mkdir(parents=True, exist_ok=True)

    cpg_df.to_csv(output_dir / "infinium_manifest.csv", index=False)
    ctrl_df.to_csv(output_dir / "infinium_controls.csv", index=False)

    # Collect all unique bead addresses written to every IDAT file
    all_addresses: list[int] = []
    for _, r in cpg_df.iterrows():
        all_addresses.append(int(r["address_a"]))
        if int(r["address_b"]) > 0:
            all_addresses.append(int(r["address_b"]))
    all_addresses.extend(ctrl_df["address"].astype(int).tolist())
    addr_arr = np.array(all_addresses, dtype="<i4")
    addr_to_idx = {int(a): i for i, a in enumerate(all_addresses)}

    # 16 samples across two 8-sample EPIC v2.0 BeadChips
    sample_specs = [
        # Chip 1: 207419580042
        ("CTRL_01", "Healthy_Control", "207419580042", "R01C01", 28, "F", -0.8, {}),
        ("CTRL_02", "Healthy_Control", "207419580042", "R02C01", 36, "M", 1.1, {}),
        ("CTRL_03", "Healthy_Control", "207419580042", "R03C01", 44, "F", -1.4, {}),
        ("CTRL_04", "Healthy_Control", "207419580042", "R04C01", 52, "M", 0.6, {}),
        ("CTRL_05", "Healthy_Control", "207419580042", "R05C01", 61, "F", -0.5, {}),
        ("CTRL_06", "Healthy_Control", "207419580042", "R06C01", 69, "M", 1.5, {}),
        ("AGING_01", "Accelerated_Aging", "207419580042", "R07C01", 39, "M", 8.4, {}),
        ("AGING_02", "Accelerated_Aging", "207419580042", "R08C01", 47, "F", 10.6, {}),
        # Chip 2: 207419580043
        ("AGING_03", "Accelerated_Aging", "207419580043", "R01C01", 55, "M", 7.8, {}),
        ("AGING_04", "Accelerated_Aging", "207419580043", "R02C01", 62, "F", 11.9, {}),
        ("AGING_05", "Accelerated_Aging", "207419580043", "R03C01", 49, "M", 9.2, {}),
        ("TUMOR_01", "Oncology_Cohort", "207419580043", "R04C01", 58, "M", 9.8, {"MGMT": 0.72, "CDKN2A": 0.48}),
        ("TUMOR_02", "Oncology_Cohort", "207419580043", "R05C01", 46, "F", 7.4, {"BRCA1": 0.69, "RASSF1": 0.55}),
        ("TUMOR_03", "Oncology_Cohort", "207419580043", "R06C01", 64, "M", 11.2, {"MLH1": 0.76, "CDKN2A": 0.62, "APC": 0.54}),
        ("TUMOR_04", "Oncology_Cohort", "207419580043", "R07C01", 53, "F", 6.5, {"RASSF1": 0.71, "APC": 0.64}),
        ("QC_FAIL_01", "QC_Failed_Chip", "207419580043", "R08C01", 50, "M", 0.0, {}),
    ]

    sample_rows: list[dict[str, object]] = []
    for sid, group, sentrix_id, sentrix_pos, chrono_age, sex, true_eaa, hyper_genes in sample_specs:
        is_qc_fail = sid == "QC_FAIL_01"
        bio_age = chrono_age + true_eaa

        red_mean = np.zeros(len(addr_arr), dtype=np.float64)
        grn_mean = np.zeros(len(addr_arr), dtype=np.float64)
        red_sd = rng.uniform(140, 380, size=len(addr_arr))
        grn_sd = rng.uniform(140, 380, size=len(addr_arr))
        n_beads = rng.integers(10, 24, size=len(addr_arr)).astype(np.uint8)

        # Simulate background fluorescence (elevated in QC_FAIL_01)
        bg_level = 1650.0 if is_qc_fail else 320.0
        base_signal = 4200.0 if is_qc_fail else 14500.0

        # Populate CpG probe signals
        for _, r in cpg_df.iterrows():
            cat = str(r["probe_category"])
            if cat == "EPIGENETIC_CLOCK":
                target_beta = float(r["clock_intercept"]) + float(r["clock_slope_per_yr"]) * bio_age
                target_beta += float(rng.normal(0.0, 0.018))
            elif cat == "ONCO_PROMOTER":
                gene = str(r["gene"])
                if gene in hyper_genes:
                    target_beta = hyper_genes[gene] + float(rng.normal(0.0, 0.03))
                else:
                    target_beta = float(r["clock_intercept"]) + float(rng.normal(0.0, 0.025))
            else:
                target_beta = float(r["clock_intercept"]) + float(rng.normal(0.0, 0.035))

            if is_qc_fail:
                # Incomplete bisulfite conversion pushes unmethylated probes artificially high + massive noise
                target_beta = 0.50 + float(rng.normal(0.0, 0.22))

            beta = float(np.clip(target_beta, 0.015, 0.985))
            cnv_mult = get_cnv_multiplier(sid, str(r["chrom"]), int(r["pos"]))
            tot_intensity = base_signal * cnv_mult * float(rng.normal(1.0, 0.075))
            meth_sig = tot_intensity * beta
            unmeth_sig = tot_intensity * (1.0 - beta)

            idx_a = addr_to_idx[int(r["address_a"])]
            if str(r["design_type"]) == "II":
                # Type II: single bead address -> Grn = Methylated, Red = Unmethylated
                grn_mean[idx_a] = bg_level + meth_sig
                red_mean[idx_a] = bg_level + unmeth_sig
            else:
                # Type I: address_a = Unmethylated bead, address_b = Methylated bead (same color channel)
                idx_b = addr_to_idx[int(r["address_b"])]
                if str(r["color_channel"]) == "Grn":
                    grn_mean[idx_a] = bg_level + unmeth_sig
                    grn_mean[idx_b] = bg_level + meth_sig
                    red_mean[idx_a] = bg_level * 0.9
                    red_mean[idx_b] = bg_level * 0.9
                else:
                    red_mean[idx_a] = bg_level + unmeth_sig
                    red_mean[idx_b] = bg_level + meth_sig
                    grn_mean[idx_a] = bg_level * 0.9
                    grn_mean[idx_b] = bg_level * 0.9

        # Inject bead dropout & failed detection probes in QC_FAIL_01
        if is_qc_fail:
            fail_mask = rng.random(len(addr_arr)) < 0.16
            red_mean[fail_mask] = bg_level * rng.uniform(0.7, 1.15, size=int(fail_mask.sum()))
            grn_mean[fail_mask] = bg_level * rng.uniform(0.7, 1.15, size=int(fail_mask.sum()))
            n_beads[fail_mask] = rng.integers(1, 3, size=int(fail_mask.sum())).astype(np.uint8)

        # Populate 32 Illumina iScan Internal Control Probes
        for _, cr in ctrl_df.iterrows():
            idx = addr_to_idx[int(cr["address"])]
            ctype = str(cr["control_type"])
            if ctype == "NEGATIVE_BACKGROUND":
                red_mean[idx] = bg_level * float(rng.uniform(0.85, 1.15))
                grn_mean[idx] = bg_level * float(rng.uniform(0.85, 1.15))
            elif ctype in {"BISULFITE_CONVERSION_I", "BISULFITE_CONVERSION_II"}:
                sig = 2800.0 if is_qc_fail else 19500.0
                if str(cr["expected_channel"]) == "Grn":
                    grn_mean[idx] = sig * float(rng.uniform(0.92, 1.08))
                    red_mean[idx] = bg_level
                else:
                    red_mean[idx] = sig * float(rng.uniform(0.92, 1.08))
                    grn_mean[idx] = bg_level
            elif str(cr["expected_channel"]) == "Grn":
                sig = 9500.0 if is_qc_fail else 24000.0
                grn_mean[idx] = sig * float(rng.uniform(0.92, 1.08))
                red_mean[idx] = bg_level
            else:
                sig = 9200.0 if is_qc_fail else 23500.0
                red_mean[idx] = sig * float(rng.uniform(0.92, 1.08))
                grn_mean[idx] = bg_level

        red_u16 = np.clip(red_mean, 1, 65500).astype("<u2")
        grn_u16 = np.clip(grn_mean, 1, 65500).astype("<u2")
        red_sd_u16 = np.clip(red_sd, 1, 10000).astype("<u2")
        grn_sd_u16 = np.clip(grn_sd, 1, 10000).astype("<u2")

        prefix = f"{sentrix_id}_{sentrix_pos}"
        write_idat_v3(
            idat_dir / f"{prefix}_Red.idat",
            IdatRecord(addr_arr, red_u16, red_sd_u16, n_beads, sentrix_id, "Infinium MethylationEPIC v2.0", sentrix_pos),
        )
        write_idat_v3(
            idat_dir / f"{prefix}_Grn.idat",
            IdatRecord(addr_arr, grn_u16, grn_sd_u16, n_beads, sentrix_id, "Infinium MethylationEPIC v2.0", sentrix_pos),
        )

        sample_rows.append(
            {
                "Sample_Name": sid,
                "Sample_Group": group,
                "Chronological_Age": chrono_age,
                "Sex": sex,
                "Sentrix_ID": sentrix_id,
                "Sentrix_Position": sentrix_pos,
            }
        )

    # Write standard Illumina iScan SampleSheet.csv with [Header] and [Data] blocks
    ss_df = pd.DataFrame(sample_rows)
    header_lines = [
        "[Header]",
        "Investigator Name,Denis Ulko",
        "Project Name,Infinium_EPIC_Aging_Oncology_Cohort",
        "Experiment Name,iScan_BeadChip_Run_01",
        "Assay,Infinium MethylationEPIC v2.0",
        "Scanner,Illumina iScan System",
        "",
        "[Data]",
    ]
    csv_body = ss_df.to_csv(index=False)
    (output_dir / "SampleSheet.csv").write_text("\n".join(header_lines) + "\n" + csv_body, encoding="utf-8")
    return ss_df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    ss_df = generate_cohort_idats(args.output_dir, seed=args.seed)
    print(f"Generated Illumina SampleSheet.csv ({len(ss_df)} samples across 2 BeadChips) and 32 binary IDAT v3 files -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
