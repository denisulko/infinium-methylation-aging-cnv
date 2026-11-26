"""End-to-End Illumina iScan Infinium Methylation QC, Epigenetic Clock & CNV Pipeline.

Processes raw binary Illumina IDAT v3 files (_Red.idat / _Grn.idat) + SampleSheet.csv:
  1. Physical BeadChip QC (Bisulfite Conversion I/II, Staining, Extension, Negative BG, Det-P)
  2. NOOB-style background subtraction & Type I/II Beta-value extraction: Beta = M / (M + U + 100)
  3. Epigenetic Clock (DNAmAge) & Epigenetic Age Acceleration (EAA) across 60 aging CpGs
  4. Tumor-Suppressor Promoter Hypermethylation Panel (MLH1, MGMT, BRCA1, CDKN2A, RASSF1, APC)
  5. Conumee-style Chromosomal CNV Segmentation from combined (M + U) log2 intensity ratios
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from idat_io import read_idat_v3

ROOT = Path(__file__).resolve().parents[1]

DRIVER_LOCI: list[tuple[str, str, int, int]] = [
    ("EGFR", "chr7", 50_000_000, 60_000_000),
    ("PTEN", "chr10", 80_000_000, 95_000_000),
    ("ERBB2 (HER2)", "chr17", 34_000_000, 45_000_000),
    ("TP53", "chr17", 1_000_000, 22_000_000),
    ("MYC", "chr8", 115_000_000, 140_000_000),
    ("CDKN2A", "chr9", 18_000_000, 28_000_000),
    ("SMAD4", "chr18", 40_000_000, 60_000_000),
]


def parse_illumina_samplesheet(path: Path) -> pd.DataFrame:
    """Parse the [Data] section of an Illumina iScan/GenomeStudio SampleSheet.csv."""
    lines = path.read_text(encoding="utf-8").splitlines()
    data_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("[Data]"):
            data_idx = idx + 1
            break
    if data_idx is None:
        return pd.read_csv(path)
    csv_text = "\n".join(lines[data_idx:])
    return pd.read_csv(io.StringIO(csv_text))


def evaluate_chip_qc_and_extract_signals(
    sample_row: pd.Series,
    idat_dir: Path,
    manifest_df: pd.DataFrame,
    controls_df: pd.DataFrame,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Read paired _Red.idat / _Grn.idat binaries, run physical QC, and return (Beta, TotalIntensity)."""
    sentrix_id = str(sample_row["Sentrix_ID"])
    sentrix_pos = str(sample_row["Sentrix_Position"])
    prefix = f"{sentrix_id}_{sentrix_pos}"

    red_idat = read_idat_v3(idat_dir / f"{prefix}_Red.idat")
    grn_idat = read_idat_v3(idat_dir / f"{prefix}_Grn.idat")

    addr_to_idx = {int(a): i for i, a in enumerate(red_idat.illumina_ids)}

    # --- 1. Physical Internal Control Metrics ---
    ctrl_means: dict[str, float] = {}
    neg_red_vals: list[float] = []
    neg_grn_vals: list[float] = []

    for ctype, grp in controls_df.groupby("control_type"):
        idxs = [addr_to_idx[int(a)] for a in grp["address"]]
        ch = str(grp["expected_channel"].iloc[0])
        if ch == "Red":
            ctrl_means[str(ctype)] = float(np.mean(red_idat.mean_intensities[idxs]))
        elif ch == "Grn":
            ctrl_means[str(ctype)] = float(np.mean(grn_idat.mean_intensities[idxs]))
        else:
            neg_red_vals.extend(red_idat.mean_intensities[idxs].astype(float).tolist())
            neg_grn_vals.extend(grn_idat.mean_intensities[idxs].astype(float).tolist())
            ctrl_means[str(ctype)] = float(np.mean(neg_red_vals + neg_grn_vals))

    bg_red = float(np.mean(neg_red_vals))
    bg_grn = float(np.mean(neg_grn_vals))
    bg_sd = max(float(np.std(neg_red_vals + neg_grn_vals)), 85.0)
    bg_mean = 0.5 * (bg_red + bg_grn)

    bs_conv_signal = 0.5 * (
        ctrl_means.get("BISULFITE_CONVERSION_I", 0.0) + ctrl_means.get("BISULFITE_CONVERSION_II", 0.0)
    )
    bs_conv_ratio = bs_conv_signal / max(bg_mean, 1.0)
    staining_signal = 0.5 * (
        ctrl_means.get("STAINING_DNP_HIGH", 0.0) + ctrl_means.get("STAINING_BIOTIN_HIGH", 0.0)
    )
    extension_signal = 0.5 * (
        ctrl_means.get("EXTENSION_A_T", 0.0) + ctrl_means.get("EXTENSION_C_G", 0.0)
    )

    # --- 2. Extract Methylated (M), Unmethylated (U), Bead Counts & Detection P-Values ---
    n_cpg = len(manifest_df)
    meth = np.zeros(n_cpg, dtype=np.float64)
    unmeth = np.zeros(n_cpg, dtype=np.float64)
    raw_total = np.zeros(n_cpg, dtype=np.float64)
    min_beads = np.zeros(n_cpg, dtype=np.int32)

    for i, r in manifest_df.iterrows():
        idx_a = addr_to_idx[int(r["address_a"])]
        if str(r["design_type"]) == "II":
            raw_m = float(grn_idat.mean_intensities[idx_a])
            raw_u = float(red_idat.mean_intensities[idx_a])
            raw_total[i] = raw_m + raw_u
            meth[i] = max(raw_m - bg_grn, 1.0)
            unmeth[i] = max(raw_u - bg_red, 1.0)
            min_beads[i] = int(min(grn_idat.n_beads[idx_a], red_idat.n_beads[idx_a]))
        else:
            idx_b = addr_to_idx[int(r["address_b"])]
            if str(r["color_channel"]) == "Grn":
                raw_u = float(grn_idat.mean_intensities[idx_a])
                raw_m = float(grn_idat.mean_intensities[idx_b])
                raw_total[i] = raw_m + raw_u
                unmeth[i] = max(raw_u - bg_grn, 1.0)
                meth[i] = max(raw_m - bg_grn, 1.0)
                min_beads[i] = int(min(grn_idat.n_beads[idx_a], grn_idat.n_beads[idx_b]))
            else:
                raw_u = float(red_idat.mean_intensities[idx_a])
                raw_m = float(red_idat.mean_intensities[idx_b])
                raw_total[i] = raw_m + raw_u
                unmeth[i] = max(raw_u - bg_red, 1.0)
                meth[i] = max(raw_m - bg_red, 1.0)
                min_beads[i] = int(min(red_idat.n_beads[idx_a], red_idat.n_beads[idx_b]))

    # Detection p-value against 2x negative background normal approximation
    det_p = 1.0 - stats.norm.cdf(raw_total, loc=2.0 * bg_mean, scale=np.sqrt(2.0) * bg_sd * 2.5)
    failed_detp_pct = float(np.mean(det_p > 0.01) * 100.0)
    low_bead_pct = float(np.mean(min_beads < 3) * 100.0)

    total_corrected = meth + unmeth
    median_intensity = float(np.median(total_corrected))
    beta_vals = meth / (total_corrected + 100.0)

    # Physical iScan QC Gate Evaluation
    qc_flags: list[str] = []
    if bs_conv_ratio < 10.0:
        qc_flags.append("LOW_BS_CONVERSION")
    if failed_detp_pct > 5.0:
        qc_flags.append("HIGH_FAILED_DETP")
    if low_bead_pct > 5.0:
        qc_flags.append("LOW_BEAD_COUNT")
    if median_intensity < 7500.0:
        qc_flags.append("LOW_FLUORESCENCE")

    qc_status = "FAIL" if qc_flags else "PASS"

    qc_record = {
        "Sample_Name": str(sample_row["Sample_Name"]),
        "Sample_Group": str(sample_row["Sample_Group"]),
        "Sentrix_ID": sentrix_id,
        "Sentrix_Position": sentrix_pos,
        "Chronological_Age": float(sample_row["Chronological_Age"]),
        "Sex": str(sample_row["Sex"]),
        "Negative_BG_Mean": round(bg_mean, 1),
        "Staining_Intensity": round(staining_signal, 1),
        "Extension_Intensity": round(extension_signal, 1),
        "BS_Conversion_Signal": round(bs_conv_signal, 1),
        "BS_Conversion_Ratio": round(bs_conv_ratio, 2),
        "Median_Total_Intensity": round(median_intensity, 1),
        "Failed_DetP_Pct": round(failed_detp_pct, 2),
        "Low_BeadCount_Pct": round(low_bead_pct, 2),
        "QC_Status": qc_status,
        "QC_Flags": ";".join(qc_flags) if qc_flags else "NONE",
    }
    return qc_record, beta_vals, total_corrected


def predict_epigenetic_age(beta_vec: np.ndarray, manifest_df: pd.DataFrame) -> float:
    """Predict biological DNAmAge from the 60 calibrated Epigenetic Clock CpGs."""
    clock_mask = (manifest_df["probe_category"] == "EPIGENETIC_CLOCK").values
    betas = beta_vec[clock_mask]
    slopes = manifest_df.loc[clock_mask, "clock_slope_per_yr"].values.astype(float)
    intercepts = manifest_df.loc[clock_mask, "clock_intercept"].values.astype(float)

    # Per-probe age estimates weighted by |slope|^2 (inverse variance weighting) with robust trimmed mean
    probe_ages = (betas - intercepts) / slopes
    weights = slopes ** 2
    # Trim extreme 10% outlier probes for Horvath-style robustness
    order = np.argsort(probe_ages)
    trim_k = max(1, int(0.10 * len(probe_ages)))
    keep = order[trim_k:-trim_k]
    est_age = float(np.average(probe_ages[keep], weights=weights[keep]))
    return round(est_age, 2)


def segment_chromosomal_cnvs(
    log2r_df: pd.DataFrame,
    pass_samples: list[str],
    window_size: int = 12,
) -> pd.DataFrame:
    """Detect chromosomal gains, losses, focal amplifications, and deep deletions via sliding-window segmentation."""
    segments: list[dict[str, object]] = []
    chrom_order = [f"chr{i}" for i in range(1, 23)]

    for sid in pass_samples:
        for chrom in chrom_order:
            sub = log2r_df[log2r_df["chrom"] == chrom].sort_values("pos").reset_index(drop=True)
            if len(sub) < window_size:
                continue
            vals = sub[sid].values.astype(float)
            # Smooth with rolling median to suppress single-probe technical noise
            smooth = pd.Series(vals).rolling(window=window_size, center=True, min_periods=5).median().values

            # Classify each probe state: AMP (>=0.90), GAIN (>=0.32), DEL (<=-0.90), LOSS (<=-0.32), NEUTRAL
            states: list[str] = []
            for v in smooth:
                if v >= 0.90:
                    states.append("FOCAL_AMP")
                elif v >= 0.32:
                    states.append("GAIN")
                elif v <= -0.90:
                    states.append("DEEP_DEL")
                elif v <= -0.32:
                    states.append("LOSS")
                else:
                    states.append("NEUTRAL")

            # Merge contiguous non-neutral runs of length >= 5 probes
            start_idx = None
            curr_state = "NEUTRAL"
            for i, st in enumerate(states + ["NEUTRAL"]):
                if st != curr_state:
                    if curr_state != "NEUTRAL" and start_idx is not None and (i - start_idx) >= 5:
                        seg_slice = sub.iloc[start_idx:i]
                        seg_start = int(seg_slice["pos"].min())
                        seg_end = int(seg_slice["pos"].max())
                        seg_mean = float(np.median(vals[start_idx:i]))

                        # Match known oncology driver genes overlapping segment
                        drivers = [
                            d_name
                            for d_name, d_chr, d_s, d_e in DRIVER_LOCI
                            if d_chr == chrom and not (seg_end < d_s or seg_start > d_e)
                        ]
                        segments.append(
                            {
                                "Sample_Name": sid,
                                "Chrom": chrom,
                                "Start_Mb": round(seg_start / 1e6, 2),
                                "End_Mb": round(seg_end / 1e6, 2),
                                "Span_Mb": round((seg_end - seg_start) / 1e6, 2),
                                "Num_Probes": int(i - start_idx),
                                "Median_Log2R": round(seg_mean, 3),
                                "CNV_Call": curr_state,
                                "Driver_Loci": ";".join(drivers) if drivers else "Arm/Regional",
                            }
                        )
                    curr_state = st
                    start_idx = i if st != "NEUTRAL" else None

    return pd.DataFrame(segments)


def run_full_pipeline(data_dir: Path, output_dir: Path) -> dict[str, object]:
    """Execute complete Infinium IDAT QC, Epigenetic Clock, Oncology Methylation & CNV pipeline."""
    samplesheet = parse_illumina_samplesheet(data_dir / "SampleSheet.csv")
    manifest_df = pd.read_csv(data_dir / "infinium_manifest.csv")
    controls_df = pd.read_csv(data_dir / "infinium_controls.csv")
    idat_dir = data_dir / "idat"

    qc_rows: list[dict[str, object]] = []
    beta_dict: dict[str, np.ndarray] = {}
    tot_int_dict: dict[str, np.ndarray] = {}

    for _, row in samplesheet.iterrows():
        qc_rec, beta_vec, tot_int = evaluate_chip_qc_and_extract_signals(row, idat_dir, manifest_df, controls_df)
        qc_rows.append(qc_rec)
        sid = str(row["Sample_Name"])
        beta_dict[sid] = beta_vec
        tot_int_dict[sid] = tot_int

    qc_df = pd.DataFrame(qc_rows)
    pass_df = qc_df[qc_df["QC_Status"] == "PASS"].copy().reset_index(drop=True)
    pass_samples = pass_df["Sample_Name"].tolist()

    # --- 3. Epigenetic Clock & Age Acceleration (EAA) on PASS samples ---
    dnam_ages = [predict_epigenetic_age(beta_dict[sid], manifest_df) for sid in pass_samples]
    pass_df["DNAmAge"] = dnam_ages
    pass_df["Delta_Age"] = (pass_df["DNAmAge"] - pass_df["Chronological_Age"]).round(2)

    # Fit linear age regression on Healthy Controls to compute residualized Epigenetic Age Acceleration (EAA)
    ctrl_sub = pass_df[pass_df["Sample_Group"] == "Healthy_Control"]
    slope_ctrl, intercept_ctrl = np.polyfit(ctrl_sub["Chronological_Age"], ctrl_sub["DNAmAge"], 1)
    pass_df["Expected_DNAmAge"] = (slope_ctrl * pass_df["Chronological_Age"] + intercept_ctrl).round(2)
    pass_df["EAA_Residual_Yrs"] = (pass_df["DNAmAge"] - pass_df["Expected_DNAmAge"]).round(2)

    # --- 4. Oncology Tumor-Suppressor Promoter Hypermethylation ---
    onco_genes = ["MLH1", "MGMT", "BRCA1", "CDKN2A", "RASSF1", "APC"]
    for gene in onco_genes:
        g_mask = ((manifest_df["probe_category"] == "ONCO_PROMOTER") & (manifest_df["gene"] == gene)).values
        pass_df[f"Promoter_{gene}_Beta"] = [round(float(np.mean(beta_dict[sid][g_mask])), 3) for sid in pass_samples]

    hyper_summary: list[str] = []
    for _, r in pass_df.iterrows():
        hits = [g for g in onco_genes if float(r[f"Promoter_{g}_Beta"]) >= 0.40]
        hyper_summary.append(";".join(hits) if hits else "NONE")
    pass_df["Hypermethylated_Promoters"] = hyper_summary

    # --- 5. Conumee-Style Chromosomal CNV Log2 Ratio & Segmentation ---
    # Median-normalize total intensities per sample to remove global scanner brightness drift
    norm_intensities = {
        sid: tot_int_dict[sid] / np.median(tot_int_dict[sid]) for sid in pass_samples
    }
    ctrl_ids = ctrl_sub["Sample_Name"].tolist()
    ref_profile = np.median(np.vstack([norm_intensities[sid] for sid in ctrl_ids]), axis=0)

    log2r_data: dict[str, object] = {
        "probe_id": manifest_df["probe_id"].values,
        "chrom": manifest_df["chrom"].values,
        "pos": manifest_df["pos"].values,
        "gene": manifest_df["gene"].values,
    }
    for sid in pass_samples:
        ratio = np.clip(norm_intensities[sid] / np.clip(ref_profile, 1e-4, None), 0.10, 8.0)
        log2r_data[sid] = np.round(np.log2(ratio), 4)

    log2r_df = pd.DataFrame(log2r_data)
    cnv_segments_df = segment_chromosomal_cnvs(log2r_df, pass_samples)

    # Count CNV events per sample and compute integrated Epigenetic + Oncology Risk Tier
    cnv_counts = cnv_segments_df["Sample_Name"].value_counts().to_dict() if not cnv_segments_df.empty else {}
    pass_df["CNV_Segments_Count"] = [int(cnv_counts.get(sid, 0)) for sid in pass_samples]

    risk_tiers: list[str] = []
    for _, r in pass_df.iterrows():
        if int(r["CNV_Segments_Count"]) > 0 or str(r["Hypermethylated_Promoters"]) != "NONE":
            risk_tiers.append("HIGH_ONCO_EPIGENETIC_RISK")
        elif float(r["EAA_Residual_Yrs"]) >= 5.0:
            risk_tiers.append("ACCELERATED_AGING_RISK")
        else:
            risk_tiers.append("BASELINE_LOW_RISK")
    pass_df["Clinical_Risk_Tier"] = risk_tiers

    # Save all outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    qc_df.to_csv(output_dir / "iscan_chip_qc_summary.csv", index=False)
    pass_df.to_csv(output_dir / "epigenetic_clock_and_onco_risk.csv", index=False)
    log2r_df.to_csv(output_dir / "cnv_probe_log2r.csv", index=False)
    cnv_segments_df.to_csv(output_dir / "cnv_segments_called.csv", index=False)

    # Compute summary statistics
    ctrl_sub = pass_df[pass_df["Sample_Group"] == "Healthy_Control"]
    ctrl_mae = float(np.mean(np.abs(ctrl_sub["Delta_Age"])))
    ctrl_r = float(np.corrcoef(ctrl_sub["Chronological_Age"], ctrl_sub["DNAmAge"])[0, 1])
    aging_sub = pass_df[pass_df["Sample_Group"] == "Accelerated_Aging"]
    tumor_sub = pass_df[pass_df["Sample_Group"] == "Oncology_Cohort"]

    _, pval_aging_eaa = stats.mannwhitneyu(
        aging_sub["EAA_Residual_Yrs"], ctrl_sub["EAA_Residual_Yrs"], alternative="greater"
    )

    summary = {
        "total_idat_pairs": int(len(qc_df)),
        "qc_pass_samples": int(len(pass_df)),
        "qc_fail_samples": int((qc_df["QC_Status"] == "FAIL").sum()),
        "failed_sample_ids": qc_df.loc[qc_df["QC_Status"] == "FAIL", "Sample_Name"].tolist(),
        "total_cpg_probes": int(len(manifest_df)),
        "control_clock_mae_yrs": round(ctrl_mae, 2),
        "control_clock_pearson_r": round(ctrl_r, 4),
        "mean_eaa_healthy_yrs": round(float(ctrl_sub["EAA_Residual_Yrs"].mean()), 2),
        "mean_eaa_accelerated_yrs": round(float(aging_sub["EAA_Residual_Yrs"].mean()), 2),
        "mean_eaa_oncology_yrs": round(float(tumor_sub["EAA_Residual_Yrs"].mean()), 2),
        "mannwhitney_eaa_pval": round(float(pval_aging_eaa), 5),
        "total_cnv_segments_detected": int(len(cnv_segments_df)),
    }
    (output_dir / "infinium_pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    summary = run_full_pipeline(args.data_dir, args.output_dir)
    print("Infinium IDAT Methylation Pipeline Complete:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
