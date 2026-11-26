"""Generate 300 DPI Publication-Quality Figures for Infinium IDAT QC, Epigenetic Clock & CNV.

Produces three diagnostic figures in results/:
  1. iscan_beadchip_qc.png               — Illumina iScan physical QC (BS conversion, fluorescence & Det-P)
  2. epigenetic_clock_and_promoters.png  — DNAmAge clock, EAA acceleration & tumor-suppressor methylation heatmap
  3. conumee_cnv_profiles.png            — Genome-wide chr1-chr22 Conumee-style CNV profiles (TUMOR_01 & TUMOR_02)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

GROUP_COLORS = {
    "Healthy_Control": "#16a34a",
    "Accelerated_Aging": "#f59e0b",
    "Oncology_Cohort": "#dc2626",
    "QC_Failed_Chip": "#64748b",
}


def plot_iscan_qc(qc_df: pd.DataFrame, output_path: Path) -> None:
    """Plot 2-panel Illumina iScan physical BeadChip QC metrics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)

    # Panel A: Bisulfite Conversion Ratio vs. Median Total Fluorescence Intensity
    for status, color, marker in [("PASS", "#16a34a", "o"), ("FAIL", "#dc2626", "X")]:
        sub = qc_df[qc_df["QC_Status"] == status]
        if sub.empty:
            continue
        ax1.scatter(
            sub["Median_Total_Intensity"] / 1000.0,
            sub["BS_Conversion_Ratio"],
            color=color,
            marker=marker,
            s=115 if status == "FAIL" else 85,
            edgecolors="#0f172a",
            linewidths=0.8,
            label=f"iScan QC {status} (n={len(sub)})",
            zorder=3,
        )

    fail_row = qc_df[qc_df["QC_Status"] == "FAIL"].iloc[0]
    ax1.annotate(
        f"{fail_row['Sample_Name']}\n({fail_row['Sentrix_ID']}_{fail_row['Sentrix_Position']})\nBS Ratio={fail_row['BS_Conversion_Ratio']:.1f}, Fail DetP={fail_row['Failed_DetP_Pct']:.1f}%",
        xy=(float(fail_row["Median_Total_Intensity"]) / 1000.0, float(fail_row["BS_Conversion_Ratio"])),
        xytext=(24, 18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#f87171", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9),
    )

    ax1.axvline(7.5, color="#dc2626", linestyle="--", lw=1.2, label="Min Fluorescence Gate (7.5k AU)")
    ax1.axhline(10.0, color="#ea580c", linestyle=":", lw=1.2, label="Min BS Conversion Ratio (10.0x)")
    ax1.set_xlabel("Median Probe Total Intensity (M + U, x1000 AU)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Bisulfite Conversion Signal / Negative BG Ratio", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Illumina iScan Bisulfite Conversion & Signal Integrity", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xlim(1.0, 17.5)
    ax1.set_ylim(-2, 72)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Failed Detection P-Value % & Low Bead Count % across BeadChip Positions
    x = np.arange(len(qc_df))
    w = 0.36
    ax2.bar(
        x - w / 2,
        qc_df["Failed_DetP_Pct"],
        width=w,
        color="#ef4444",
        edgecolor="#0f172a",
        label="Failed Detection p > 0.01 (%)",
    )
    ax2.bar(
        x + w / 2,
        qc_df["Low_BeadCount_Pct"],
        width=w,
        color="#3b82f6",
        edgecolor="#0f172a",
        label="Low Bead Count NBeads < 3 (%)",
    )
    ax2.axhline(5.0, color="#b91c1c", linestyle="--", lw=1.2, label="QC Quarantine Threshold (5.0%)")
    ax2.axvline(7.5, color="#475569", linestyle="-.", lw=1.1)
    ax2.text(3.5, max(qc_df["Failed_DetP_Pct"].max(), 12) * 0.92, "BeadChip 207419580042", ha="center", fontsize=9.2, fontweight="bold", color="#1e293b")
    ax2.text(11.5, max(qc_df["Failed_DetP_Pct"].max(), 12) * 0.92, "BeadChip 207419580043", ha="center", fontsize=9.2, fontweight="bold", color="#1e293b")

    labels = [f"{r['Sample_Name']}\n({r['Sentrix_Position']})" for _, r in qc_df.iterrows()]
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.2, fontweight="bold")
    ax2.set_ylabel("Failed Probes per Sample (%)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Per-Sample Probe Dropout Across Two 8-Sample EPIC BeadChips", fontsize=12, fontweight="bold", pad=12)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=2.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_epigenetic_clock_and_promoters(
    risk_df: pd.DataFrame,
    summary: dict,
    output_path: Path,
) -> None:
    """Create 3-panel Epigenetic Clock, Age Acceleration & Tumor-Suppressor Promoter Heatmap."""
    fig = plt.figure(figsize=(15.8, 11.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    # Panel A: DNAmAge vs. Chronological Age
    age_grid = np.linspace(24, 74, 100)
    ax1.fill_between(age_grid, age_grid - 3.0, age_grid + 3.0, color="#dcfce7", alpha=0.55, label="Normal Aging Band (+/- 3 yrs)")
    ax1.plot(age_grid, age_grid, color="#15803d", linestyle="--", lw=1.4, label="Identity Line (DNAmAge = ChronoAge)")

    for grp, label in [
        ("Healthy_Control", "Healthy Control"),
        ("Accelerated_Aging", "Accelerated Aging"),
        ("Oncology_Cohort", "Oncology Cohort"),
    ]:
        sub = risk_df[risk_df["Sample_Group"] == grp]
        ax1.scatter(
            sub["Chronological_Age"],
            sub["DNAmAge"],
            color=GROUP_COLORS[grp],
            s=85,
            edgecolors="#0f172a",
            linewidths=0.8,
            label=f"{label} (n={len(sub)})",
            zorder=3,
        )

    ax1.text(
        0.04,
        0.93,
        f"Healthy Control Clock Fit:\nPearson r = {summary['control_clock_pearson_r']:.3f}\nMAE = {summary['control_clock_mae_yrs']:.2f} yrs",
        transform=ax1.transAxes,
        va="top",
        fontsize=8.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cbd5e1", lw=0.8),
    )
    ax1.set_xlabel("Chronological Age (Years)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Predicted Epigenetic Age (DNAmAge, Years)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. Multi-Locus Epigenetic Clock Calibration (60 Aging CpGs)", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Epigenetic Age Acceleration (EAA) by Cohort
    groups = ["Healthy_Control", "Accelerated_Aging", "Oncology_Cohort"]
    grp_labels = ["Healthy\nControl", "Accelerated\nAging", "Oncology\nCohort"]
    data_lists = [risk_df.loc[risk_df["Sample_Group"] == g, "EAA_Residual_Yrs"].values for g in groups]

    bp = ax2.boxplot(
        data_lists,
        positions=[0, 1, 2],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#0f172a", lw=2.0),
    )
    for patch, grp in zip(bp["boxes"], groups):
        patch.set_facecolor(GROUP_COLORS[grp])
        patch.set_alpha(0.35)
        patch.set_edgecolor("#0f172a")

    rng = np.random.default_rng(7)
    for idx, (vals, grp) in enumerate(zip(data_lists, groups)):
        jitter = rng.normal(0, 0.06, size=len(vals))
        ax2.scatter(
            np.full(len(vals), idx) + jitter,
            vals,
            color=GROUP_COLORS[grp],
            s=75,
            edgecolors="#0f172a",
            linewidths=0.8,
            zorder=4,
        )

    ax2.axhline(0.0, color="#475569", linestyle="--", lw=1.1)
    ax2.axhline(5.0, color="#dc2626", linestyle=":", lw=1.1, label="Accelerated Aging Cutoff (+5.0 yrs)")
    ax2.text(
        0.5,
        0.93,
        f"Mann-Whitney U (Aging vs. Control): p = {summary['mannwhitney_eaa_pval']:.4f}",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#f59e0b", lw=0.8),
    )
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(grp_labels, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Epigenetic Age Acceleration (EAA Residual, Years)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Cohort Epigenetic Age Acceleration (EAA) Stratification", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylim(-4.5, 15.5)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Tumor-Suppressor Promoter Hypermethylation Heatmap (Beta-Values)
    genes = ["MLH1", "MGMT", "BRCA1", "CDKN2A", "RASSF1", "APC"]
    cols = [f"Promoter_{g}_Beta" for g in genes]
    mat = risk_df[cols].values.T  # shape: (6, 15)
    sample_names = risk_df["Sample_Name"].tolist()

    im = ax3.imshow(mat, aspect="auto", cmap="RdYlBu_r", vmin=0.0, vmax=0.85)
    ax3.set_xticks(np.arange(len(sample_names)))
    ax3.set_xticklabels(sample_names, rotation=30, ha="right", fontsize=9.5, fontweight="bold")
    ax3.set_yticks(np.arange(len(genes)))
    ax3.set_yticklabels([f"{g} Promoter" for g in genes], fontsize=10, fontweight="bold")
    ax3.set_title(
        "C. Oncology Tumor-Suppressor Promoter Methylation Panel (Mean CpG Island Beta-Value; Silencing >= 0.40)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "white" if (val >= 0.52 or val <= 0.12) else "#0f172a"
            label_str = f"{val:.2f}*" if val >= 0.40 else f"{val:.2f}"
            ax3.text(j, i, label_str, ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_color)

    cbar = fig.colorbar(im, ax=ax3, fraction=0.018, pad=0.015)
    cbar.set_label("Mean Promoter Beta", fontsize=9.5, fontweight="bold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_conumee_cnv_profiles(log2r_df: pd.DataFrame, output_path: Path) -> None:
    """Plot 2-row Conumee-style genome-wide (chr1-chr22) CNV profiles for TUMOR_01 and TUMOR_02."""
    chroms = [f"chr{i}" for i in range(1, 23)]
    df = log2r_df.copy()
    df["chr_num"] = df["chrom"].str.replace("chr", "", regex=False).astype(int)
    df = df.sort_values(["chr_num", "pos"]).reset_index(drop=True)
    df["genome_idx"] = np.arange(len(df))

    # Compute chromosome boundaries & centers for x-axis ticks
    chr_centers: list[float] = []
    chr_bounds: list[tuple[int, int]] = []
    for c in range(1, 23):
        sub = df[df["chr_num"] == c]
        start_x = int(sub["genome_idx"].min())
        end_x = int(sub["genome_idx"].max())
        chr_bounds.append((start_x, end_x))
        chr_centers.append(0.5 * (start_x + end_x))

    fig, axes = plt.subplots(2, 1, figsize=(16.0, 8.6), dpi=300, sharex=True)
    targets = [
        (
            "TUMOR_01",
            "A. TUMOR_01 (Glioblastoma-like) — Genome-Wide CNV Profile from iScan Red+Grn Intensities",
            [
                ("chr7", 55_000_000, "EGFR Focal Amp\n(+1.4 log2R)", (18, 8)),
                ("chr7", 110_000_000, "chr7 Gain", (8, 18)),
                ("chr10", 65_000_000, "chr10 / PTEN Loss\n(-0.62 log2R)", (12, -24)),
            ],
        ),
        (
            "TUMOR_02",
            "B. TUMOR_02 (HER2+ Breast-like) — Genome-Wide CNV Profile from iScan Red+Grn Intensities",
            [
                ("chr8", 105_000_000, "chr8q / MYC Gain", (10, 14)),
                ("chr17", 10_000_000, "chr17p / TP53 Loss", (-95, -24)),
                ("chr17", 39_000_000, "ERBB2 (HER2) Focal Amp\n(+1.5 log2R)", (-125, 10)),
            ],
        ),
    ]

    for ax, (sid, title, callouts) in zip(axes, targets):
        # Alternating chromosome shading
        for idx_c, (sx, ex) in enumerate(chr_bounds):
            if idx_c % 2 == 1:
                ax.axvspan(sx, ex, color="#f1f5f9", alpha=0.85, zorder=0)
            ax.axvline(ex, color="#cbd5e1", lw=0.6, zorder=1)

        vals = df[sid].values.astype(float)
        point_colors = np.where(
            vals >= 0.35,
            "#dc2626",
            np.where(vals <= -0.35, "#2563eb", "#64748b"),
        )
        ax.scatter(df["genome_idx"], vals, c=point_colors, s=11, alpha=0.68, zorder=2)

        # Per-chromosome rolling median segmentation curve
        for c in range(1, 23):
            sub = df[df["chr_num"] == c]
            seg = pd.Series(sub[sid].values).rolling(window=12, center=True, min_periods=5).median()
            ax.plot(sub["genome_idx"], seg, color="#0f172a", lw=1.8, zorder=3)

        ax.axhline(0.0, color="#334155", linestyle="-", lw=0.9, zorder=2)
        ax.axhline(0.35, color="#dc2626", linestyle="--", lw=0.9, alpha=0.75)
        ax.axhline(-0.35, color="#2563eb", linestyle="--", lw=0.9, alpha=0.75)

        for c_name, approx_pos, label_txt, (dx, dy) in callouts:
            c_sub = df[df["chrom"] == c_name]
            nearest_idx = (c_sub["pos"] - approx_pos).abs().idxmin()
            px = float(df.loc[nearest_idx, "genome_idx"])
            py = float(df.loc[nearest_idx, sid])
            ax.annotate(
                label_txt,
                xy=(px, py),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#7f1d1d" if py > 0 else "#1e3a8a",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    fc="#fef2f2" if py > 0 else "#eff6ff",
                    ec="#f87171" if py > 0 else "#60a5fa",
                    lw=0.8,
                ),
                arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.8),
                zorder=5,
            )

        ax.set_ylabel("Copy Number log2(Sample / Ref)", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.set_ylim(-1.35, 2.05)
        ax.set_xlim(0, len(df))
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].set_xticks(chr_centers)
    axes[1].set_xticklabels([f"chr{i}" for i in range(1, 23)], rotation=40, ha="right", fontsize=9, fontweight="bold")
    axes[1].set_xlabel("Human Autosomes (GRCh38 — 1,600 Infinium EPIC Probe Bins)", fontsize=10.5, fontweight="bold")

    fig.tight_layout(pad=1.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)

    qc_df = pd.read_csv(args.results_dir / "iscan_chip_qc_summary.csv")
    risk_df = pd.read_csv(args.results_dir / "epigenetic_clock_and_onco_risk.csv")
    log2r_df = pd.read_csv(args.results_dir / "cnv_probe_log2r.csv")
    summary = json.loads((args.results_dir / "infinium_pipeline_summary.json").read_text(encoding="utf-8"))

    p1 = args.results_dir / "iscan_beadchip_qc.png"
    p2 = args.results_dir / "epigenetic_clock_and_promoters.png"
    p3 = args.results_dir / "conumee_cnv_profiles.png"

    plot_iscan_qc(qc_df, p1)
    plot_epigenetic_clock_and_promoters(risk_df, summary, p2)
    plot_conumee_cnv_profiles(log2r_df, p3)

    print(f"Saved 300 DPI plots:\n  - {p1}\n  - {p2}\n  - {p3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
