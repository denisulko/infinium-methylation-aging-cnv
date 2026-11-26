# Illumina iScan Infinium DNA Methylation Pipeline: BeadChip QC, Epigenetic Aging Clocks & Chromosomal CNV

[![CI - Infinium IDAT Methylation Tests](https://github.com/denisulko/infinium-methylation-aging-cnv/actions/workflows/tests.yml/badge.svg)](https://github.com/denisulko/infinium-methylation-aging-cnv/actions)
![Platform](https://img.shields.io/badge/Platform-Illumina%20iScan%20%7C%20Infinium%20EPIC%20v2-0072c6.svg)
![Format](https://img.shields.io/badge/Binary%20I%2FO-IDAT%20v3%20%28_Red%20%2F%20_Grn%29-23aa62.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

A reproducible, end-to-end Python bioinformatics pipeline bridging **wet-lab Illumina iScan BeadArray operations** (Infinium high- and medium-density microarrays) with **computational epigenetics of aging and clinical oncology**. Starting directly from raw binary **`_Red.idat` / `_Grn.idat` (Illumina IDAT v3)** scanner files and an Illumina **`SampleSheet.csv`**, the pipeline performs physical BeadChip QC, background-corrected Beta-value extraction, **Epigenetic Clock (`DNAmAge` / `EAA`)** modeling, **tumor-suppressor promoter hypermethylation profiling**, and **Conumee-style chromosomal Copy Number Variation (CNV)** segmentation.

---

## 1. Scientific & Wet-Lab Background

Microarray-based DNA methylation profiling on the **Illumina iScan System** (`Infinium MethylationEPIC v2.0 / 850K / 450K`) is a cornerstone assay in both **longevity/aging research** and **molecular neuro-oncology / solid-tumor diagnostics**:

1. **Direct Binary IDAT v3 Ingestion (`scripts/idat_io.py`):** Rather than relying on pre-processed tables, the pipeline parses native binary `_Red.idat` and `_Grn.idat` files (decoding `IlluminaID`, `Mean`, `SD`, `NBeads`, `Sentrix_ID`, and `Sentrix_Position`) and handles both **Infinium Type I** (two-bead single-channel) and **Infinium Type II** (single-bead dual-channel `Grn`/`Red`) probe chemistries.
2. **Physical iScan & Bisulfite Conversion QC:** Wet-lab failures—such as incomplete sodium bisulfite conversion, low DNA input, scanner misalignment, or BeadChip drying—are caught immediately using Illumina internal control probes (`STAINING`, `EXTENSION`, `HYBRIDIZATION`, `BISULFITE_CONVERSION_I/II`, `NEGATIVE_BACKGROUND`), per-probe bead counts (`NBeads < 3`), and detection $p$-values ($p > 0.01$).
3. **Methylation Quantification ($\beta$-values):** Following per-channel negative-background subtraction (NOOB-style), methylation levels are quantified as:

$$\beta_i = \frac{M_i}{M_i + U_i + 100}$$

where $M_i$ and $U_i$ are the background-corrected methylated and unmethylated fluorescence intensities.

4. **Epigenetic Clocks & Age Acceleration ($\text{DNAmAge}$ & $\text{EAA}$):** Multi-locus epigenetic clocks (Horvath / Hannum / GrimAge paradigm across canonical aging CpGs such as `ELOVL2`, `FHL2`, `KLF14`, `TRIM59`, `EDARADD`, and `ASPA`) predict biological age. The residual between predicted $\text{DNAmAge}$ and chronological age—**Epigenetic Age Acceleration ($\text{EAA}$)**—is a validated biomarker of biological aging rate and all-cause / cancer mortality risk.
5. **Chromosomal Copy Number Variations (CNV) from Methylation Arrays (*Conumee* paradigm):** Because total combined probe fluorescence ($I_{i,s} = M_{i,s} + U_{i,s}$) scales linearly with DNA copy number, normalizing against a diploid reference cohort yields genome-wide copy-number ratios:

$$\log_2 R_{i,s} = \log_2\left(\frac{I_{i,s}}{\text{median}_{r \in \text{Diploid Ref}}(I_{i,r})}\right)$$

enabling simultaneous detection of whole-arm aneuploidies (`chr7+`, `chr10-`, `chr8q+`, `chr17p-`) and focal oncology driver alterations (`EGFR`, `ERBB2/HER2`, `CDKN2A`, `PTEN`, `TP53`) from the exact same BeadChip scan.

---

## 2. Repository Structure

```text
infinium-methylation-aging-cnv/
├── .github/workflows/
│   └── tests.yml                             # Automated CI running IDAT & pipeline tests
├── data/
│   └── raw/
│       ├── idat/                             # 32 genuine binary Illumina IDAT v3 files (16 Red + 16 Grn)
│       ├── SampleSheet.csv                   # Standard Illumina iScan/GenomeStudio SampleSheet
│       ├── infinium_manifest.csv             # 1,600 CpG probes (Type I & II) across chr1-chr22
│       └── infinium_controls.csv             # 32 Illumina iScan internal QC control probes
├── notebooks/
│   └── infinium_methylation_exploration.ipynb # Interactive BeadChip QC, Clock & CNV notebook
├── results/
│   ├── iscan_chip_qc_summary.csv             # Per-sample physical iScan QC & quarantine status
│   ├── epigenetic_clock_and_onco_risk.csv    # DNAmAge, EAA, tumor-suppressor Beta & risk tiers
│   ├── cnv_probe_log2r.csv                   # 1,600-probe genome-wide copy number log2R matrix
│   ├── cnv_segments_called.csv               # 11 called chromosomal CNV segments with driver loci
│   ├── infinium_pipeline_summary.json        # Machine-readable run metrics
│   ├── iscan_beadchip_qc.png                 # 300 DPI iScan bisulfite, fluorescence & bead dropout QC
│   ├── epigenetic_clock_and_promoters.png    # 300 DPI DNAmAge clock, EAA & promoter silencing heatmap
│   └── conumee_cnv_profiles.png              # 300 DPI genome-wide chr1-chr22 CNV profiles
├── scripts/
│   ├── idat_io.py                            # Pure-Python Illumina IDAT v3 binary reader/writer
│   ├── generate_infinium_idat.py             # Generates 2x8-sample EPIC BeadChips (32 binary IDATs)
│   ├── run_methylation_pipeline.py           # End-to-end QC, Beta, Epigenetic Clock & CNV engine
│   └── plot_methylation_results.py           # Generates 300 DPI diagnostic & genomic figures
├── tests/
│   └── test_infinium_pipeline.py             # Unit tests for IDAT v3 binary I/O, QC, Clock & CNV
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. Installation & Execution

```bash
git clone https://github.com/denisulko/infinium-methylation-aging-cnv.git
cd infinium-methylation-aging-cnv
pip install -r requirements.txt

# 1. Run unit tests (IDAT v3 binary round-trip + end-to-end QC/Clock/CNV verification)
python -m unittest discover -s tests -v

# 2. Generate 16-sample iScan cohort across two 8-sample EPIC v2 BeadChips (32 binary .idat files)
python scripts/generate_infinium_idat.py

# 3. Execute physical BeadChip QC, Epigenetic Clock, Promoter Silencing & CNV segmentation
python scripts/run_methylation_pipeline.py

# 4. Generate 300 DPI publication-ready figures
python scripts/plot_methylation_results.py
```

---

## 4. Analytical Results & Biological Interpretation

### 4.1 Physical Illumina iScan BeadChip Quality Control

![Illumina iScan BeadChip QC](results/iscan_beadchip_qc.png)

- **Automated Wet-Lab Failure Quarantine:** Across **16 samples** scanned on two 8-sample Infinium EPIC v2.0 BeadChips (`207419580042` and `207419580043`), **15 samples pass** all physical scanner and chemistry gates (`BS Conversion Ratio = 57.2–63.2x`, `Median Total Intensity ~ 14.5k AU`, `Failed DetP = 0.0%`).
- **Flagged Outlier (`QC_FAIL_01` at `207419580043_R08C01`):** Automatically detected and quarantined prior to biological modeling due to simultaneous failure of four wet-lab controls: `LOW_BS_CONVERSION` (`Ratio = 1.6x < 10.0x`), `LOW_FLUORESCENCE` (`Median Intensity = 3,952 AU < 7,500 AU`), `HIGH_FAILED_DETP` (`13.6% > 5.0%`), and `LOW_BEAD_COUNT` (`18.1%` probes with `NBeads < 3`).

---

### 4.2 Epigenetic Aging Clock (`DNAmAge` / `EAA`) & Tumor-Suppressor Promoter Silencing

![Epigenetic Clock and Promoter Methylation](results/epigenetic_clock_and_promoters.png)

- **High-Precision Epigenetic Clock Calibration (Panel A):** Across Healthy Controls (`CTRL_01`–`CTRL_06`, ages `28–69`), the 60-CpG epigenetic clock achieves **`Pearson r = 0.998`** and **`MAE = 0.88 years`**, closely tracking the identity line inside the $\pm 3$-year reference band.
- **Significant Epigenetic Age Acceleration (Panel B):** Both the `Accelerated_Aging` cohort (`mean EAA = +9.11 years`, Mann-Whitney $U$ $p = 0.0022$) and the `Oncology_Cohort` (`mean EAA = +8.54 years`) exhibit pronounced biological age acceleration well above the $+5.0$-year clinical risk threshold.
- **Actionable Oncology Promoter Hypermethylation (Panel C):** While healthy and accelerated-aging samples maintain unmethylated tumor-suppressor CpG islands ($\bar{\beta} \approx 0.06\text{–}0.10$), oncology samples display canonical epigenetic silencing ($\bar{\beta} \ge 0.40$):
  - `TUMOR_01`: **`MGMT`** ($\beta = 0.70$, predicts temozolomide response) & **`CDKN2A`** ($\beta = 0.46$).
  - `TUMOR_02`: **`BRCA1`** ($\beta = 0.67$, homologous recombination deficiency / PARP-inhibitor biomarker) & **`RASSF1`** ($\beta = 0.56$).
  - `TUMOR_03`: **`MLH1`** ($\beta = 0.76$, sporadic MSI-H colorectal phenotype), **`CDKN2A`** ($\beta = 0.63$), & **`APC`** ($\beta = 0.53$).
  - `TUMOR_04`: **`RASSF1`** ($\beta = 0.70$) & **`APC`** ($\beta = 0.63$).

---

### 4.3 Genome-Wide Chromosomal CNV Profiles (*Conumee* Intensity Segmentation)

![Conumee CNV Profiles](results/conumee_cnv_profiles.png)

- **Dual-Modal Utility of Infinium Intensity Data:** Without requiring separate whole-genome sequencing, sliding-window segmentation of combined Red+Grn intensities accurately recovers **11 clinically actionable chromosomal CNV segments** across the 4 oncology samples (excerpt from `results/cnv_segments_called.csv`):

| Sample | Chrom | Coordinates (Mb) | Probes | Median $\log_2 R$ | CNV Call | Oncology Driver Locus |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TUMOR_01`** | `chr7` | `51.71 – 63.49` | 7 | **`+1.413`** | `FOCAL_AMP` | **`EGFR`** (Glioblastoma hallmark) |
| **`TUMOR_01`** | `chr10` | `4.36 – 131.60` | 78 | **`-0.638`** | `LOSS` | **`PTEN`** (Whole chr10 monosomy) |
| **`TUMOR_02`** | `chr17` | `38.43 – 43.85` | 10 | **`+1.547`** | `FOCAL_AMP` | **`ERBB2 (HER2)`** (Targeted therapy biomarker) |
| **`TUMOR_02`** | `chr17` | `2.45 – 23.05` | 11 | **`-0.572`** | `LOSS` | **`TP53`** (`chr17p` deletion) |
| **`TUMOR_03`** | `chr8` | `60.45 – 142.25` | 44 | **`+0.535`** | `GAIN` | **`MYC`** (`chr8q` arm gain) |
| **`TUMOR_03`** | `chr18` | `11.25 – 75.57` | 42 | **`-0.590`** | `LOSS` | **`SMAD4`** (`chr18q` loss) |
| **`TUMOR_04`** | `chr9` | `21.97 – 27.86` | 10 | **`-1.290`** | `DEEP_DEL` | **`CDKN2A`** (Focal homozygous deletion) |

---

## 5. References

1. Aryee MJ, Jaffe AE, Corrada-Bravo H, et al. `Minfi`: a flexible and comprehensive Bioconductor package for the analysis of Infinium DNA methylation microarrays. *Bioinformatics*. 2014;30(10):1363–1369.
2. Horvath S. DNA methylation age of human tissues and cell types. *Genome Biology*. 2013;14(10):R115.
3. Lu AT, Quach A, Wilson JG, et al. DNA methylation GrimAge strongly predicts lifespan and healthspan. *Aging*. 2019;11(2):303–327.
4. Capper D, Jones DTW, Sill M, et al. DNA methylation-based classification of central nervous system tumours (`conumee` CNV profiling). *Nature*. 2018;555(7697):469–474.
5. Smith ML, Baggerly KA, Bengtsson H, Ritchie ME, Hansen KD. `illuminaio`: An open source IDAT parsing tool for Illumina microarrays. *F1000Research*. 2013;2:264.
