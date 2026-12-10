[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25066130.svg)](https://doi.org/10.5281/zenodo.25066130)

# LatAttr: Population Geometry and Latent-Regime Modeling of Human Hemispheric Lateralization

Reproducible analysis code, derived feature table, numerical outputs, and internal consistency checks accompanying the manuscript:

> **Empirical population geometry and latent-regime modeling of human hemispheric lateralization: Multi-domain asymmetries in typical and atypical language organization**  
> **Author:** Javad Khiabani (ORCID: [0009-0008-8438-6989](https://orcid.org/0009-0008-8438-6989); Department of Computer Engineering, Khayyam University, Mashhad, Iran; `j.khiabani@khayyam.ac.ir`)

Repository URL: `https://github.com/JavadKhiabani-Dev/LatAttr`

## Overview

This repository contains the complete exploratory computational pipeline analyzing multi-domain hemispheric asymmetries in 287 healthy adults from the BIL&GIN cohort (Mazoyer et al., 2016; Labache et al., 2020, 2025):

1. **Factorization & Density Geometry (`02_landscape.py`)**: Cross-domain commitment couplings across language (SENSAAS), visuospatial attention (ALANs), and numerical cognition (LUCA), 17-network PCA, unimodality tests, 2D Gaussian KDE density transform ($U = -\ln \hat{p}$), watershed basin bootstrapping, and cross-task sign agreement.
2. **Exploratory Generative Circuit Modeling (`03_attractor_model.py`, `11b_circuit_cv_and_m4_ext.py`)**: Rank-2 competing-modes mean-field validation against an $N=200$ rate network, ABC model comparison across five core circuits (`M1`, `M2`, `M2p`, `M3`, `M4`) plus two diagnostic extensions (`M4_pars` $k=13$ and `M4_skew` $k=18$), stratified 5-fold out-of-sample cross-validation, and synthetic parameter recovery.
3. **Descriptive Individual Latent Summaries (`04_individual.py`)**: Importance-sampled posterior latent summaries, split-half reliability, handedness variance audit, and 18 exploratory FDR-controlled cognitive regressions.
4. **Proof-of-Concept Screening & IPW Sensitivity (`05_clinical.py`, `05b_taskfree.py`, `11a_ipw_and_leakfree_cv.py`, `12_rigorous_cortex_audit.py`)**: Nested $5\times 5$ stratified cross-validation across language-task-free feature sets (`A`, `B`, `C`, fold-nested leak-free `E_leakfree`, and `E_only`) plus circular reference rows (`D0`, `D`), paired bootstrap tests, jackknife+ conformal prediction sets, triage operating curves, inverse-probability-weighted (IPW) handedness-oversampling sensitivity, bandwidth sensitivity, and leave-one-atypical-out checks.
5. **Supplemental Null-Model & Robustness Checks (`13_supplemental_robustness_checks.py`)**: Leave-one-task-out cross-task sign agreement vs. pure-noise Monte Carlo null, matched unimodal 2D Gaussian tail null for $\Delta U$, non-parametric Spearman correlation checks (including within-typical direction--attention), and one-to-one ID uniqueness audit.

## Data Provenance & Licensing

Primary neuroimaging and behavioral data derive from the public BIL&GIN releases (Mazoyer et al., 2016; Labache et al., 2020, 2025). The harmonized table `data/features.csv` ($N=287$, unique one-to-one `id` / `id_2020` mapping verified by exact age agreement) and `data/features_codebook.json` allow direct reproduction of all downstream scripts (`02` through `13`) without requiring raw intermediate paths (`../kaggle`). Users should cite the original BIL&GIN releases and verify reuse/redistribution terms of the 2025 preprint release prior to redistribution.

## Repository Structure

```text
LatAttr/
├── README.md
├── requirements.txt
├── run_all.py                        # One-command pipeline runner (--supplemental-only supported)
├── .gitignore
├── data/
│   ├── features.csv                  # Derived multi-domain feature table (N = 287)
│   └── features_codebook.json        # Variable definitions, sign conventions, SHA-256 checksum
├── src/
│   ├── 00_explore.py                 # Initial data exploration and ID alignment checks
│   ├── 01_build_features.py          # Feature table builder and polarity QC
│   ├── 02_landscape.py               # Findings 1 & 2: factorization and density geometry
│   ├── 03_attractor_model.py         # Finding 3: core circuit models (M1-M4) and recovery
│   ├── 04_individual.py              # Finding 4: individual latent summaries & cognitive audit
│   ├── 05_clinical.py                # Finding 5: nested CV screening, conformal sets, triage
│   ├── 05b_taskfree.py               # Finding 5: language-free indices & paired bootstrap tests
│   ├── 06_figures.py                 # Publication figure generator (PDF & PNG)
│   ├── 07_numbers.py                 # Consolidates summary metrics into outputs/manuscript_numbers.json
│   ├── 09_verify.py                  # Automated internal consistency checks
│   ├── 11a_ipw_and_leakfree_cv.py    # IPW handedness sensitivity, leak-free fold-nested Set E & E_only
│   ├── 11b_circuit_cv_and_m4_ext.py  # Stratified 5-fold circuit CV, M4-parsimonious (k=13), M4-skew (k=18)
│   ├── 12_rigorous_cortex_audit.py   # M4 collinearity, paired M3/M4 CV, BWxIPW grid, ATYP heterogeneity, LOAO, PR-AUC
│   └── 13_supplemental_robustness_checks.py  # LOTO sign agreement null, 2D Gaussian tail Delta U null, Spearman checks
├── outputs/                          # Seeded JSON, CSV, and NPZ numerical results
└── figures/                          # Generated publication figures (PDF & PNG)
    ├── fig1_factorization.{pdf,png}
    ├── fig2_landscape.{pdf,png}
    ├── fig3_modelcomparison.{pdf,png}
    ├── fig4_individual.{pdf,png}
    ├── fig5_clinical.{pdf,png}
    └── fig6_schematic.{pdf,png}
```

## Quick Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Fast verification of supplemental null-model & robustness checks (~5 seconds):
python3 run_all.py --supplemental-only

# Full end-to-end reproduction from data/features.csv:
python3 run_all.py
```

## Citation

```bibtex
@misc{khiabani2026latattr,
  author       = {Khiabani, Javad},
  title        = {LatAttr: Population Geometry and Latent-Regime Modeling of Human Hemispheric Lateralization},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.2},
  doi          = {10.5281/zenodo.25066130},
  url          = {https://doi.org/10.5281/zenodo.25066130},
  note         = {GitHub repository: \url{https://github.com/JavadKhiabani-Dev/LatAttr}}
}
```
