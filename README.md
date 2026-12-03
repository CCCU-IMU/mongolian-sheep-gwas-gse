# Genetic Dissection of Thoracic Conformation and Age-Specific Growth in Mongolian Sheep

Reproducible analysis scripts, statistical audit pipelines, and figure-generation code accompanying the manuscript:

> **Genetic dissection of thoracic conformation and age-specific growth in Mongolia Sheep using multi-trait GWAS and imputed sequence fine-mapping**  
> *(Submitted to Genetics Selection Evolution)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

This repository provides the complete analysis code used to:
1. Characterize population structure, genomic inbreeding ($F_{\text{ROH}}$), LD decay, and equal-size downsampled selection signatures across 470 sheep from four breeds (`Mongolia Sheep (MG)`, `Hu`, `Small-tailed Han`, `East Friesian`).
2. Estimate SNP-based heritabilities ($h^2_{\text{SNP}}$) with exact REML profile-likelihood 95% confidence intervals, bivariate genetic correlations ($r_g$), and hierarchical multi-trait GWAS calibrated via a **10,000-replicate exact MultiTrans-style correlated joint null** across 42 continuous raw (Stage 1) and 13 derived (Stage 2; 55 continuous traits combined; sparse discrete LS_* traits evaluated separately by exact permutation) phenotypes.
3. Partition direct lamb vs. maternal dam genetic effects across matched lamb–dam pairs, evaluate leave-one-family-out (LOFO) and 1,000× family-cluster bootstrap stability, and model developmental trajectories via baseline-adjusted ANCOVA LMMs and a **5-parameter heteroscedastic Kronecker repeated-measures `SNP × Age` mixed model**.
4. Perform cross-breed sequence imputation (Beagle v5.5 against Hu 300 WGS), 5-seed stratified chip-masking validation, target-cohort Mongolian-LD conditional GWAS and SuSiE IBSS fine-mapping, cross-breed LD phase persistence ($r_{\text{phase}}$) quantification, and **independent public Mongolian WGS non-chip truth & direct INDEL LD validation** (NGDC iSheep).
5. Integrate SheepGTEx v0 multi-tissue expression, co-expression, cis-eQTL recomputation, and Wakefield ABF Bayesian colocalization.

## Repository Structure

```text
.
├── CODE_AND_REPRODUCIBILITY.md     # Full manifest: established software vs. custom statistical code & seeds
├── environment.yml                 # Reproducible Conda/Bioconda environment specification
├── schemas/
│   └── input_data_schemas.md       # Exact file & column schemas (no private individual data included)
└── scripts/
    ├── 01_qc_and_popgen/           # Plate/breed QC, PCA/ADMIXTURE/ROH/LD, selscan, equal-n F_ST downsampling
    ├── 02_gwas_and_joint_null/     # M_eff, GREML/mvLMM, exact 10k joint null, direct-vs-maternal, longitudinal REML
    ├── 03_imputation_finemapping_wgs/ # Beagle imputation, 5-seed masking, Mongolian-LD SuSiE, Hu300, iSheep WGS
    ├── 04_expression_and_coloc/    # SheepGTEx v0 expression/co-expression, cis-eQTL recomputation, coloc.abf
    └── 05_figures_and_packaging/   # Main Figures 1–6, Supplementary Figures S1–S9, submission table packaging
```

## Established Methods vs. Custom Implementations

- **Standard published software**: PLINK v1.90b7/v2.0, ADMIXTURE v1.3.0, BCFtools v1.19, VCFtools v0.1.16, selscan v2.0, Beagle v5.5, GEMMA v0.98.5, and GCTA v1.94.1.
- **Custom Python/REML implementations**: Fully documented in [CODE_AND_REPRODUCIBILITY.md](CODE_AND_REPRODUCIBILITY.md) with explicit mathematical formulations, convergence checks, and fixed random seeds (`20261210`–`20261217` / `20261310`–`20261317` for the 10k joint null; `20261202` for 1,000× cluster bootstrap; `20261201`–`20261205` for 5-seed masking; `20261201`–`20261210` for equal-$n$ $F_{\text{ST}}$ downsampling).

## Data Availability

- **Analysis code**: Openly distributed in this repository under the MIT License.
- **Public external reference datasets**:
  - Hu 300 WGS SNP & SV VCFs: ENA [`PRJEB94328`](https://www.ebi.ac.uk/ena/browser/view/PRJEB94328)
  - Hu 300 individual phenotypes: *Animal Bioscience* (`doi:10.5713/ab.250716`)
  - NGDC iSheep 355-sheep WGS SNP & INDEL callsets: `ftp://download.big.ac.cn/isheep/`
  - SheepGTEx v0 multi-tissue expression & cis-eQTL data: `https://sheepgtex.farmgtex.org`
- **Study 600K genotypes and cleaned Mongolian phenotypes**: Individual-level datasets are not committed to GitHub; see manuscript *Availability of data and materials* for repository accession / controlled-access details.

## Quick Setup

```bash
conda env create -f environment.yml
conda activate mongolian-sheep-gwas
```

## End-to-End Reproduction Commands

```bash
export GWAS_ROOT=/path/to/project_root

# 1. Self-test exact Wang et al. (2020) SuSiE ERSS variance update
python scripts/03_imputation_finemapping_wgs/run_masking_susie_ld.py --self-test

# 2. Local exact-REML suite (direct-vs-maternal LMM, profile CIs, LOFO/bootstrap, ANCOVA & Kronecker SNP×Age)
python scripts/02_gwas_and_joint_null/run_local_p0_p1_stats.py --root "$GWAS_ROOT"

# 3. 10,000-replicate continuous-trait hierarchical joint null (42 raw + 13 derived = 55 continuous traits)
python scripts/02_gwas_and_joint_null/run_hierarchical_joint_null_10k.py \
  --plink-prefix "$GWAS_ROOT/inputs/main_qc" \
  --samples-tsv "$GWAS_ROOT/inputs/samples.tsv" \
  --pheno-ewe "$GWAS_ROOT/inputs/pheno_ewe.tsv" \
  --pheno-lamb "$GWAS_ROOT/inputs/pheno_lamb_growth.tsv" \
  --derived-ewe "$GWAS_ROOT/inputs/derived_pheno_ewe.tsv" \
  --derived-lamb "$GWAS_ROOT/inputs/derived_pheno_lamb.tsv" \
  --replicates 10000 --workers 16 --outdir "$GWAS_ROOT/results/gse_revision"

# 4. 5-seed masking, MG-LD conditional GWAS (±500 kb), SuSiE IBSS (±150 kb), cross-breed r_phase, SV300 audit
python scripts/03_imputation_finemapping_wgs/run_masking_susie_ld.py --root "$GWAS_ROOT" --susie-window-kb 150

# 5. Independent public Mongolia Sheep WGS non-chip validation (unfiltered & GQ>=20, DP>=6) + INDEL LD
python scripts/03_imputation_finemapping_wgs/run_mongolian_wgs_validation.py --root "$GWAS_ROOT" --min-gq 20 --min-dp 6
```
