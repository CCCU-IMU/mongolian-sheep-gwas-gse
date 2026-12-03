# Input Data Schemas

This repository distributes **analysis code and documentation only** (no individual-level genotypes or phenotypes). Below are the exact file schemas expected by the scripts in `scripts/`.

## 1. Genotypes
- **600K SNP-array binary PLINK filesets** (`Oar_v3.1`):
  - `four_breed_qc.{bed,bim,fam}`: 470 QC-passing sheep (`MAIN` 366, `HU` 29, `STH` 28, `EF` 47), 443,993 autosomal SNPs.
  - `main_qc.{bed,bim,fam}`: 366 Mongolian sheep, 422,481 Mendelian-filtered autosomal SNPs (474,078 autosomal markers prior to per-trait MAF/missingness filtering in joint null simulations).
- **Beagle v5.5 imputed regional VCFs** (`ARS-UI_Ramb_v2.0`):
  - `OAR18` (639,855 SNPs) and `OAR13` (723,607 SNPs) with `GT`, `DS`, and `INFO/DR2` fields (`DR2 >= 0.6`, `MAF >= 0.05`).

## 2. Phenotypes and Covariates (Tab-Delimited)
- `samples.tsv`: `IID`, `lab_id`, `breed`, `plate`, `sex`, `in_main_qc`.
- `pheno_ewe.tsv`: `IID`, `in_main_qc`, 8 adult conformation traits (`ewe_CG`, `ewe_BW`, `ewe_WH`, `ewe_BL`, `ewe_CD`, `ewe_HH`, `ewe_HW`, `ewe_CC`), 9 first-parity lamb birth traits mapped to dam (`lamb1_*`, plus `lamb1_year`, `lamb1_n_lambs_recorded`), and 4 ewe litter-size traits (`LS_2017`, `LS_2018`, `LS_mean`, `LS_ever_twin`).
- `pheno_lamb_growth.tsv`: `IID`, `in_main_qc`, `sex`, `birth_type`, `dam_IID`, `sire_IID`, and 25 longitudinal lamb body measurements (`BW/WH/BL/CG/CD/HH/HW/CC` at `0m`, `3m`, `6m`, plus `BW_12m`).
- `derived_pheno_ewe.tsv` & `derived_pheno_lamb.tsv`: generated reproducibly by `scripts/02_gwas_and_joint_null/run_meff_and_derived_pheno.py`.

## 3. Public Reference Datasets
- **Hu 300 WGS SNP & SV VCFs**: ENA accession `PRJEB94328` (Xiang et al., *Sci Data* 2025;12:1428).
- **Hu 300 individual phenotypes**: *Animal Bioscience* supplementary dataset (`doi:10.5713/ab.250716`).
- **NGDC iSheep 355-sheep WGS SNP & INDEL callsets**: `ftp://download.big.ac.cn/isheep/` (`Oar_v4.0` lifted to `ARS-UI_Ramb_v2.0` using UCSC chain `oviAri4ToGCF_016772045.1.over.chain.gz`).
- **SheepGTEx v0 multi-tissue TMM expression, covariates, and cis-eQTL genotypes**: FarmGTEx portal (`https://sheepgtex.farmgtex.org`).
