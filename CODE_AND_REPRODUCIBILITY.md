# Reproducible Analysis Pipeline and Code Manifest

This document specifies all software versions, methodological boundaries (**established software/frameworks vs. custom implementations**), random seeds, data schemas, and script execution order required to reproduce all analyses, figures, and tables in:

> *Genetic dissection of thoracic conformation and age-specific growth in Mongolia Sheep using multi-trait GWAS and imputed sequence fine-mapping* (submitted to *Genetics Selection Evolution*).

**Public Code Repository:** `https://github.com/CCCU-IMU/mongolian-sheep-gwas-gse`

---

## 1. Separation of Established Software vs. Custom Statistical Implementations

To ensure full transparency for peer review and reuse, every analytical step is classified below:

### A. Established Published Software & Standard Pipelines
| Component | Software / Package | Version | Standard Methodological Basis |
| :--- | :--- | :--- | :--- |
| Genotype QC, PCA, ROH, LD | PLINK | v1.90b7 / v2.0 | Standard QC, LD pruning, ROH ($F_{\text{ROH}}$), pairwise $r^2$ |
| Ancestry inference | ADMIXTURE | v1.3.0 | Unsupervised maximum-likelihood ancestry ($K = 2\text{–}6$, 5-fold CV) |
| VCF liftover & manipulation | BCFtools | v1.19 | Allele harmonization, coordinate sorting, VCF filtering |
| Diversity & $F_{\text{ST}}$ | VCFtools | v0.1.16 | 50-kb windowed $\pi$ and Weir–Cockerham $F_{\text{ST}}$ |
| Selection scans | selscan | v2.0 | Frequency-standardized $|iHS|$ and cross-population XP-EHH |
| Phasing & imputation | Beagle | v5.5 (27Feb25.75f) | Two-stage haplotype phasing and sequence-level imputation (`window=40`, `overlap=4`, `ne=20000`) |
| Single- & multi-trait LMM GWAS | GEMMA | v0.98.5 | Centered GRM (`-gk 1`), exact Wald LMM (`-lmm 4`), multivariate mvLMM (`-lmm 4 -n`) |
| Polygenic $h^2_{\text{SNP}}$ & $r_g$ | GCTA | v1.94.1 | Univariate and bivariate GREML (`--reml`, `--reml-bivar`, `--autosome-num 26`) |

### B. Custom Python / Exact-REML Implementations (Provided in Full in `scripts/`)
All custom scripts implement established peer-reviewed statistical frameworks in transparent, auditable NumPy/SciPy code with fixed random seeds:

1. **Exact MultiTrans-Style Hierarchical 10,000-Replicate Correlated Joint Null** (`scripts/02_gwas_and_joint_null/run_hierarchical_joint_null_10k.py`):
   - Extends the LMM multiple-testing framework of Joo et al. (*Genome Biol* 2016;17:62; MultiTrans) and eigenvalue $M_{\text{eff}}$ diagnostics (Li & Ji 2005; Gao et al. 2008) to correlated multi-trait LMM scans across 42 continuous raw (Stage 1) and 13 derived (Stage 2; 55 continuous traits combined; sparse discrete LS_* traits evaluated separately by exact permutation) phenotypes.
   - For each trait $t$, fits the exact null variance ratio $\hat{\delta}_t = \hat{\sigma}_{e,t}^2/\hat{\sigma}_{g,t}^2$ on a 101-point log-grid $\delta \in [10^{-5}, 10^5]$ via exact REML over the GRM eigenbasis $K_{\text{sub},t} = U_t \Lambda_t U_t^\top$, constructing the whitening/covariate-projection operator $T_t = Q_{\perp,t}^\top (\Lambda_t + \hat{\delta}_t I)^{-1/2} U_t^\top$.
   - Generates 10,000 correlated multivariate normal innovations $E = Z L^\top$ preserving the PSD-projected inter-trait residual correlation matrix $C = L L^\top$ and exact per-trait sample missingness masks. Simulated null phenotypes are drawn under the exact LMM covariance $y_{t,\text{sim}} = V_t^{1/2} \epsilon_{\text{sub},t}$, yielding the algebraically exact whitened null vector $T_t y_{t,\text{sim}} = Q_{\perp,t}^\top U_t^\top \epsilon_{\text{sub},t} \sim \mathcal{N}(0, I_{n_t - q_t})$ (verified marginal null $\lambda_{\text{GC}} = 1.000$) scanned across all 474,078 autosomal SNPs (`MAF >= 0.05`, `call rate >= 0.95`).
   - **Exact chunk seeds**: `20261210`–`20261217` (8 ewe chunks × 1,250 reps) and `20261310`–`20261317` (8 lamb chunks × 1,250 reps). Reports exact empirical $P$-values $(k+1)/(B+1)$, Monte Carlo SEs, and exact Clopper–Pearson / binomial order-statistic 95% CIs.
2. **Direct-vs.-Maternal Joint LMM, Exact REML Profile-Likelihood CIs, LOFO/Cluster Bootstrap, ANCOVA LMM, and Heteroscedastic Kronecker Longitudinal Mixed Model** (`scripts/02_gwas_and_joint_null/run_local_p0_p1_stats.py`):
   - **Direct vs. maternal decomposition** (Willham 1972; Warrington et al. 2019): exact REML joint LMM `y_lamb ~ SNP_lamb + SNP_dam + covariates + u_GRM + e` across $n = 126\text{–}127$ genotyped lamb–dam pairs.
   - **Profile-likelihood 95% CIs**: 251-point exact REML log-likelihood grid over $h^2 \in [0, 0.999]$ ($2(\ell_{\max} - \ell(h^2)) \le \chi^2_{1,0.95} = 3.8415$).
   - **LOFO & 1,000× family-cluster bootstrap** (`seed = 20261202`): exact REML LOFO omitting each ewe kinship cluster ($n = 5\text{–}43$) or lamb sire family, plus 1,000-replicate cluster bootstrap controlling fixed covariates and top-5 kinship eigenvectors.
   - **Longitudinal ANCOVA & heteroscedastic Kronecker repeated-measures `SNP × Age` mixed model** (Vickers & Altman 2001; Sikorska et al. 2013; Ning et al. 2018): baseline-adjusted ANCOVA LMMs (`3m | 0m`, `6m | 3m`, `6m | 0m`) and exact REML BFGS estimation of the 5-parameter repeated-measures covariance $V = \tau_g (J_3 \otimes K) + \tau_{pe} (J_3 \otimes I_n) + \operatorname{diag}(\sigma_{e,0}^2, \sigma_{e,3}^2, \sigma_{e,6}^2) \otimes I_n$ across $n = 138 \times 3 = 414$ lamb observations (allowing age-specific heteroscedastic residual variances across 0m, 3m, and 6m; convergence verified with $\|\nabla\|_\infty < 10^{-5}$ and corroborated against unstructured $3 \times 3$ within-animal covariance).
3. **5-Seed Stratified Masking, Mongolian-LD Conditional GWAS, SuSiE IBSS, Cross-Breed $r_{\text{phase}}$, and `SV300` ID Audit** (`scripts/03_imputation_finemapping_wgs/run_masking_susie_ld.py`):
   - 5-seed 10% chip masking (`seeds = 20261201..20261205`), target-cohort Mongolian imputed LD ($R_{\text{MAIN}}$), regional $M_{\text{eff}}$, exact REML conditional GWAS, SuSiE IBSS ($L = 5$, purity $\min|r| \ge 0.5$; Wang et al. 2020), cross-breed LD phase $r_{\text{phase}}$ (de Roos et al. 2008), and programmatic `SV300` vs. `SNP300` sample-ID intersection check.
4. **Independent Public Mongolian WGS Non-Chip Validation & Direct INDEL LD** (`scripts/03_imputation_finemapping_wgs/run_mongolian_wgs_validation.py`):
   - Downloads NGDC iSheep 355-sheep WGS SNP/INDEL callsets, selects 23 Core Mongolian Plateau and 38 Extended Mongolian-lineage sheep (excluding Hu), masks all non-600K sites, imputes with Beagle v5.5 against Hu 300 WGS, evaluates non-chip accuracy unfiltered and at `GQ >= 20, DP >= 6`, and computes individual-level SNP–INDEL LD.
5. **10-Replicate Equal-$n$ Selection Downsampling** (`scripts/01_qc_and_popgen/run_sel_downsampling.py`):
   - Equal-size downsampling ($n = 28$ per breed, `seeds = 20261201..20261210`) for 50-kb windowed $F_{\text{ST}}$.
6. **SheepGTEx v0 Cis-eQTL Recomputation & Wakefield ABF Colocalization** (`scripts/04_expression_and_coloc/recompute_eqtl.py`, `run_coloc.py`):
   - Exact cis-eQTL regression from SheepGTEx v0 TMM BED + covariate matrices and Wakefield ABF `coloc.abf` (Giambartolomei et al. 2014; Wallace 2020; $p_1 = p_2 = 10^{-4}, p_{12} = 10^{-5}$).

---

## 2. Script Directory and Execution Order

- `scripts/01_qc_and_popgen/`: Plate/breed QC, four-breed population structure/ROH/LD/selection scans, and 10-replicate equal-$n$ $F_{\text{ST}}$ downsampling.
- `scripts/02_gwas_and_joint_null/`: Phenotypic $M_{\text{eff}}$ and derived traits, GCTA GREML / GEMMA mvLMM preparation, exact 10,000-replicate hierarchical joint null, and local P0/P1 REML suite (direct–maternal, profile CIs, LOFO/bootstrap, ANCOVA, Kronecker `SNP × Age`).
- `scripts/03_imputation_finemapping_wgs/`: Coordinate liftover (`Oar_v3.1` $\to$ `ARS-UI_Ramb_v2.0`), Beagle v5.5 imputation, 5-seed masking, Mongolian-LD conditional GWAS and SuSiE IBSS, Hu 300 cross-breed evaluation, $r_{\text{phase}}$, and independent NGDC iSheep Mongolian WGS truth & INDEL LD validation.
- `scripts/04_expression_and_coloc/`: SheepGTEx v0 51-tissue expression prevalence, 13-tissue co-expression, cis-eQTL recomputation, and Wakefield ABF colocalization.
- `scripts/05_figures_and_packaging/`: Publication-grade vector PDF / 300-DPI TIFF figure generation (Main Figures 1–6 and Additional file 1 Figures S1–S9) and submission packaging.

See `schemas/input_data_schemas.md` for complete genotype, phenotype, covariate, and public reference dataset schemas.
