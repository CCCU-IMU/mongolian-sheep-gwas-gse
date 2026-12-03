#!/bin/bash
set -euo pipefail

ROOT="/share/org/BGI/bgi_zhangsch/projects/mongolia_sheep_gwas/q2_upgrade_20261201"
ENVS="/share/org/BGI/bgi_zhangsch/miniforge3/envs"
PY="$ENVS/AG/bin/python"
GCTA="$ENVS/simgwas/bin/gcta64"
GEMMA="$ENVS/simgwas/bin/gemma"
PLINK2="$ENVS/simgwas/bin/plink2"

WORK="$ROOT/jobC_greml_mvlmm"
OUT="$ROOT/results/jobC_greml_mvlmm"
mkdir -p "$WORK" "$OUT"

echo "=== [1] Prepare GCTA & GEMMA phenotype/covariate files ==="
# Make double-id copy of main_qc with dummy pheno=1 in fam for GEMMA
"$PLINK2" --bfile "$ROOT/inputs/main_qc" --chr-set 26 --double-id --maf 0.05 --geno 0.05 \
  --threads 16 --make-bed --out "$WORK/main_qc_clean"
"$PY" -c "
import pandas as pd
f = pd.read_csv('$WORK/main_qc_clean.fam', sep=r'\s+', header=None, dtype=str)
f[5] = '1'
f.to_csv('$WORK/main_qc_clean.fam', sep=' ', index=False, header=False)
"

"$PY" "$ROOT/scripts/prep_jobC_phenos.py" \
  --fam "$WORK/main_qc_clean.fam" \
  --samples-tsv "$ROOT/inputs/samples.tsv" \
  --pheno-ewe "$ROOT/inputs/pheno_ewe.tsv" \
  --pheno-lamb "$ROOT/inputs/pheno_lamb_growth.tsv" \
  --derived-ewe "$ROOT/inputs/derived_pheno_ewe.tsv" \
  --derived-lamb "$ROOT/inputs/derived_pheno_lamb.tsv" \
  --outdir "$WORK/in"

echo "=== [2] Build GCTA GRM & run Univariate + Bivariate GREML ==="
"$GCTA" --bfile "$WORK/main_qc_clean" --autosome-num 26 --make-grm --thread-num 16 --out "$WORK/main_gcta_grm"

# Univariate h2_SNP
for tr in ewe_CG ewe_BW ewe_WH ewe_BL ewe_CD ewe_HH ewe_HW ewe_CC; do
  "$GCTA" --grm "$WORK/main_gcta_grm" --pheno "$WORK/in/gcta_${tr}.pheno" \
    --keep "$WORK/in/keep_ewe.txt" --covar "$WORK/in/gcta_ewe.covar" \
    --reml --thread-num 16 --out "$OUT/greml_${tr}" || true
done
for tr in CG_3m BW_3m BW_6m BW_0m CG_0m CG_6m WH_3m WH_6m BL_6m CC_3m; do
  "$GCTA" --grm "$WORK/main_gcta_grm" --pheno "$WORK/in/gcta_${tr}.pheno" \
    --keep "$WORK/in/keep_lamb.txt" --covar "$WORK/in/gcta_lamb.covar" \
    --reml --thread-num 16 --out "$OUT/greml_${tr}" || true
done

# Bivariate genetic correlations (within ewe, within lamb)
for pair in "ewe_CG ewe_BW" "ewe_CG ewe_CD" "ewe_CG ewe_WH" "ewe_BW ewe_WH"; do
  set -- $pair
  "$PY" -c "
import pandas as pd
a = pd.read_csv('$WORK/in/gcta_${1}.pheno', sep='\t', header=None, keep_default_na=False, dtype=str)
b = pd.read_csv('$WORK/in/gcta_${2}.pheno', sep='\t', header=None, keep_default_na=False, dtype=str)
a[3] = b[2]
a.to_csv('$WORK/in/biv_${1}_${2}.pheno', sep='\t', index=False, header=False, na_rep='NA')
"
  "$GCTA" --grm "$WORK/main_gcta_grm" --reml-bivar 1 2 \
    --pheno "$WORK/in/biv_${1}_${2}.pheno" --keep "$WORK/in/keep_ewe.txt" \
    --covar "$WORK/in/gcta_ewe.covar" --thread-num 16 --out "$OUT/bivar_${1}_${2}" || true
done

for pair in "CG_3m BW_3m" "CG_3m CG_6m" "BW_3m BW_6m" "BW_0m BW_3m" "CG_3m CD_3m"; do
  set -- $pair
  "$PY" -c "
import pandas as pd
a = pd.read_csv('$WORK/in/gcta_${1}.pheno', sep='\t', header=None, keep_default_na=False, dtype=str)
b = pd.read_csv('$WORK/in/gcta_${2}.pheno', sep='\t', header=None, keep_default_na=False, dtype=str)
a[3] = b[2]
a.to_csv('$WORK/in/biv_${1}_${2}.pheno', sep='\t', index=False, header=False, na_rep='NA')
"
  "$GCTA" --grm "$WORK/main_gcta_grm" --reml-bivar 1 2 \
    --pheno "$WORK/in/biv_${1}_${2}.pheno" --keep "$WORK/in/keep_lamb.txt" \
    --covar "$WORK/in/gcta_lamb.covar" --thread-num 16 --out "$OUT/bivar_${1}_${2}" || true
done

echo "=== [3] GEMMA Multivariate LMM (5 bundles) & Derived Integrative Traits ==="
(cd "$WORK" && "$GEMMA" -bfile main_qc_clean -gk 1 -o main_gemma_gk)
mkdir -p "$WORK/gemma_out"

for b in mvlmm_ewe_thorax mvlmm_ewe_frame mvlmm_lamb_BW mvlmm_lamb_CG mvlmm_lamb_3m_size; do
  (cd "$WORK" && "$GEMMA" -bfile main_qc_clean \
    -k "$WORK/output/main_gemma_gk.cXX.txt" \
    -c "$WORK/in/${b}.covar.txt" \
    -p "$WORK/in/${b}.pheno.txt" \
    -lmm 4 -n 1 2 3 -maf 0.05 -miss 0.05 \
    -outdir "$WORK/gemma_out" -o "$b")
  cp "$WORK/gemma_out/${b}.assoc.txt" "$OUT/${b}.assoc.txt"
done

for tr in ewe_size_PC1 ewe_size_PC2 ewe_CG_adj_BW lamb_0m_PC1 lamb_3m_PC1 lamb_6m_PC1 CG_3m_adj_BW BW_gain_0_3m BW_gain_3_6m BW_gain_0_6m CG_gain_0_3m CG_gain_3_6m CG_gain_0_6m; do
  (cd "$WORK" && "$GEMMA" -bfile main_qc_clean \
    -k "$WORK/output/main_gemma_gk.cXX.txt" \
    -c "$WORK/in/der_${tr}.covar.txt" \
    -p "$WORK/in/der_${tr}.pheno.txt" \
    -lmm 4 -maf 0.05 -miss 0.05 \
    -outdir "$WORK/gemma_out" -o "der_${tr}")
  cp "$WORK/gemma_out/der_${tr}.assoc.txt" "$OUT/der_${tr}.assoc.txt"
done

echo "=== [4] Correlated Joint Null Simulation (1,000 replicates across 46 traits) ==="
"$PY" "$ROOT/scripts/run_joint_null.py" \
  --plink-prefix "$ROOT/inputs/main_qc" \
  --samples-tsv "$ROOT/inputs/samples.tsv" \
  --pheno-ewe "$ROOT/inputs/pheno_ewe.tsv" \
  --pheno-lamb "$ROOT/inputs/pheno_lamb_growth.tsv" \
  --replicates 1000 \
  --outdir "$OUT"

echo "Job C GREML, mvLMM & joint null complete."
