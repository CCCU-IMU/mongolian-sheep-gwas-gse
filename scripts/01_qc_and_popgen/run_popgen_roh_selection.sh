#!/bin/bash
set -euo pipefail

ROOT="/share/org/BGI/bgi_zhangsch/projects/mongolia_sheep_gwas/q2_upgrade_20261201"
ENVS="/share/org/BGI/bgi_zhangsch/miniforge3/envs"
PY="$ENVS/AG/bin/python"
PLINK="$ENVS/simgwas/bin/plink"
PLINK2="$ENVS/simgwas/bin/plink2"
BEAGLE="$ENVS/simgwas/bin/beagle"
BCF="$ENVS/simgwas/bin/bcftools"
ADMIX="$ENVS/simtools/bin/admixture"
VCFTOOLS="$ENVS/uw_robustness/bin/vcftools"
SELSCAN="$ENVS/simpop/bin/selscan"
export PATH="$ENVS/simgwas/bin:$PATH"

WORK="$ROOT/jobB_popgen"
OUT="$ROOT/results/jobB_popgen"
mkdir -p "$WORK" "$OUT"

echo "=== [1] Build clean 4-breed autosomal dataset (MAIN 366, HU 29, STH 28, EF 47) ==="
"$PY" -c "
import pandas as pd
s = pd.read_csv('$ROOT/inputs/samples.tsv', sep='\t').set_index('IID')
fam = pd.read_csv('$ROOT/inputs/all480_raw.fam', sep=r'\s+', header=None, dtype=str, names=['fid','iid','pid','mid','sex','ph'])
keep = (
    s.loc[fam['iid'], 'in_main_qc'].eq(1)
    | (s.loc[fam['iid'], 'population'].isin(['HU','STH','EF']) & (s.loc[fam['iid'], 'call_rate'] >= 0.90) & s.loc[fam['iid'], 'duplicate_of'].isna())
)
sub = fam.loc[keep.to_numpy(), ['fid','iid']].copy()
sub['pop'] = s.loc[sub['iid'], 'population'].to_numpy()
sub[['fid','iid']].to_csv('$WORK/keep_4breed.txt', sep='\t', index=False, header=False)
for p, grp in sub.groupby('pop'):
    grp[['fid','iid']].to_csv(f'$WORK/keep_{p}.txt', sep='\t', index=False, header=False)
sub[['fid','iid','pop']].to_csv('$WORK/sample_pop_map.tsv', sep='\t', index=False)
print('4-breed sample counts:', sub['pop'].value_counts().to_dict())
"

"$PLINK2" --bfile "$ROOT/inputs/all480_raw" --chr-set 26 --chr 1-26 \
  --keep "$WORK/keep_4breed.txt" --geno 0.05 --maf 0.01 \
  --threads 16 --make-bed --out "$WORK/breed4_auto"

echo "=== [2] PCA, Heterozygosity & ADMIXTURE (K=2..6) ==="
"$PLINK2" --bfile "$WORK/breed4_auto" --chr-set 26 --indep-pairwise 50 10 0.2 --threads 16 --out "$WORK/pruned"
"$PLINK2" --bfile "$WORK/breed4_auto" --chr-set 26 --extract "$WORK/pruned.prune.in" --make-bed --out "$WORK/breed4_pruned"
"$PLINK2" --bfile "$WORK/breed4_pruned" --chr-set 26 --pca 10 --threads 16 --out "$OUT/breed4_pca"
"$PLINK" --bfile "$WORK/breed4_auto" --chr-set 26 --het --out "$OUT/breed4_het"

# ADMIXTURE requires integer chromosomes <= 26 & no missing/weird FID issues; run inside WORK/admix
mkdir -p "$WORK/admix"
(cd "$WORK/admix" && for K in 2 3 4 5 6; do
  "$ADMIX" --cv=5 -j16 "$WORK/breed4_pruned.bed" "$K" > "admix_K${K}.log" 2>&1
done)
cp "$WORK/admix"/*.Q "$WORK/admix"/*.log "$OUT/"

echo "=== [3] Per-breed LD decay (up to 1 Mb) & ROH ==="
for pop in MAIN HU STH EF; do
  "$PLINK" --bfile "$WORK/breed4_auto" --chr-set 26 --keep "$WORK/keep_${pop}.txt" \
    --maf 0.05 --thin 0.25 --r2 --ld-window-kb 1000 --ld-window 99999 --ld-window-r2 0 \
    --threads 16 --out "$WORK/ld_${pop}"
  "$PLINK" --bfile "$WORK/breed4_auto" --chr-set 26 --keep "$WORK/keep_${pop}.txt" \
    --homozyg --homozyg-window-snp 50 --homozyg-snp 50 --homozyg-kb 1000 \
    --homozyg-density 50 --homozyg-gap 1000 --homozyg-window-het 1 --homozyg-window-missing 5 \
    --out "$OUT/roh_${pop}"
done

echo "=== [4] Windowed Fst & Nucleotide Diversity (pi) ==="
"$PLINK2" --bfile "$WORK/breed4_auto" --chr-set 26 --export vcf-iid bgz --threads 16 --out "$WORK/breed4_auto"
for pop in MAIN HU STH EF; do
  awk '{print $2}' "$WORK/keep_${pop}.txt" > "$WORK/vcf_ids_${pop}.txt"
  "$VCFTOOLS" --gzvcf "$WORK/breed4_auto.vcf.gz" --keep "$WORK/vcf_ids_${pop}.txt" \
    --window-pi 50000 --window-pi-step 25000 --out "$OUT/pi_${pop}"
done
for comp in HU STH EF; do
  "$VCFTOOLS" --gzvcf "$WORK/breed4_auto.vcf.gz" \
    --weir-fst-pop "$WORK/vcf_ids_MAIN.txt" --weir-fst-pop "$WORK/vcf_ids_${comp}.txt" \
    --fst-window-size 50000 --fst-window-step 25000 --out "$OUT/fst_MAIN_vs_${comp}"
done

echo "=== [5] Per-chromosome Beagle phasing + selscan iHS & XP-EHH ==="
mkdir -p "$WORK/phased" "$WORK/selscan"
for chr in $(seq 1 26); do
  "$BCF" view -r "$chr" "$WORK/breed4_auto.vcf.gz" -Oz -o "$WORK/phased/chr${chr}.vcf.gz"
  "$BEAGLE" gt="$WORK/phased/chr${chr}.vcf.gz" out="$WORK/phased/chr${chr}_phased" nthreads=16
  # Build physical-as-genetic map (1 Mb = 1 cM approximation for Oar_v3.1)
  "$BCF" query -f "%CHROM\t%ID\t%POS\n" "$WORK/phased/chr${chr}_phased.vcf.gz" \
    | awk '{printf "%s\t%s\t%.6f\t%s\n", $1, $2, $3/1e6, $4}' > "$WORK/phased/chr${chr}.map"

  "$BCF" view -S "$WORK/vcf_ids_MAIN.txt" "$WORK/phased/chr${chr}_phased.vcf.gz" -Oz -o "$WORK/phased/MAIN_chr${chr}.vcf.gz"
  "$SELSCAN" --ihs --vcf "$WORK/phased/MAIN_chr${chr}.vcf.gz" --map "$WORK/phased/chr${chr}.map" \
    --maf 0.05 --threads 16 --out "$WORK/selscan/MAIN_chr${chr}" || true

  for comp in HU STH EF; do
    "$BCF" view -S "$WORK/vcf_ids_${comp}.txt" "$WORK/phased/chr${chr}_phased.vcf.gz" -Oz -o "$WORK/phased/${comp}_chr${chr}.vcf.gz"
    "$SELSCAN" --xpehh --vcf "$WORK/phased/MAIN_chr${chr}.vcf.gz" --vcf-ref "$WORK/phased/${comp}_chr${chr}.vcf.gz" \
      --map "$WORK/phased/chr${chr}.map" --threads 16 --out "$WORK/selscan/MAIN_vs_${comp}_chr${chr}" || true
  done
done

"$PY" "$ROOT/scripts/summarize_popgen.py" \
  --work "$WORK" --out "$OUT" \
  --refseq "$ROOT/inputs/ncbiRefSeq_oviAri3.txt.gz"
echo "Job B popgen, ROH & selection complete."
