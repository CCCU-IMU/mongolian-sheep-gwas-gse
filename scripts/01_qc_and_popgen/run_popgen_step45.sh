#!/bin/bash
set -euo pipefail

ROOT="/share/org/BGI/bgi_zhangsch/projects/mongolia_sheep_gwas/q2_upgrade_20261201"
ENVS="/share/org/BGI/bgi_zhangsch/miniforge3/envs"
PY="$ENVS/AG/bin/python"
PLINK="$ENVS/simgwas/bin/plink"
BEAGLE="$ENVS/simgwas/bin/beagle"
BCF="$ENVS/simgwas/bin/bcftools"
BGZIP="$ENVS/simgwas/bin/bgzip"
VCFTOOLS="$ENVS/uw_robustness/bin/vcftools"
SELSCAN="$ENVS/simpop/bin/selscan"
export PATH="$ENVS/simgwas/bin:$PATH"

WORK="$ROOT/jobB_popgen"
OUT="$ROOT/results/jobB_popgen"
mkdir -p "$WORK" "$OUT"

echo "=== [4] Ensure VCFv4.2 for vcftools & run windowed Fst + pi (skip if already complete) ==="
if [ ! -s "$WORK/breed4_auto_v42.vcf.gz" ]; then
  gzip -dc "$WORK/breed4_auto.vcf.gz" | sed '1s/^##fileformat=VCFv4\.3/##fileformat=VCFv4.2/' | "$BGZIP" -@ 8 -c > "$WORK/breed4_auto_v42.vcf.gz"
  "$BCF" index -f "$WORK/breed4_auto_v42.vcf.gz"
fi

if [ ! -s "$OUT/fst_MAIN_vs_EF.windowed.weir.fst" ]; then
  for pop in MAIN HU STH EF; do
    awk '{print $2}' "$WORK/keep_${pop}.txt" > "$WORK/vcf_ids_${pop}.txt"
    "$VCFTOOLS" --gzvcf "$WORK/breed4_auto_v42.vcf.gz" --keep "$WORK/vcf_ids_${pop}.txt" \
      --window-pi 50000 --window-pi-step 25000 --out "$OUT/pi_${pop}"
  done
  for comp in HU STH EF; do
    "$VCFTOOLS" --gzvcf "$WORK/breed4_auto_v42.vcf.gz" \
      --weir-fst-pop "$WORK/vcf_ids_MAIN.txt" --weir-fst-pop "$WORK/vcf_ids_${comp}.txt" \
      --fst-window-size 50000 --fst-window-step 25000 --out "$OUT/fst_MAIN_vs_${comp}"
  done
else
  echo "Step [4] pi & Fst files already exist; skipping."
fi

echo "=== [5] Per-chromosome Beagle phasing + selscan iHS & XP-EHH ==="
mkdir -p "$WORK/phased" "$WORK/selscan"
for chr in $(seq 1 26); do
  if [ ! -s "$WORK/phased/chr${chr}_phased.vcf.gz" ]; then
    "$BCF" view -r "$chr" "$WORK/breed4_auto_v42.vcf.gz" -Oz -o "$WORK/phased/chr${chr}.vcf.gz"
    "$BEAGLE" gt="$WORK/phased/chr${chr}.vcf.gz" out="$WORK/phased/chr${chr}_phased" nthreads=16
  else
    echo "chr${chr}_phased.vcf.gz already exists; reusing."
  fi

  "$PY" "$ROOT/scripts/subset_phased_vcf.py" \
    --vcf "$WORK/phased/chr${chr}_phased.vcf.gz" \
    --chrom "$chr" \
    --phased-dir "$WORK/phased" \
    --work-dir "$WORK"

  "$SELSCAN" --ihs --vcf "$WORK/phased/MAIN_chr${chr}.vcf.gz" --map "$WORK/phased/chr${chr}.map" \
    --maf 0.05 --threads 16 --out "$WORK/selscan/MAIN_chr${chr}" || true

  for comp in HU STH EF; do
    "$SELSCAN" --xpehh --vcf "$WORK/phased/MAIN_chr${chr}.vcf.gz" --vcf-ref "$WORK/phased/${comp}_chr${chr}.vcf.gz" \
      --map "$WORK/phased/chr${chr}.map" --threads 16 --out "$WORK/selscan/MAIN_vs_${comp}_chr${chr}" || true
  done
done

"$PY" "$ROOT/scripts/summarize_popgen.py" \
  --work "$WORK" --out "$OUT" \
  --refseq "$ROOT/inputs/ncbiRefSeq_oviAri3.txt.gz"
echo "Job B2 continuation complete."
