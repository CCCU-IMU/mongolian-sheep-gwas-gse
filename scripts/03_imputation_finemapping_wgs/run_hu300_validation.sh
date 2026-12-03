#!/bin/bash
set -euo pipefail

ROOT="/share/org/BGI/bgi_zhangsch/projects/mongolia_sheep_gwas/q2_upgrade_20261201"
ENVS="/share/org/BGI/bgi_zhangsch/miniforge3/envs"
PY="$ENVS/AG/bin/python"
BCF="$ENVS/simgwas/bin/bcftools"
PLINK="$ENVS/simgwas/bin/plink"
PLINK2="$ENVS/simgwas/bin/plink2"
GEMMA="$ENVS/simgwas/bin/gemma"
export PATH="$ENVS/simgwas/bin:$PATH"

PUB="$ROOT/public_ref"
WORK="$ROOT/jobA_hu300"
OUT="$ROOT/results/jobA_hu300"
mkdir -p "$WORK" "$OUT"

echo "=== [1] Parse Hu300 phenotypes ==="
if [ ! -s "$WORK/hu300_matched_pheno.tsv" ] || [ ! -s "$WORK/hu300_keep_vcf.txt" ] || [ ! -s "$WORK/hu300_keep_plink.txt" ]; then
  "$PY" "$ROOT/scripts/parse_hu300_pheno.py" \
    --pdf "$PUB/ab-250716-Supplement-7.pdf" \
    --vcf "$PUB/SNP300.vcf.gz" \
    --bcftools "$BCF" \
    --outdir "$WORK"
else
  echo "Hu300 matched phenotypes already parsed; reusing $WORK/hu300_matched_pheno.tsv"
fi

# Build RefSeq -> numeric chromosome rename map (NC_056054.1..NC_056079.1 -> 1..26)
: > "$WORK/chr_rename.txt"
for i in $(seq 1 26); do
  num=$((56053 + i))
  printf "NC_0%d.1\t%d\n" "$num" "$i" >> "$WORK/chr_rename.txt"
done

echo "=== [2] Extract ±2 Mb windows (SNP + SV) & chr18/chr13 panels for imputation ==="
# Note: SNP300/SV300 use NC_056066.1 (chr13) and NC_056071.1 (chr18)
if [ ! -s "$WORK/hu300_regions_snps.vcf.gz" ] || [ ! -s "$WORK/hu300_regions_snps.vcf.gz.csi" ]; then
  "$BCF" view -S "$WORK/hu300_keep_vcf.txt" -r "NC_056066.1:65200000-69250000,NC_056071.1:9650000-16550000" \
    --threads 8 -Ou "$PUB/SNP300.vcf.gz" \
    | "$BCF" annotate --rename-chrs "$WORK/chr_rename.txt" -Ou \
    | "$BCF" view -m2 -M2 -v snps -q 0.01:minor -Oz -o "$WORK/hu300_regions_snps.vcf.gz"
  "$BCF" index -f "$WORK/hu300_regions_snps.vcf.gz"
else
  echo "Reusing existing $WORK/hu300_regions_snps.vcf.gz"
fi

# SV300.vcf.gz uses NGDC sequencing IDs (23102890D_23102890D...) rather than farm IDs; extract region-only SVs across all 300 Hu sheep without -S
"$BCF" view -r "NC_056066.1:65200000-69250000,NC_056071.1:9650000-16550000" \
  --threads 4 -Ou "$PUB/SV300.vcf.gz" \
  | "$BCF" annotate --rename-chrs "$WORK/chr_rename.txt" -Oz -o "$WORK/hu300_regions_svs.vcf.gz"
"$BCF" index -f "$WORK/hu300_regions_svs.vcf.gz"

"$PY" -c "
import gzip, pandas as pd
peaks = [
    ('OAR18:11.40Mb', '18', 11652243),
    ('OAR18:14.29Mb', '18', 14510411),
    ('OAR13:66.81Mb', '13', 67216297),
]
rows = []
with gzip.open('$WORK/hu300_regions_svs.vcf.gz', 'rt') as f:
    for ln in f:
        if ln.startswith('#'):
            continue
        p = ln.rstrip('\n').split('\t')
        ch, pos, vid, ref, alt = p[0], int(p[1]), p[2], p[3], p[4]
        matched = [(loc, abs(pos - pk)) for loc, c, pk in peaks if c == ch and abs(pos - pk) <= 500000]
        if not matched:
            continue
        n_called = 0
        n_alt = 0
        n_car = 0
        for g in p[9:]:
            gt = g.split(':', 1)[0]
            if '.' in gt:
                continue
            alleles = gt.replace('|', '/').split('/')
            if len(alleles) != 2:
                continue
            ac = sum(1 for a in alleles if a != '0')
            n_called += 1
            n_alt += ac
            if ac > 0:
                n_car += 1
        af = (n_alt / (2.0 * n_called)) if n_called > 0 else float('nan')
        for loc, dist in matched:
            rows.append({
                'locus': loc, 'chrom': ch, 'pos': pos, 'id': vid,
                'ref': ref, 'alt': alt, 'dist_bp': dist,
                'n_called': n_called, 'n_alt_alleles': n_alt,
                'af_alt': round(af, 6) if n_called > 0 else float('nan'),
                'n_carriers': n_car,
            })
df = pd.DataFrame(rows, columns=['locus', 'chrom', 'pos', 'id', 'ref', 'alt', 'dist_bp', 'n_called', 'n_alt_alleles', 'af_alt', 'n_carriers'])
if not df.empty:
    df = df.sort_values(['locus', 'dist_bp', 'pos'])
df.to_csv('$OUT/hu300_nearby_svs.tsv', sep='\t', index=False)
print(f'Wrote {len(df)} nearby SV records (±500 kb) to $OUT/hu300_nearby_svs.tsv')
"

echo "=== [3] Build genome-wide Hu300 GRM (thin + LD-pruned autosomes) ==="
AUTO_CHRS=$(for i in $(seq 1 26); do printf "NC_0%d.1," "$((56053 + i))"; done | sed 's/,$//')
"$PLINK2" --vcf "$PUB/SNP300.vcf.gz" --keep "$WORK/hu300_keep_plink.txt" --double-id \
  --allow-extra-chr --chr "$AUTO_CHRS" --snps-only just-acgt --max-alleles 2 --maf 0.05 --geno 0.05 \
  --set-all-var-ids '@:#:$r:$a' --bp-space 2500 --threads 16 --make-bed --out "$WORK/hu300_thin"
"$PLINK2" --bfile "$WORK/hu300_thin" --allow-extra-chr \
  --indep-pairwise 50 10 0.2 --threads 16 --out "$WORK/hu300_prune"
"$PLINK2" --bfile "$WORK/hu300_thin" --allow-extra-chr --extract "$WORK/hu300_prune.prune.in" \
  --indiv-sort n --make-bed --out "$WORK/hu300_grm_panel"
"$PY" -c "
import pandas as pd
m = {f'NC_0{56053+i}.1': str(i) for i in range(1, 27)}
b = pd.read_csv('$WORK/hu300_grm_panel.bim', sep='\t', header=None, dtype=str)
b[0] = b[0].map(lambda x: m.get(x, x))
b.to_csv('$WORK/hu300_grm_panel.bim', sep='\t', index=False, header=False)
"
# Compute centered GRM in GEMMA (dummy phenotype in fam col 6 = 1 so GEMMA accepts all rows)
"$PY" -c "
import pandas as pd
f = pd.read_csv('$WORK/hu300_grm_panel.fam', sep=r'\s+', header=None, dtype=str)
f[5] = '1'
f.to_csv('$WORK/hu300_grm_panel.fam', sep=' ', index=False, header=False)
"
(cd "$WORK" && "$GEMMA" -bfile hu300_grm_panel -gk 1 -o hu300_gk)

echo "=== [4] Convert regional SNPs + SVs to PLINK and run GEMMA LMM ==="
"$PLINK2" --vcf "$WORK/hu300_regions_snps.vcf.gz" --double-id --chr-set 26 \
  --indiv-sort n --set-all-var-ids '@:#:$r:$a' --make-bed --out "$WORK/hu300_reg"
# Verify exact .fam alignment with hu300_grm_panel.fam
"$PY" -c "
import pandas as pd
f = pd.read_csv('$WORK/hu300_reg.fam', sep=r'\s+', header=None, dtype=str)
fg = pd.read_csv('$WORK/hu300_grm_panel.fam', sep=r'\s+', header=None, dtype=str)
assert f[1].tolist() == fg[1].tolist(), 'Hu300 FAM order mismatch with GRM!'
f[5] = '1'
f.to_csv('$WORK/hu300_reg.fam', sep=' ', index=False, header=False)
"

"$PY" "$ROOT/scripts/prep_gemma_inputs.py" \
  --mode hu300 --fam "$WORK/hu300_reg.fam" \
  --pheno-tsv "$WORK/hu300_matched_pheno.tsv" \
  --outdir "$WORK/gemma_in"

mkdir -p "$WORK/gemma_out"
for tr in CG BW BH BL CBC; do
  (cd "$WORK" && "$GEMMA" -bfile hu300_reg \
    -k "$WORK/output/hu300_gk.cXX.txt" \
    -c "$WORK/gemma_in/hu300_all.covar.txt" \
    -p "$WORK/gemma_in/hu300_all_${tr}.pheno.txt" \
    -lmm 4 -maf 0.01 -miss 0.1 \
    -outdir "$WORK/gemma_out" -o "hu300_all_${tr}")
done
for tr in CG BW BH BL CBC litter_size; do
  (cd "$WORK" && "$GEMMA" -bfile hu300_reg \
    -k "$WORK/output/hu300_gk.cXX.txt" \
    -c "$WORK/gemma_in/hu300_ewe.covar.txt" \
    -p "$WORK/gemma_in/hu300_ewe_${tr}.pheno.txt" \
    -lmm 4 -maf 0.01 -miss 0.1 \
    -outdir "$WORK/gemma_out" -o "hu300_ewe_${tr}")
done

echo "=== [5] Check SV genotypes & LD with lead SNPs ==="
run_ld_by_pos() {
  local chr="$1" pos="$2" outname="$3"
  local sid
  sid=$(awk -v c="$chr" -v p="$pos" '$1==c && $4==p {print $2; exit}' "$WORK/hu300_reg.bim")
  if [ -n "$sid" ]; then
    "$PLINK" --bfile "$WORK/hu300_reg" --chr-set 26 --snp "$sid" --r2 --ld-window-kb 1000 --ld-window 99999 --ld-window-r2 0.2 --out "$OUT/$outname" || true
  else
    echo "Warning: lead SNP at ${chr}:${pos} not found in $WORK/hu300_reg.bim"
  fi
}
run_ld_by_pos 18 11652243 ld_hu300_eweCG
run_ld_by_pos 18 14510411 ld_hu300_CG3m
run_ld_by_pos 13 67216297 ld_hu300_BW

"$PY" "$ROOT/scripts/summarize_hu300_meta.py" --gemma-dir "$WORK/gemma_out" --outdir "$OUT"
echo "Hu300 validation & meta-analysis complete."
