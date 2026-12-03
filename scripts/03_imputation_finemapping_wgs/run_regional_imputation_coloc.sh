#!/bin/bash
set -euo pipefail

ROOT="/share/org/BGI/bgi_zhangsch/projects/mongolia_sheep_gwas/q2_upgrade_20261201"
ENVS="/share/org/BGI/bgi_zhangsch/miniforge3/envs"
PY="$ENVS/AG/bin/python"
BCF="$ENVS/simgwas/bin/bcftools"
PLINK="$ENVS/simgwas/bin/plink"
PLINK2="$ENVS/simgwas/bin/plink2"
GEMMA="$ENVS/simgwas/bin/gemma"
BEAGLE="$ENVS/simgwas/bin/beagle"
export PATH="$ENVS/simgwas/bin:$PATH"

PUB="$ROOT/public_ref"
WORK="$ROOT/jobA_impute"
OUT="$ROOT/results/jobA_impute_coloc"
mkdir -p "$WORK" "$OUT"

echo "=== [1] Extract Hu300 chr18 & chr13 reference panels (MAF >= 0.01) ==="
if [ ! -s "$WORK/ref_chr18.vcf.gz" ] || [ ! -s "$WORK/ref_chr18_sites.tsv" ]; then
  "$BCF" view -S "$ROOT/jobA_hu300/hu300_keep_vcf.txt" -r "NC_056071.1" --threads 8 -Ou "$PUB/SNP300.vcf.gz" \
    | "$BCF" view -m2 -M2 -v snps -q 0.01:minor -Oz -o "$WORK/ref_chr18.vcf.gz"
  "$BCF" index -f "$WORK/ref_chr18.vcf.gz"
  "$BCF" query -f "%CHROM\t%POS\t%REF\t%ALT\n" "$WORK/ref_chr18.vcf.gz" > "$WORK/ref_chr18_sites.tsv"
else
  echo "Reusing existing ref_chr18.vcf.gz and sites."
fi

if [ ! -s "$WORK/ref_chr13.vcf.gz" ] || [ ! -s "$WORK/ref_chr13_sites.tsv" ]; then
  "$BCF" view -S "$ROOT/jobA_hu300/hu300_keep_vcf.txt" -r "NC_056066.1" --threads 8 -Ou "$PUB/SNP300.vcf.gz" \
    | "$BCF" view -m2 -M2 -v snps -q 0.01:minor -Oz -o "$WORK/ref_chr13.vcf.gz"
  "$BCF" index -f "$WORK/ref_chr13.vcf.gz"
  "$BCF" query -f "%CHROM\t%POS\t%REF\t%ALT\n" "$WORK/ref_chr13.vcf.gz" > "$WORK/ref_chr13_sites.tsv"
else
  echo "Reusing existing ref_chr13.vcf.gz and sites."
fi

echo "=== [2] Lift over Mongolian + Hu chip chr18 & chr13 to ARS-UI_Ramb_v2.0 ==="
add_contig_and_index() {
  local vcf="$1" racc="$2" clen="$3"
  local hdr="${vcf%.vcf.gz}.hdr.txt"
  local tmp="${vcf%.vcf.gz}.rehdr.vcf.gz"
  "$PY" -c "
import gzip
vcf, hdr, racc, clen = '$vcf', '$hdr', '$racc', '$clen'
has_c = False
lines = []
with gzip.open(vcf, 'rt') as f:
    for ln in f:
        if ln.startswith('##contig=<ID='):
            has_c = True
        if ln.startswith('##'):
            lines.append(ln)
        elif ln.startswith('#CHROM'):
            if not has_c:
                lines.append(f'##contig=<ID={racc},length={clen}>\n')
            lines.append(ln)
            break
with open(hdr, 'w') as out:
    out.writelines(lines)
"
  "$BCF" reheader -h "$hdr" "$vcf" -o "$tmp"
  mv -f "$tmp" "$vcf"
  rm -f "$hdr"
  "$BCF" index -f "$vcf"
}

for cinfo in "18 NC_056071.1 67965829" "13 NC_056066.1 83496487"; do
  set -- $cinfo
  cnum=$1
  racc=$2
  clen=$3
  if [ ! -s "$WORK/chip_chr${cnum}.vcf.gz" ]; then
    "$PY" "$ROOT/scripts/lift_and_impute_coloc.py" \
      --plink-prefix "$ROOT/inputs/all480_raw" \
      --samples-tsv "$ROOT/inputs/samples.tsv" \
      --chain "$ROOT/inputs/oviAri3ToGCF_016772045.1.over.chain.gz" \
      --ref-sites "$WORK/ref_chr${cnum}_sites.tsv" \
      --chrom "$cnum" --ref-acc "$racc" \
      --out-vcf "$WORK/chip_chr${cnum}.vcf.gz"
  else
    echo "Reusing existing chip_chr${cnum}.vcf.gz"
  fi

  echo "=== [2b] Phase reference & impute chr${cnum} with Beagle 5.5 ==="
  if [ -s "$WORK/ref_chr${cnum}_phased.vcf.gz" ] && [ -s "$WORK/ref_chr${cnum}_phased.log" ] && grep -q "beagle.*finished" "$WORK/ref_chr${cnum}_phased.log"; then
    echo "Reusing completed ref_chr${cnum}_phased.vcf.gz"
  else
    rm -f "$WORK/ref_chr${cnum}_phased.vcf.gz" "$WORK/ref_chr${cnum}_phased.vcf.gz.csi"
    "$BEAGLE" -Xms4g -Xmx48g gt="$WORK/ref_chr${cnum}.vcf.gz" out="$WORK/ref_chr${cnum}_phased" nthreads=16
  fi
  add_contig_and_index "$WORK/ref_chr${cnum}_phased.vcf.gz" "$racc" "$clen"

  # Mask 10% of chip SNPs for empirical imputation accuracy check
  "$PY" -c "
import gzip, random
random.seed(20261201)
masked = []
with gzip.open('$WORK/chip_chr${cnum}.vcf.gz', 'rt') as fin, gzip.open('$WORK/chip_chr${cnum}_masked.vcf.gz', 'wt') as fout:
    for ln in fin:
        if ln.startswith('#'):
            fout.write(ln)
            continue
        p = ln.split('\t', 4)
        if random.random() < 0.10:
            masked.append(f'{p[0]}\t{p[1]}\t{p[2]}')
        else:
            fout.write(ln)
with open('$WORK/masked_chr${cnum}.tsv', 'w') as mf:
    mf.write('\n'.join(masked) + '\n')
"
  "$BEAGLE" -Xms4g -Xmx48g gt="$WORK/chip_chr${cnum}_masked.vcf.gz" ref="$WORK/ref_chr${cnum}_phased.vcf.gz" \
    out="$WORK/imp_masked_chr${cnum}" impute=true nthreads=16

  "$PY" -c "
import gzip, numpy as np
# Compute Pearson r^2 between true masked chip genotypes and Beagle DS
truth = {}
with gzip.open('$WORK/chip_chr${cnum}.vcf.gz', 'rt') as f:
    for ln in f:
        if ln.startswith('#'): continue
        p = ln.rstrip('\n').split('\t')
        truth[(p[0], int(p[1]))] = [0 if g=='0/0' else (1 if g in ('0/1','1/0') else (2 if g=='1/1' else np.nan)) for g in p[9:]]
masked_keys = set()
with open('$WORK/masked_chr${cnum}.tsv') as f:
    for ln in f:
        if ln.strip():
            a, b, _ = ln.strip().split('\t')
            masked_keys.add((a, int(b)))
r2s = []
with gzip.open('$WORK/imp_masked_chr${cnum}.vcf.gz', 'rt') as f:
    for ln in f:
        if ln.startswith('#'): continue
        p = ln.rstrip('\n').split('\t')
        key = (p[0], int(p[1]))
        if key not in masked_keys or key not in truth: continue
        t_arr = np.array(truth[key], dtype=float)
        fmt = p[8].split(':')
        ds_i = fmt.index('DS')
        ds_arr = np.array([float(x.split(':')[ds_i]) for x in p[9:]], dtype=float)
        ok = np.isfinite(t_arr) & np.isfinite(ds_arr)
        if ok.sum() > 10 and np.std(t_arr[ok]) > 0 and np.std(ds_arr[ok]) > 0:
            r2s.append(np.corrcoef(t_arr[ok], ds_arr[ok])[0, 1] ** 2)
with open('$OUT/imputation_accuracy_chr${cnum}.txt', 'w') as o:
    o.write(f'n_masked_eval={len(r2s)}\tmean_r2={np.mean(r2s):.4f}\tmedian_r2={np.median(r2s):.4f}\n')
print(f'Chr${cnum} masked imputation accuracy: n={len(r2s)} mean_r2={np.mean(r2s):.4f} median_r2={np.median(r2s):.4f}')
"

  # Full imputation using ALL chip SNPs
  "$BEAGLE" -Xms4g -Xmx48g gt="$WORK/chip_chr${cnum}.vcf.gz" ref="$WORK/ref_chr${cnum}_phased.vcf.gz" \
    out="$WORK/imp_chr${cnum}" impute=true nthreads=16
  add_contig_and_index "$WORK/imp_chr${cnum}.vcf.gz" "$racc" "$clen"
done

echo "=== [3] Extract ±1.5 Mb around candidate peaks (DR2 >= 0.6, MAF >= 0.05) & run GEMMA ==="
# Convert imputed regions to PLINK and run GEMMA using main_qc GRM
"$BCF" view -r "NC_056071.1:9900000-16050000" -i 'INFO/DR2>=0.6' -q 0.05:minor \
  "$WORK/imp_chr18.vcf.gz" -Oz -o "$WORK/imp_reg18.vcf.gz"
"$BCF" index -f "$WORK/imp_reg18.vcf.gz"
"$BCF" view -r "NC_056066.1:65700000-68750000" -i 'INFO/DR2>=0.6' -q 0.05:minor \
  "$WORK/imp_chr13.vcf.gz" -Oz -o "$WORK/imp_reg13.vcf.gz"
"$BCF" index -f "$WORK/imp_reg13.vcf.gz"
"$BCF" concat "$WORK/imp_reg13.vcf.gz" "$WORK/imp_reg18.vcf.gz" -Ou \
  | "$BCF" annotate --rename-chrs "$ROOT/jobA_hu300/chr_rename.txt" -Oz -o "$WORK/imp_regions.vcf.gz"

"$PLINK2" --vcf "$WORK/imp_regions.vcf.gz" --double-id --chr-set 26 \
  --set-all-var-ids '@:#:$r:$a' --make-bed --out "$WORK/imp_regions"
# Keep only MAIN_QC samples matching main_qc.fam for GRM
"$PY" -c "
import pandas as pd
fam_imp = pd.read_csv('$WORK/imp_regions.fam', sep=r'\s+', header=None, dtype=str)
fam_main = pd.read_csv('$ROOT/inputs/main_qc.fam', sep=r'\s+', header=None, dtype=str)
keep = fam_main[[0, 1]].copy()
# Use IID for both FID/IID because imp_regions uses --double-id
pd.DataFrame({'FID': fam_main[1], 'IID': fam_main[1]}).to_csv('$WORK/keep_main_doubleid.txt', sep='\t', index=False, header=False)
"
"$PLINK2" --bfile "$WORK/imp_regions" --chr-set 26 --keep "$WORK/keep_main_doubleid.txt" \
  --indiv-sort n --make-bed --out "$WORK/imp_main"

# Build main_qc centered GRM in GEMMA
"$PLINK2" --bfile "$ROOT/inputs/main_qc" --chr-set 26 --maf 0.05 --geno 0.05 --indiv-sort n --make-bed --out "$WORK/main_grm_in"
"$PY" -c "
import pandas as pd
f = pd.read_csv('$WORK/main_grm_in.fam', sep=r'\s+', header=None, dtype=str)
f2 = pd.read_csv('$WORK/imp_main.fam', sep=r'\s+', header=None, dtype=str)
assert f[1].tolist() == f2[1].tolist(), 'Mongolian imputed FAM order mismatch with GRM!'
f[5] = '1'
f.to_csv('$WORK/main_grm_in.fam', sep=' ', index=False, header=False)
f2[5] = '1'
f2.to_csv('$WORK/imp_main.fam', sep=' ', index=False, header=False)
"
(cd "$WORK" && "$GEMMA" -bfile main_grm_in -gk 1 -o main_gk)

"$PY" "$ROOT/scripts/prep_gemma_inputs.py" \
  --mode mongol --fam "$WORK/imp_main.fam" \
  --samples-tsv "$ROOT/inputs/samples.tsv" \
  --pheno-ewe "$ROOT/inputs/pheno_ewe.tsv" \
  --pheno-lamb "$ROOT/inputs/pheno_lamb_growth.tsv" \
  --outdir "$WORK/gemma_imp_in"

mkdir -p "$WORK/gemma_imp_out"
for tr in ewe_CG CG_3m BW_3m BW_6m; do
  (cd "$WORK" && "$GEMMA" -bfile imp_main \
    -k "$WORK/output/main_gk.cXX.txt" \
    -c "$WORK/gemma_imp_in/mongol_${tr}.covar.txt" \
    -p "$WORK/gemma_imp_in/mongol_${tr}.pheno.txt" \
    -lmm 4 -maf 0.05 -miss 0.1 \
    -outdir "$WORK/gemma_imp_out" -o "imp_${tr}")
  cp "$WORK/gemma_imp_out/imp_${tr}.assoc.txt" "$OUT/imp_${tr}.assoc.txt"
done

echo "=== [4] Run Bayesian ABF Colocalization with SheepGTEx Liver/Kidney cis-eQTL ==="
"$PY" "$ROOT/scripts/run_coloc.py" \
  --gwas-assoc "$OUT/imp_ewe_CG.assoc.txt" \
  --eqtl-tsv "$ROOT/inputs/MCTP2_Liver_recomputed_cis.tsv.gz" \
  --trait-sd 6.548 --label "ewe_CG_vs_MCTP2_Liver" \
  --out-prefix "$OUT/MCTP2_Liver"

"$PY" "$ROOT/scripts/run_coloc.py" \
  --gwas-assoc "$OUT/imp_CG_3m.assoc.txt" \
  --eqtl-tsv "$ROOT/inputs/SLCO3A1_Kidney_recomputed_cis.tsv.gz" \
  --trait-sd 6.412 --label "CG_3m_vs_SLCO3A1_Kidney" \
  --out-prefix "$OUT/SLCO3A1_Kidney"

echo "=== [5] Refresh Hu300 regional LD buddies (--ld-snp) ==="
for item in "18 11652243 ld_hu300_eweCG" "18 14510411 ld_hu300_CG3m" "13 67216297 ld_hu300_BW"; do
  set -- $item
  sid=$(awk -v c="$1" -v p="$2" '$1==c && $4==p {print $2; exit}' "$ROOT/jobA_hu300/hu300_reg.bim")
  if [ -n "$sid" ]; then
    "$PLINK" --bfile "$ROOT/jobA_hu300/hu300_reg" --chr-set 26 --allow-no-sex \
      --ld-snp "$sid" --r2 --ld-window-kb 1000 --ld-window 99999 --ld-window-r2 0.2 \
      --out "$ROOT/results/jobA_hu300/$3" || true
  fi
done

echo "Imputation + Coloc complete."
