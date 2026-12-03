#!/usr/bin/env python3
"""
True Mongolian WGS External Validation (Layer 2 Imputation Truth + Direct INDEL/SV LD Audit):
Uses public iSheep 355 WGS (Oar_v4.0 -> ARS-UI_Ramb_v2.0) restricted to officially verified
Core Mongolian Plateau (Hulun Buir, Wuranke, Sunite, Ujimqin, Bayinbuluke) and Extended
Mongolian Fat-Tailed Lineage (+ Tan, Lanzhou Large-tailed, Altay; excluding Hu sheep):
1. Deduplicates samples via OAR18 pairwise IBS identity.
2. Masks ALL non-array WGS sites (keeping ONLY 600K Axiom Ovine chip sites), imputes with
   Beagle v5.5 against Hu 300 WGS (exact same pipeline), and evaluates empirical accuracy
   strictly on NON-ARRAY WGS variants overall, by MAF/DR2 strata, across the 3 ±500 kb QTL
   regions, and variant-by-variant across all SuSiE 95% Credible Set SNPs.
3. Directly inspects OAR18 INDELs >=10 bp within ±5 kb of rs402620672 (18:11,652,243; including
   the 50-54 bp DEL at 11,651,853/11,651,840 matching SV300's 52-bp DEL 389 bp away) and
   rs407051327 (SLCO3A1), computing exact Mongolian AF and individual-level LD (r^2, signed r).
"""
import argparse
import bisect
import gzip
import os
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("GWAS_ROOT", "."))
BEAGLE = os.environ.get("BEAGLE_BIN", "beagle")
BCF = os.environ.get("BCFTOOLS_BIN", "bcftools")
ISHEEP = ROOT / "isheep_355"
IMP = ROOT / "jobA_impute"
CHAIN = ROOT / "inputs/oviAri4ToGCF_016772045.1.over.chain.gz"
WORK = ROOT / "gse_rev_work/mong_wgs_val"
OUT = ROOT / "results/gse_revision"
MIN_GQ = 20
MIN_DP = 6

COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
CHR_MAP = {"18": ("chr18", "NC_056071.1"), "13": ("chr13", "NC_056066.1")}


def load_chain(chrom_num: str):
    t_chr, q_chr = CHR_MAP[chrom_num]
    blocks = []
    with gzip.open(CHAIN, "rt") as f:
        in_c = False
        for line in f:
            if line.startswith("chain "):
                p = line.split()
                tName, tStart = p[2], int(p[5])
                qName, qSize, qStrand, qStart = p[7], int(p[8]), p[9], int(p[10])
                if tName in (t_chr, chrom_num) and qName == q_chr:
                    in_c = True
                    t_pos, q_pos = tStart, qStart
                else:
                    in_c = False
            elif in_c:
                p = line.split()
                if not p:
                    in_c = False
                    continue
                sz = int(p[0])
                dt = int(p[1]) if len(p) > 1 else 0
                dq = int(p[2]) if len(p) > 2 else 0
                blocks.append((t_pos, t_pos + sz, q_pos, qStrand, qSize))
                t_pos += sz + dt
                q_pos += sz + dq
    blocks.sort(key=lambda x: x[0])
    starts = [b[0] for b in blocks]
    return starts, blocks


def lift_pos(pos1: int, starts, blocks):
    p0 = pos1 - 1
    idx = bisect.bisect_right(starts, p0) - 1
    if idx >= 0:
        ts, te, qs, qst, qsz = blocks[idx]
        if ts <= p0 < te:
            off = p0 - ts
            qp0 = qs + off if qst == "+" else qsz - (qs + off) - 1
            return qp0 + 1, qst
    return None, None


def parse_gt(gt_field: str) -> float:
    gt = gt_field.split(":", 1)[0]
    if gt in ("0/0", "0|0"):
        return 0.0
    if gt in ("0/1", "1/0", "0|1", "1|0"):
        return 1.0
    if gt in ("1/1", "1|1"):
        return 2.0
    return np.nan


def parse_gt_any_alt(gt_field: str) -> float:
    gt = gt_field.split(":", 1)[0]
    if "." in gt:
        return np.nan
    sep = "|" if "|" in gt else "/"
    a, b = gt.split(sep)[:2]
    return float((a != "0")) + float((b != "0"))


def parse_gt_filtered(sample_field: str, gq_idx: int, dp_idx: int, min_gq: int = 20, min_dp: int = 6) -> float:
    """Return alt-allele dosage only if genotype passes GQ >= min_gq and DP >= min_dp."""
    sub = sample_field.split(":")
    v = parse_gt(sub[0])
    if not np.isfinite(v):
        return np.nan
    if gq_idx >= 0 and gq_idx < len(sub):
        gq_s = sub[gq_idx]
        if gq_s in (".", "") or float(gq_s) < min_gq:
            return np.nan
    if dp_idx >= 0 and dp_idx < len(sub):
        dp_s = sub[dp_idx]
        if dp_s in (".", "") or float(dp_s) < min_dp:
            return np.nan
    return v


def load_ref_sites(ref_vcf: Path):
    sites = {}
    with gzip.open(ref_vcf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 6)
            pos = int(p[1])
            ref, alt = p[3].upper(), p[4].upper()
            if len(ref) == 1 and len(alt) == 1:
                sites[pos] = (ref, alt)
    return sites


def load_chip_sites(chip_vcf: Path):
    pos_set = set()
    with gzip.open(chip_vcf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 3)
            pos_set.add(int(p[1]))
    return pos_set


def eval_pair_metrics(true_mat: np.ndarray, ds_mat: np.ndarray):
    """Per-variant r^2, dosage concordance, hard-call accuracy, non-ref sensitivity."""
    n_var = true_mat.shape[0]
    r2 = np.full(n_var, np.nan)
    dos_conc = np.full(n_var, np.nan)
    hc_acc = np.full(n_var, np.nan)
    nonref_sens = np.full(n_var, np.nan)
    af_true = np.full(n_var, np.nan)
    for i in range(n_var):
        t = true_mat[i]
        d = ds_mat[i]
        ok = np.isfinite(t) & np.isfinite(d)
        if ok.sum() < 10:
            continue
        tv = t[ok]
        dv = d[ok]
        af = float(tv.mean() / 2.0)
        af_true[i] = af
        dos_conc[i] = float(1.0 - np.abs(tv - dv).mean() / 2.0)
        hc = np.rint(dv)
        hc_acc[i] = float((hc == tv).mean())
        nr = tv > 0
        if nr.sum() > 0:
            nonref_sens[i] = float((hc[nr] > 0).mean())
        if tv.std() > 1e-8 and dv.std() > 1e-8:
            c = np.corrcoef(tv, dv)[0, 1]
            r2[i] = float(c * c)
    return af_true, r2, dos_conc, hc_acc, nonref_sens


def run_chrom_validation(chrom: str, core_ids: list, ext_ids: list):
    print(f"\n================ OAR{chrom} TRUE MONGOLIAN WGS VALIDATION ================", flush=True)
    _, q_chr = CHR_MAP[chrom]
    starts, blocks = load_chain(chrom)
    ref_vcf = IMP / f"ref_chr{chrom}_phased.vcf.gz"
    chip_vcf = IMP / f"chip_chr{chrom}.vcf.gz"
    isheep_snp = ISHEEP / f"output_chr{chrom}.snp.filtered.vcf.gz"

    ref_sites = load_ref_sites(ref_vcf)
    chip_sites = load_chip_sites(chip_vcf)
    print(f"OAR{chrom}: Hu300 ref biallelic SNPs={len(ref_sites)}, 600K chip sites={len(chip_sites)}", flush=True)

    # First extract only ext_ids (38 samples) from iSheep SNP VCF -> super fast stream in python!
    ext_set = set(ext_ids)
    # Build lifted true genotype dictionary for all SNPs overlapping Hu300 ref!
    lifted_records = []  # (r2_pos, ref_hu, alt_hu, is_chip, gt_array_ext)
    seen_pos = set()

    with gzip.open(isheep_snp, "rt") as f:
        col_idx = None
        sample_order = None
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                hdr = line.rstrip("\n").split("\t")
                all_s = hdr[9:]
                idx_map = {s: i + 9 for i, s in enumerate(all_s)}
                sample_order = [s for s in ext_ids if s in idx_map]
                col_idx = [idx_map[s] for s in sample_order]
                continue
            parts = line.rstrip("\n").split("\t")
            ref_v = parts[3].upper()
            alt_v = parts[4].upper()
            if len(ref_v) != 1 or len(alt_v) != 1 or ref_v not in COMP or alt_v not in COMP:
                continue
            if parts[6] not in ("PASS", "."):
                continue
            pos4 = int(parts[1])
            r2pos, strand = lift_pos(pos4, starts, blocks)
            if r2pos is None or r2pos not in ref_sites or r2pos in seen_pos:
                continue
            ref_h, alt_h = ref_sites[r2pos]
            if strand == "-":
                rv, av = COMP[ref_v], COMP[alt_v]
            else:
                rv, av = ref_v, alt_v
            # Skip ambiguous palindromes on minus strand
            if strand == "-" and {ref_v, alt_v} in ({"A", "T"}, {"C", "G"}):
                continue
            if rv == ref_h and av == alt_h:
                flip = False
            elif rv == alt_h and av == ref_h:
                flip = True
            else:
                continue

            fmt_fields = parts[8].split(":")
            gq_i = fmt_fields.index("GQ") if "GQ" in fmt_fields else -1
            dp_i = fmt_fields.index("DP") if "DP" in fmt_fields else -1
            gts = np.empty(len(col_idx), dtype=np.float32)
            gts_hq = np.empty(len(col_idx), dtype=np.float32)
            for k, ci in enumerate(col_idx):
                v = parse_gt(parts[ci])
                vhq = parse_gt_filtered(parts[ci], gq_i, dp_i, MIN_GQ, MIN_DP)
                if flip and np.isfinite(v):
                    v = 2.0 - v
                if flip and np.isfinite(vhq):
                    vhq = 2.0 - vhq
                gts[k] = v
                gts_hq[k] = vhq
            if np.isnan(gts).mean() > 0.15:
                continue
            seen_pos.add(r2pos)
            lifted_records.append((r2pos, ref_h, alt_h, r2pos in chip_sites, gts, gts_hq))

    lifted_records.sort(key=lambda x: x[0])
    n_tot = len(lifted_records)
    n_chip = sum(1 for r in lifted_records if r[3])
    print(f"OAR{chrom}: Lifted & matched Hu300 ref SNPs={n_tot} (600K chip sites={n_chip}, NON-CHIP WGS={n_tot - n_chip})", flush=True)

    # Deduplicate samples on first chromosome (OAR18) or reuse deduplicated list
    gt_mat_all = np.vstack([r[4] for r in lifted_records])
    # Check pairwise concordance among samples
    keep_mask = np.ones(len(sample_order), dtype=bool)
    dup_notes = []
    sub_idx = np.linspace(0, n_tot - 1, min(5000, n_tot), dtype=int)
    sub_gt = gt_mat_all[sub_idx]
    for i in range(len(sample_order)):
        if not keep_mask[i]:
            continue
        for j in range(i + 1, len(sample_order)):
            if not keep_mask[j]:
                continue
            ok = np.isfinite(sub_gt[:, i]) & np.isfinite(sub_gt[:, j])
            if ok.sum() > 200:
                conc = float((sub_gt[ok, i] == sub_gt[ok, j]).mean())
                if conc > 0.96:
                    dup_notes.append((sample_order[i], sample_order[j], conc))
                    keep_mask[j] = False
    if dup_notes:
        print(f"OAR{chrom}: Removed duplicate WGS samples: {dup_notes}", flush=True)
    uniq_samples = [s for s, k in zip(sample_order, keep_mask) if k]
    core_set = set(core_ids)
    core_idx = [i for i, s in enumerate(uniq_samples) if s in core_set]
    ext_idx = list(range(len(uniq_samples)))
    gt_mat = gt_mat_all[:, keep_mask]
    gt_mat_hq = np.vstack([r[5] for r in lifted_records])[:, keep_mask]
    print(f"OAR{chrom}: Unique samples: Core Mongolian n={len(core_idx)}, Extended Mongolian-lineage n={len(ext_idx)}", flush=True)

    # Write CHIP-ONLY VCF for Beagle v5.5 imputation against Hu300 ref!
    chip_in_vcf = WORK / f"mong_wgs_chiponly_chr{chrom}.vcf.gz"
    with gzip.open(chip_in_vcf, "wt") as out_f:
        out_f.write("##fileformat=VCFv4.2\n")
        out_f.write(f"##contig=<ID={q_chr}>\n")
        out_f.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        out_f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(uniq_samples) + "\n")
        gt_str_map = {0.0: "0/0", 1.0: "0/1", 2.0: "1/1"}
        for r_i, (r2pos, ref_h, alt_h, is_chip, _, _) in enumerate(lifted_records):
            if not is_chip:
                continue
            vals = [gt_str_map.get(float(v), "./.") if np.isfinite(v) else "./." for v in gt_mat[r_i]]
            out_f.write(f"{q_chr}\t{r2pos}\t{chrom}:{r2pos}:{ref_h}:{alt_h}\t{ref_h}\t{alt_h}\t.\tPASS\t.\tGT\t" + "\t".join(vals) + "\n")

    # Run Beagle v5.5 imputation (EXACT same ref panel & parameters as our Mongolian cohort!)
    imp_pref = WORK / f"mong_wgs_imputed_chr{chrom}"
    cmd = [
        BEAGLE, "-Xmx36g",
        f"ref={ref_vcf}", f"gt={chip_in_vcf}",
        f"out={imp_pref}", "impute=true", "nthreads=16",
    ]
    print(f"OAR{chrom}: Running Beagle v5.5 imputation...", flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    imp_vcf = Path(f"{imp_pref}.vcf.gz")

    # Parse imputed dosages & DR2 for all positions in lifted_records
    pos_to_idx = {r[0]: idx for idx, r in enumerate(lifted_records)}
    ds_mat = np.full_like(gt_mat, np.nan, dtype=np.float32)
    dr2_arr = np.full(n_tot, np.nan, dtype=np.float32)
    is_chip_arr = np.array([r[3] for r in lifted_records], dtype=bool)
    pos_arr = np.array([r[0] for r in lifted_records], dtype=np.int64)
    ref_arr = [r[1] for r in lifted_records]
    alt_arr = [r[2] for r in lifted_records]

    with gzip.open(imp_vcf, "rt") as f:
        ds_col_idx = None
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                hdr = line.rstrip("\n").split("\t")
                imp_s = hdr[9:]
                assert imp_s == uniq_samples, "Sample order mismatch!"
                continue
            p = line.rstrip("\n").split("\t")
            pos = int(p[1])
            idx = pos_to_idx.get(pos)
            if idx is None:
                continue
            info = p[7]
            dr2_val = np.nan
            for kv in info.split(";"):
                if kv.startswith("DR2="):
                    dr2_val = float(kv[4:])
                    break
            dr2_arr[idx] = dr2_val
            fmt = p[8].split(":")
            ds_k = fmt.index("DS") if "DS" in fmt else -1
            if ds_k >= 0:
                for si in range(len(uniq_samples)):
                    ds_mat[idx, si] = float(p[9 + si].split(":")[ds_k])

    # Evaluate across Core Mongolian & Extended Mongolian-Lineage cohorts!
    summary_rows = []
    focal_rows = []
    for cname, sidx in [("Core_Mongolian", core_idx), ("Extended_Mongolian_Lineage", ext_idx)]:
        t_sub = gt_mat[:, sidx]
        d_sub = ds_mat[:, sidx]
        af, r2, dconc, hc, nrs = eval_pair_metrics(t_sub, d_sub)
        maf = np.minimum(af, 1.0 - af)

        # Restrict STRICTLY to NON-CHIP WGS variants (polymorphic in test cohort, valid r2)
        nonchip = (~is_chip_arr) & np.isfinite(r2)
        for filt_name, fmask in [
            ("nonchip_all", nonchip),
            ("nonchip_MAF>=0.05", nonchip & (maf >= 0.05)),
            ("nonchip_MAF>=0.05_DR2>=0.6", nonchip & (maf >= 0.05) & (dr2_arr >= 0.6)),
            ("nonchip_MAF>=0.05_DR2>=0.8", nonchip & (maf >= 0.05) & (dr2_arr >= 0.8)),
            ("nonchip_MAF_<0.05", nonchip & (maf < 0.05)),
            ("nonchip_MAF_0.05-0.10_DR2>=0.6", nonchip & (maf >= 0.05) & (maf < 0.10) & (dr2_arr >= 0.6)),
            ("nonchip_MAF_0.10-0.20_DR2>=0.6", nonchip & (maf >= 0.10) & (maf < 0.20) & (dr2_arr >= 0.6)),
            ("nonchip_MAF_0.20-0.50_DR2>=0.6", nonchip & (maf >= 0.20) & (dr2_arr >= 0.6)),
        ]:
            if fmask.sum() == 0:
                continue
            summary_rows.append({
                "chrom": f"OAR{chrom}", "cohort": cname, "n_samples": len(sidx),
                "stratum": filt_name, "n_snps": int(fmask.sum()),
                "mean_r2": float(np.nanmean(r2[fmask])),
                "median_r2": float(np.nanmedian(r2[fmask])),
                "mean_dos_conc": float(np.nanmean(dconc[fmask])),
                "mean_hc_acc": float(np.nanmean(hc[fmask])),
                "mean_nonref_sens": float(np.nanmean(nrs[fmask])),
                "mean_beagle_dr2": float(np.nanmean(dr2_arr[fmask])),
            })

        # Candidate ±500 kb regional non-chip accuracy!
        reg_specs = (
            [("OAR18_11.65Mb_eweCG", 11652243), ("OAR18_14.51Mb_SLCO3A1", 14510411)]
            if chrom == "18" else [("OAR13_67.21Mb_LBP_BPI", 67216297)]
        )
        for rname, pk in reg_specs:
            rmask = nonchip & (pos_arr >= pk - 500000) & (pos_arr <= pk + 500000) & (maf >= 0.05) & (dr2_arr >= 0.6)
            if rmask.sum() > 0:
                summary_rows.append({
                    "chrom": f"OAR{chrom}", "cohort": cname, "n_samples": len(sidx),
                    "stratum": f"region_500kb_{rname}_MAF>=0.05_DR2>=0.6",
                    "n_snps": int(rmask.sum()),
                    "mean_r2": float(np.nanmean(r2[rmask])),
                    "median_r2": float(np.nanmedian(r2[rmask])),
                    "mean_dos_conc": float(np.nanmean(dconc[rmask])),
                    "mean_hc_acc": float(np.nanmean(hc[rmask])),
                    "mean_nonref_sens": float(np.nanmean(nrs[rmask])),
                    "mean_beagle_dr2": float(np.nanmean(dr2_arr[rmask])),
                })

        # Variant-by-variant audit for our exact SuSiE 95% CS SNPs & top imputed SNPs!
        susie_df = pd.read_csv(OUT / "susie_finemapping_snps.tsv", sep="\t")
        if chrom == "18":
            cs_ewe = set(susie_df[(susie_df["label"] == "OAR18_11.65Mb_ewe_CG_adj_BW") & (susie_df["susie_cs"] > 0)]["pos"].astype(int))
            cs_slco = set(susie_df[(susie_df["label"] == "OAR18_14.51Mb_SLCO3A1_CG_3m") & (susie_df["susie_cs"] > 0)]["pos"].astype(int))
            target_sets = [("OAR18_11.65Mb_SuSiE_5SNP_CS", cs_ewe), ("OAR18_14.51Mb_SLCO3A1_18SNP_CS", cs_slco)]
        else:
            top_lbp = set(susie_df[susie_df["label"] == "OAR13_67.21Mb_LBP_BPI_BW_3m"].nsmallest(15, "p_marginal")["pos"].astype(int)) | {67216297}
            target_sets = [("OAR13_67.21Mb_LBP_BPI_Top15", top_lbp)]

        for tlabel, tpos_set in target_sets:
            for tp in sorted(tpos_set):
                idx = pos_to_idx.get(tp)
                if idx is None:
                    focal_rows.append({
                        "chrom": f"OAR{chrom}", "cohort": cname, "target_set": tlabel,
                        "pos_ramb2": tp, "in_isheep_wgs": False, "is_600k_chip": tp in chip_sites,
                    })
                else:
                    focal_rows.append({
                        "chrom": f"OAR{chrom}", "cohort": cname, "target_set": tlabel,
                        "pos_ramb2": tp, "ref": ref_arr[idx], "alt": alt_arr[idx],
                        "in_isheep_wgs": True, "is_600k_chip": bool(is_chip_arr[idx]),
                        "wgs_af": float(af[idx]) if np.isfinite(af[idx]) else np.nan,
                        "beagle_dr2": float(dr2_arr[idx]) if np.isfinite(dr2_arr[idx]) else np.nan,
                        "emp_r2": float(r2[idx]) if np.isfinite(r2[idx]) else np.nan,
                        "dos_conc": float(dconc[idx]) if np.isfinite(dconc[idx]) else np.nan,
                        "hc_acc": float(hc[idx]) if np.isfinite(hc[idx]) else np.nan,
                    })

    gq20_rows = []
    for cname, sidx in [("Core_Mongolian_GQ20", core_idx), ("Ext_Mongolian_GQ20", ext_idx)]:
        t_hq = gt_mat_hq[:, sidx]
        d_sub = ds_mat[:, sidx]
        af_h, r2_h, dc_h, hc_h, nrs_h = eval_pair_metrics(t_hq, d_sub)
        maf_h = np.minimum(af_h, 1.0 - af_h)
        nonchip_h = (~is_chip_arr) & np.isfinite(r2_h)
        for fname, fm in [
            ("nonchip_MAF>=0.05_DR2>=0.6", nonchip_h & (maf_h >= 0.05) & (dr2_arr >= 0.6)),
            ("nonchip_MAF>=0.05_DR2>=0.8", nonchip_h & (maf_h >= 0.05) & (dr2_arr >= 0.8)),
            ("nonchip_MAF>=0.20_DR2>=0.8", nonchip_h & (maf_h >= 0.20) & (dr2_arr >= 0.8)),
        ]:
            if fm.sum() == 0:
                continue
            gq20_rows.append({
                "chrom": f"OAR{chrom}", "cohort": cname, "stratum": fname,
                "n_snps": int(fm.sum()),
                "mean_r2": round(float(np.nanmean(r2_h[fm])), 4),
                "median_r2": round(float(np.nanmedian(r2_h[fm])), 4),
                "dos_conc": round(float(np.nanmean(dc_h[fm])), 4),
                "hc_acc": round(float(np.nanmean(hc_h[fm])), 4),
                "nonref_sens": round(float(np.nanmean(nrs_h[fm])), 4),
            })
    return summary_rows, gq20_rows, focal_rows, uniq_samples


def run_indel_ld_audit(core_ids: list, ext_ids: list, uniq_ext: list):
    """Directly check OAR18 INDELs >=10bp within ±5kb of rs402620672 & rs407051327 in iSheep 355 WGS!"""
    print("\n================ OAR18 DIRECT INDEL / 52-bp DEL LD AUDIT ================", flush=True)
    starts, blocks = load_chain("18")
    snp_vcf = ISHEEP / "output_chr18.snp.filtered.vcf.gz"
    indel_vcf = ISHEEP / "output_chr18.indel.filtered.vcf.gz"

    # Extract true SNP genotypes across ALL 355 samples for our 2 lead OAR18 SNPs
    lead_targets = {11652243: "rs402620672_eweCG", 14510411: "rs407051327_SLCO3A1", 14510345: "impLead_SLCO3A1"}
    lead_gts = {}
    all_samples = None
    with gzip.open(snp_vcf, "rt") as f:
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                all_samples = line.rstrip("\n").split("\t")[9:]
                continue
            p = line.rstrip("\n").split("\t", 9)
            pos4 = int(p[1])
            if pos4 > 15000000:
                break
            if pos4 < 11000000:
                continue
            r2pos, st = lift_pos(pos4, starts, blocks)
            if r2pos in lead_targets:
                gt_fields = p[9].split("\t")
                arr = np.array([parse_gt(g) for g in gt_fields], dtype=float)
                lead_gts[r2pos] = (lead_targets[r2pos], p[3], p[4], st, arr)
                print(f"  Found lead SNP {lead_targets[r2pos]} at Ramb2:{r2pos} (Oar4:{pos4}, {p[3]}/{p[4]}), AF_all355={np.nanmean(arr)/2:.3f}", flush=True)

    # Build sample index sets
    s2i = {s: i for i, s in enumerate(all_samples)}
    core_set = set(core_ids)
    idx_core = [s2i[s] for s in uniq_ext if s in core_set and s in s2i]
    idx_ext = [s2i[s] for s in uniq_ext if s in s2i]
    idx_all = list(range(len(all_samples)))

    # Scan INDELs within ±5kb of 11,652,243 and 14,510,411 (size diff >= 10 bp)
    ld_rows = []
    with gzip.open(indel_vcf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t", 9)
            pos4 = int(p[1])
            if pos4 > 15000000:
                break
            if pos4 < 11000000:
                continue
            r2pos, st = lift_pos(pos4, starts, blocks)
            if r2pos is None:
                continue
            ref, alts = p[3], p[4].split(",")
            max_diff = max(abs(len(a) - len(ref)) for a in alts if a != "*")
            if max_diff < 10:
                continue
            locus = None
            lead_pos = None
            if abs(r2pos - 11652243) <= 5000 and 11652243 in lead_gts:
                locus, lead_pos = "OAR18_11.65Mb_eweCG", 11652243
            elif abs(r2pos - 14510411) <= 5000 and 14510411 in lead_gts:
                locus, lead_pos = "OAR18_14.51Mb_SLCO3A1", 14510411
            else:
                continue

            gt_fields = p[9].split("\t")
            ind_arr = np.array([parse_gt_any_alt(g) for g in gt_fields], dtype=float)
            snp_arr = lead_gts[lead_pos][4]
            sv_type = "DEL" if len(ref) > len(alts[0]) else "INS"
            sv_len = len(alts[0]) - len(ref)

            for grp_name, gidx in [("Core_Mongolian", idx_core), ("Extended_Mongolian", idx_ext), ("All_iSheep_355", idx_all)]:
                iv = ind_arr[gidx]
                sv = snp_arr[gidx]
                ok = np.isfinite(iv) & np.isfinite(sv)
                if ok.sum() < 10:
                    continue
                iv_ok, sv_ok = iv[ok], sv[ok]
                af_ind = float(iv_ok.mean() / 2.0)
                carriers = int((iv_ok > 0).sum())
                if iv_ok.std() > 1e-8 and sv_ok.std() > 1e-8:
                    r_val = float(np.corrcoef(iv_ok, sv_ok)[0, 1])
                    r2_val = r_val * r_val
                else:
                    r_val, r2_val = np.nan, np.nan
                ld_rows.append({
                    "locus": locus, "lead_pos_ramb2": lead_pos,
                    "indel_pos_oar4": pos4, "indel_pos_ramb2": r2pos,
                    "dist_bp": int(r2pos - lead_pos), "sv_type": sv_type, "sv_len_bp": sv_len,
                    "cohort": grp_name, "n_called": int(ok.sum()),
                    "indel_af": round(af_ind, 4), "n_carriers": carriers,
                    "signed_r_with_lead": round(r_val, 4) if np.isfinite(r_val) else np.nan,
                    "r2_with_lead": round(r2_val, 4) if np.isfinite(r2_val) else np.nan,
                })
    ld_df = pd.DataFrame(ld_rows)
    ld_df.to_csv(OUT / "mongolian_wgs_indel_ld_audit.tsv", sep="\t", index=False)
    print(f"Saved mongolian_wgs_indel_ld_audit.tsv ({len(ld_df)} rows)", flush=True)
    if len(ld_df):
        sub_show = ld_df[(ld_df["cohort"] == "Extended_Mongolian") & (ld_df["r2_with_lead"] >= 0.05)].sort_values("r2_with_lead", ascending=False)
        print("Top INDELs in LD (Extended Mongolian, r2>=0.05):")
        print(sub_show.head(15).to_string(index=False))
        near52 = ld_df[(ld_df["locus"] == "OAR18_11.65Mb_eweCG") & (ld_df["indel_pos_ramb2"].between(11651830, 11651870))]
        print("\n52-bp DEL site (11,651,840-11,651,853) exact LD:")
        print(near52.to_string(index=False))


def main():
    global ROOT, BEAGLE, BCF, ISHEEP, IMP, CHAIN, WORK, OUT, MIN_GQ, MIN_DP
    ap = argparse.ArgumentParser(description="Independent Mongolia Sheep WGS non-chip imputation truth & INDEL LD validation")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--isheep-dir", type=Path, default=None)
    ap.add_argument("--imp-dir", type=Path, default=None)
    ap.add_argument("--chain", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--beagle", default=BEAGLE)
    ap.add_argument("--bcftools", default=BCF)
    ap.add_argument("--min-gq", type=int, default=20)
    ap.add_argument("--min-dp", type=int, default=6)
    args = ap.parse_args()
    ROOT = args.root
    ISHEEP = args.isheep_dir or (ROOT / "isheep_355")
    IMP = args.imp_dir or (ROOT / "jobA_impute")
    CHAIN = args.chain or (ROOT / "inputs/oviAri4ToGCF_016772045.1.over.chain.gz")
    WORK = args.work_dir or (ROOT / "gse_rev_work/mong_wgs_val")
    OUT = args.outdir or (ROOT / "results/gse_revision")
    BEAGLE, BCF = args.beagle, args.bcftools
    MIN_GQ, MIN_DP = args.min_gq, args.min_dp
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    core_df = pd.read_csv(ISHEEP / "isheep_mongolian_core.tsv", sep="\t")
    ext_df = pd.read_csv(ISHEEP / "isheep_mongolian_ext.tsv", sep="\t")
    core_ids = core_df["sample"].tolist()
    ext_ids = ext_df["sample"].tolist()

    all_sum, all_gq20, all_foc = [], [], []
    uniq_ext_18 = None
    for ch in ["18", "13"]:
        s_rows, gq_rows, f_rows, uniq_s = run_chrom_validation(ch, core_ids, ext_ids)
        all_sum.extend(s_rows)
        all_gq20.extend(gq_rows)
        all_foc.extend(f_rows)
        if ch == "18":
            uniq_ext_18 = uniq_s

    sum_df = pd.DataFrame(all_sum)
    gq_df = pd.DataFrame(all_gq20)
    foc_df = pd.DataFrame(all_foc)
    sum_df.to_csv(OUT / "mongolian_wgs_nonchip_imputation_summary.tsv", sep="\t", index=False)
    gq_df.to_csv(OUT / "mongolian_wgs_nonchip_gq20_summary.tsv", sep="\t", index=False)
    foc_df.to_csv(OUT / "mongolian_wgs_susie_cs_recovery.tsv", sep="\t", index=False)
    print("\n=== NON-CHIP MONGOLIAN WGS IMPUTATION SUMMARY ===")
    print(sum_df[sum_df["stratum"].str.contains("MAF>=0.05_DR2>=0.6|region_500kb")].to_string(index=False))
    print("\n=== SuSiE 95% CS VARIANT-BY-VARIANT RECOVERY (Extended Mongolian) ===")
    print(foc_df[foc_df["cohort"] == "Extended_Mongolian_Lineage"].to_string(index=False))

    run_indel_ld_audit(core_ids, ext_ids, uniq_ext_18)
    print("\nALL TRUE MONGOLIAN WGS VALIDATIONS COMPLETED CLEANLY!")


if __name__ == "__main__":
    main()
