"""Exact Wakefield ABF Bayesian Colocalization (coloc.abf equivalent) between GWAS & SheepGTEx cis-eQTL."""
import argparse
import gzip
import math
from pathlib import Path
import numpy as np
import pandas as pd


def logsumexp(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    return m + float(np.log(np.sum(np.exp(arr - m))))


def log_abf_quant(beta: np.ndarray, se: np.ndarray, W: float) -> np.ndarray:
    V = se ** 2
    r = W / (W + V)
    z = beta / se
    return 0.5 * (np.log(1.0 - r) + r * (z ** 2))


def coloc_abf(b1, se1, b2, se2, sd_y1=1.0, sd_y2=1.0, p1=1e-4, p2=1e-4, p12=1e-5):
    # Standard Wakefield prior variance W = 0.15^2 * sdY^2 for quantitative traits
    w1 = (0.15 * sd_y1) ** 2
    w2 = (0.15 * sd_y2) ** 2
    l1 = log_abf_quant(b1, se1, w1)
    l2 = log_abf_quant(b2, se2, w2)
    lsum = l1 + l2
    lh0 = 0.0
    lh1 = math.log(p1) + logsumexp(l1)
    lh2 = math.log(p2) + logsumexp(l2)
    if len(l1) > 1:
        tot = logsumexp(l1) + logsumexp(l2)
        diag = logsumexp(lsum)
        if tot > diag:
            lh3 = math.log(p1) + math.log(p2) + tot + math.log(-math.expm1(diag - tot))
        else:
            lh3 = -1e300
    else:
        lh3 = -1e300
    lh4 = math.log(p12) + logsumexp(lsum)
    all_lh = np.array([lh0, lh1, lh2, lh3, lh4])
    denom = logsumexp(all_lh)
    pps = np.exp(all_lh - denom)
    snp_pp_h4 = np.exp(lsum - logsumexp(lsum))
    return pps, snp_pp_h4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gwas-assoc", required=True, help="GEMMA assoc.txt on imputed ARS-UI_Ramb_v2.0")
    ap.add_argument("--eqtl-tsv", required=True, help="SheepGTEx recomputed_cis.tsv.gz")
    ap.add_argument("--trait-sd", type=float, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()

    gwas = pd.read_csv(args.gwas_assoc, sep="\t")
    eqtl = pd.read_csv(args.eqtl_tsv, sep="\t")
    # eqtl columns: chr, variant, cm, pos, a1, a2, n, n_called, df, a1freq, beta, se, p, ...
    gwas["pos"] = gwas["ps"].astype(int)
    eqtl["pos"] = eqtl["pos"].astype(int)

    merged = pd.merge(gwas, eqtl, on="pos", suffixes=("_gwas", "_eqtl"))
    aligned = []
    for r in merged.itertuples(index=False):
        ga1, ga0 = str(r.allele1).upper(), str(r.allele0).upper()
        ea1, ea2 = str(r.a1).upper(), str(r.a2).upper()
        if {ga1, ga0} != {ea1, ea2}:
            continue
        b_g = float(r.beta_gwas)
        se_g = float(r.se_gwas)
        b_e = float(r.beta_eqtl)
        se_e = float(r.se_eqtl)
        if ga1 != ea1:
            b_e = -b_e
        if not (np.isfinite(b_g) and np.isfinite(se_g) and se_g > 0 and np.isfinite(b_e) and np.isfinite(se_e) and se_e > 0):
            continue
        aligned.append({
            "pos": int(r.pos),
            "rs": r.rs,
            "variant_eqtl": r.variant,
            "a1": ga1,
            "a0": ga0,
            "beta_gwas": b_g,
            "se_gwas": se_g,
            "p_gwas": float(r.p_wald),
            "beta_eqtl": b_e,
            "se_eqtl": se_e,
            "p_eqtl": float(r.p),
        })
    adf = pd.DataFrame(aligned)
    out_p = Path(args.out_prefix)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if len(adf) < 2:
        pd.DataFrame([{
            "label": args.label, "n_overlap": len(adf),
            "PP.H0": np.nan, "PP.H1": np.nan, "PP.H2": np.nan, "PP.H3": np.nan, "PP.H4": np.nan,
            "min_p_gwas": adf["p_gwas"].min() if len(adf) else np.nan,
            "min_p_eqtl": adf["p_eqtl"].min() if len(adf) else np.nan,
        }]).to_csv(f"{out_p}_coloc_summary.tsv", sep="\t", index=False)
        print(f"{args.label}: insufficient overlap ({len(adf)} SNPs)")
        return

    pps, snp_pp4 = coloc_abf(
        adf["beta_gwas"].to_numpy(), adf["se_gwas"].to_numpy(),
        adf["beta_eqtl"].to_numpy(), adf["se_eqtl"].to_numpy(),
        sd_y1=args.trait_sd, sd_y2=1.0,
    )
    adf["SNP.PP.H4"] = snp_pp4
    adf.sort_values("SNP.PP.H4", ascending=False).to_csv(f"{out_p}_coloc_snps.tsv", sep="\t", index=False)
    sum_df = pd.DataFrame([{
        "label": args.label,
        "n_overlap": len(adf),
        "PP.H0": float(pps[0]),
        "PP.H1": float(pps[1]),
        "PP.H2": float(pps[2]),
        "PP.H3": float(pps[3]),
        "PP.H4": float(pps[4]),
        "min_p_gwas": float(adf["p_gwas"].min()),
        "min_p_eqtl": float(adf["p_eqtl"].min()),
        "top_snp_h4": adf.sort_values("SNP.PP.H4", ascending=False).iloc[0]["rs"],
        "top_snp_pp_h4": float(adf["SNP.PP.H4"].max()),
    }])
    sum_df.to_csv(f"{out_p}_coloc_summary.tsv", sep="\t", index=False)
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
