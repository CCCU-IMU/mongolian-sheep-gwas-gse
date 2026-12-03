"""Summarize Hu 300 WGS replication and fixed/random-effect meta-analysis with Mongolian sheep."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm


def align_beta(row, target_a1: str):
    a1 = str(row["allele1"]).upper()
    a0 = str(row["allele0"]).upper()
    beta = float(row["beta"])
    se = float(row["se"])
    af = float(row["af"])
    if a1 == target_a1:
        return beta, se, af, a1, a0
    if a0 == target_a1:
        return -beta, se, 1.0 - af, a0, a1
    raise ValueError(f"Allele mismatch: {a1}/{a0} vs target {target_a1}")


def meta_ivw(b1, se1, b2, se2):
    w1 = 1.0 / (se1 ** 2)
    w2 = 1.0 / (se2 ** 2)
    b_fe = (w1 * b1 + w2 * b2) / (w1 + w2)
    se_fe = np.sqrt(1.0 / (w1 + w2))
    z_fe = b_fe / se_fe
    p_fe = 2.0 * norm.sf(abs(z_fe))
    Q = w1 * (b1 - b_fe) ** 2 + w2 * (b2 - b_fe) ** 2
    I2 = max(0.0, (Q - 1.0) / Q * 100.0) if Q > 0 else 0.0
    p_het = 1.0 - float(np.exp(-0.5 * Q)) if Q > 0 else 1.0  # chi2(1) survival = erfc(sqrt(Q/2))
    from scipy.stats import chi2
    p_het = float(chi2.sf(Q, 1))
    return b_fe, se_fe, p_fe, Q, I2, p_het


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma-dir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    gdir = Path(args.gemma_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Discovery values (from 13 GWAS_三候选区间/scan.py & 14 GWAS_投稿复核/chest_girth_effects.tsv)
    # Note: GEMMA outputs allele1 as effect allele and allele0 as other allele.
    discovery = [
        {
            "locus": "OAR18:11.40Mb",
            "rsid": "rs402620672",
            "ramb2_pos": "NC_056071.1:11652243",
            "disc_trait": "ewe_CG",
            "target_a1": "C",
            "disc_n": 132,
            "disc_beta": 4.394947,
            "disc_se": 0.715635,
            "disc_p": 9.4086e-9,
        },
        {
            "locus": "OAR18:14.29Mb (SLCO3A1)",
            "rsid": "rs407051327",
            "ramb2_pos": "NC_056071.1:14510411",
            "disc_trait": "CG_3m",
            "target_a1": "C",
            "disc_n": 139,
            "disc_beta": 6.644696,
            "disc_se": 1.133588,
            "disc_p": 3.3824e-8,
        },
        {
            "locus": "OAR13:66.81Mb (LBP/BPI)",
            "rsid": "rs401562393",
            "ramb2_pos": "NC_056066.1:67216297",
            "disc_trait": "BW_3m",
            "target_a1": "G",
            "disc_n": 139,
            "disc_beta": -2.185794,
            "disc_se": 0.505978,
            "disc_p": 3.0167e-5,
        },
        {
            "locus": "OAR13:66.81Mb (LBP/BPI)",
            "rsid": "rs401562393",
            "ramb2_pos": "NC_056066.1:67216297",
            "disc_trait": "BW_6m",
            "target_a1": "G",
            "disc_n": 139,
            "disc_beta": -2.678916,
            "disc_se": 0.643157,
            "disc_p": 5.5378e-5,
        },
    ]

    rep_rows = []
    assoc_files = sorted(gdir.glob("hu300_*.assoc.txt"))
    for af in assoc_files:
        tag = af.stem.replace(".assoc", "")
        df = pd.read_csv(af, sep="\t")
        for d in discovery:
            chrom, pos = d["ramb2_pos"].split(":")
            pos = int(pos)
            # Match by exact position on NC_056071.1 (chr 18) or NC_056066.1 (chr 13)
            hit = df[df["ps"] == pos]
            if hit.empty:
                continue
            row = hit.iloc[0]
            b_hu, se_hu, af_hu, a1_hu, a0_hu = align_beta(row, d["target_a1"])
            p_two = float(row["p_wald"])
            z_hu = b_hu / se_hu
            same_dir = np.sign(b_hu) == np.sign(d["disc_beta"])
            p_one = float(norm.sf(z_hu if d["disc_beta"] > 0 else -z_hu))
            b_meta, se_meta, p_meta, Q, I2, p_het = meta_ivw(d["disc_beta"], d["disc_se"], b_hu, se_hu)
            rep_rows.append({
                "hu_model": tag,
                "locus": d["locus"],
                "rsid": d["rsid"],
                "ramb2_pos": d["ramb2_pos"],
                "disc_trait": d["disc_trait"],
                "target_a1": d["target_a1"],
                "hu_n_miss": int(row["n_miss"]),
                "hu_af_a1": af_hu,
                "hu_beta": b_hu,
                "hu_se": se_hu,
                "hu_ci_low": b_hu - 1.96 * se_hu,
                "hu_ci_high": b_hu + 1.96 * se_hu,
                "hu_p_wald": p_two,
                "hu_p_onesided": p_one,
                "same_direction": bool(same_dir),
                "disc_beta": d["disc_beta"],
                "disc_se": d["disc_se"],
                "disc_p": d["disc_p"],
                "meta_beta": b_meta,
                "meta_se": se_meta,
                "meta_p": p_meta,
                "het_Q": Q,
                "het_I2": I2,
                "het_p": p_het,
            })

        # Also extract top regional hits per window
        df["min_window_tag"] = tag
        top_hits = df.nsmallest(20, "p_wald")
        top_hits.to_csv(outdir / f"top20_{tag}.tsv", sep="\t", index=False)

    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(outdir / "hu300_replication_and_meta.tsv", sep="\t", index=False)
    print(rep_df.to_string(index=False))


if __name__ == "__main__":
    main()
