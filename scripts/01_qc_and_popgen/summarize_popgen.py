"""Summarize LD decay, ADMIXTURE CV, ROH islands, Fst, iHS, XP-EHH & GWAS peak intersections."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


GWAS_LOCI = [
    ("ewe_CG_OAR18_11.40Mb", 18, 11397385),
    ("CG_3m_OAR18_14.29Mb_SLCO3A1", 18, 14289132),
    ("BW_3m6m_OAR13_66.81Mb_LBP_BPI", 13, 66811533),
    ("lamb1_litterBW_OAR1_269.40Mb", 1, 269403896),
    ("LS_OAR5_67.96Mb_EBF1", 5, 67958639),
    ("FecB_OAR6_29.38Mb_BMPR1B", 6, 29382188),
]


def summarize_ld_decay(work: Path, out: Path):
    bins = np.array([0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000], dtype=float) * 1000.0
    rows = []
    for pop in ["MAIN", "HU", "STH", "EF"]:
        ld_file = work / f"ld_{pop}.ld"
        if not ld_file.exists():
            continue
        df = pd.read_csv(ld_file, sep=r"\s+", usecols=["BP_A", "BP_B", "R2"])
        dist = np.abs(df["BP_B"].to_numpy() - df["BP_A"].to_numpy())
        r2 = df["R2"].to_numpy()
        for i in range(len(bins) - 1):
            m = (dist >= bins[i]) & (dist < bins[i + 1])
            if m.any():
                rows.append({
                    "population": pop,
                    "dist_kb_mid": (bins[i] + bins[i + 1]) / 2000.0,
                    "n_pairs": int(m.sum()),
                    "mean_r2": float(np.mean(r2[m])),
                    "median_r2": float(np.median(r2[m])),
                })
    pd.DataFrame(rows).to_csv(out / "ld_decay_summary.tsv", sep="\t", index=False)


def summarize_roh(out: Path, refseq_path: Path):
    genes = pd.read_csv(refseq_path, sep="\t", header=None, usecols=[2, 4, 5, 12],
                        names=["chrom", "start", "end", "gene"])
    genes = genes[genes["chrom"].str.fullmatch(r"chr\d+")].copy()
    genes["chr"] = genes["chrom"].str[3:].astype(int)
    genes = genes.groupby(["chr", "gene"], as_index=False).agg(start=("start", "min"), end=("end", "max"))

    # Genome autosomal length ~ 2.45e9 bp for Oar_v3.1
    AUTO_LEN_KB = 2450000.0
    roh_sum_rows = []
    for pop in ["MAIN", "HU", "STH", "EF"]:
        ind_file = out / f"roh_{pop}.hom.indiv"
        if ind_file.exists():
            idf = pd.read_csv(ind_file, sep=r"\s+")
            idf["F_ROH"] = idf["KB"] / AUTO_LEN_KB
            roh_sum_rows.append({
                "population": pop,
                "n_ind": len(idf),
                "mean_nseg": float(idf["NSEG"].mean()),
                "mean_kb": float(idf["KB"].mean()),
                "mean_f_roh": float(idf["F_ROH"].mean()),
                "sd_f_roh": float(idf["F_ROH"].std()),
            })
    pd.DataFrame(roh_sum_rows).to_csv(out / "roh_breed_summary.tsv", sep="\t", index=False)

    # MAIN ROH islands (top 1% SNP incidence in roh_MAIN.hom.summary)
    sum_file = out / "roh_MAIN.hom.summary"
    if sum_file.exists():
        hs = pd.read_csv(sum_file, sep=r"\s+")
        hs["freq"] = hs["UNAFF"] / 366.0
        thr = hs["freq"].quantile(0.99)
        top_snps = hs[hs["freq"] >= thr].copy()
        top_snps.to_csv(out / "roh_MAIN_top1pct_snps.tsv", sep="\t", index=False)


def _has_selscan_header(path: Path) -> bool:
    with open(path, "r") as fh:
        first = fh.readline().strip().split()
    return bool(first) and first[0] in ("id", "pos")


def summarize_selection_and_overlap(work: Path, out: Path):
    # Normalize iHS and XP-EHH across chromosomes and bin into 50 kb windows
    ihs_chunks = []
    for ch in range(1, 27):
        f = work / "selscan" / f"MAIN_chr{ch}.ihs.out"
        if f.exists():
            skip = 1 if _has_selscan_header(f) else 0
            df = pd.read_csv(f, sep=r"\s+", header=None, skiprows=skip,
                             names=["id", "pos", "freq", "ihh1", "ihh0", "ihs_raw"])
            df["chr"] = ch
            ihs_chunks.append(df)
    if ihs_chunks:
        ihs = pd.concat(ihs_chunks, ignore_index=True)
        for col in ("pos", "freq", "ihs_raw"):
            ihs[col] = pd.to_numeric(ihs[col], errors="coerce")
        ihs = ihs.dropna(subset=["pos", "freq", "ihs_raw"]).copy()
        ihs["pos"] = ihs["pos"].astype(int)
        # Bin standardize by freq decile (Voight et al. 2006)
        ihs["fbin"] = pd.cut(ihs["freq"], bins=np.linspace(0, 1, 21), include_lowest=True)
        ihs["ihs_norm"] = ihs.groupby("fbin", observed=True)["ihs_raw"].transform(
            lambda s: (s - s.mean()) / max(s.std(), 1e-8)
        )
        ihs["abs_ihs"] = ihs["ihs_norm"].abs()
        ihs["win"] = (ihs["pos"] // 50000) * 50000
        ihs_win = ihs.groupby(["chr", "win"], as_index=False).agg(
            n_snps=("abs_ihs", "size"),
            mean_abs_ihs=("abs_ihs", "mean"),
            frac_gt2=("abs_ihs", lambda s: float((s >= 2.0).mean())),
        )
        ihs_win = ihs_win[ihs_win["n_snps"] >= 5]
        ihs_win.to_csv(out / "ihs_MAIN_50kb_windows.tsv", sep="\t", index=False)
        ihs_thr = ihs_win["mean_abs_ihs"].quantile(0.99)
    else:
        ihs_win = pd.DataFrame()
        ihs_thr = np.nan

    # XP-EHH
    xp_wins = {}
    for comp in ["HU", "STH", "EF"]:
        chunks = []
        for ch in range(1, 27):
            f = work / "selscan" / f"MAIN_vs_{comp}_chr{ch}.xpehh.out"
            if f.exists():
                skip = 1 if _has_selscan_header(f) else 0
                df = pd.read_csv(f, sep=r"\s+", header=None, skiprows=skip,
                                 names=["id", "pos", "gpos", "p1", "ihh1", "p2", "ihh2", "xpehh_raw"])
                df["chr"] = ch
                chunks.append(df)
        if chunks:
            xp = pd.concat(chunks, ignore_index=True)
            for col in ("pos", "xpehh_raw"):
                xp[col] = pd.to_numeric(xp[col], errors="coerce")
            xp = xp.dropna(subset=["pos", "xpehh_raw"]).copy()
            xp["pos"] = xp["pos"].astype(int)
            xp["xpehh_norm"] = (xp["xpehh_raw"] - xp["xpehh_raw"].mean()) / max(xp["xpehh_raw"].std(), 1e-8)
            xp["win"] = (xp["pos"] // 50000) * 50000
            xw = xp.groupby(["chr", "win"], as_index=False).agg(
                n_snps=("xpehh_norm", "size"),
                mean_xpehh=("xpehh_norm", "mean"),
                max_xpehh=("xpehh_norm", "max"),
            )
            xw = xw[xw["n_snps"] >= 5]
            xw.to_csv(out / f"xpehh_MAIN_vs_{comp}_50kb.tsv", sep="\t", index=False)
            xp_wins[comp] = xw

    # Intersect GWAS ±250 kb regions with Fst, iHS, XP-EHH, ROH
    overlap_rows = []
    fst_dfs = {}
    for comp in ["HU", "STH", "EF"]:
        ff = out / f"fst_MAIN_vs_{comp}.windowed.weir.fst"
        if ff.exists():
            fst_dfs[comp] = pd.read_csv(ff, sep="\t")

    roh_hs = pd.read_csv(out / "roh_MAIN.hom.summary", sep=r"\s+") if (out / "roh_MAIN.hom.summary").exists() else pd.DataFrame()

    for label, ch, pos in GWAS_LOCI:
        rec = {"locus": label, "chr": ch, "pos": pos}
        if not ihs_win.empty:
            sub_i = ihs_win[(ihs_win["chr"] == ch) & (ihs_win["win"].between(pos - 250000, pos + 250000))]
            rec["ihs_max_win"] = float(sub_i["mean_abs_ihs"].max()) if len(sub_i) else np.nan
            rec["ihs_99pct"] = float(ihs_thr)
        for comp in ["HU", "STH", "EF"]:
            if comp in fst_dfs:
                fdf = fst_dfs[comp]
                sub_f = fdf[(fdf["CHROM"] == ch) & (fdf["BIN_START"].between(pos - 250000, pos + 250000))]
                rec[f"fst_{comp}_max"] = float(sub_f["WEIGHTED_FST"].max()) if len(sub_f) else np.nan
                rec[f"fst_{comp}_99pct"] = float(fdf["WEIGHTED_FST"].quantile(0.99))
            if comp in xp_wins:
                xdf = xp_wins[comp]
                sub_x = xdf[(xdf["chr"] == ch) & (xdf["win"].between(pos - 250000, pos + 250000))]
                rec[f"xpehh_{comp}_max"] = float(sub_x["mean_xpehh"].max()) if len(sub_x) else np.nan
                rec[f"xpehh_{comp}_99pct"] = float(xdf["mean_xpehh"].quantile(0.99))
        if not roh_hs.empty:
            sub_r = roh_hs[(roh_hs["CHR"] == ch) & (roh_hs["BP"].between(pos - 250000, pos + 250000))]
            rec["roh_max_freq"] = float(sub_r["UNAFF"].max() / 366.0) if len(sub_r) else np.nan
        overlap_rows.append(rec)
    pd.DataFrame(overlap_rows).to_csv(out / "selection_gwas_overlap.tsv", sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refseq", required=True)
    args = ap.parse_args()
    summarize_ld_decay(Path(args.work), Path(args.out))
    summarize_roh(Path(args.out), Path(args.refseq))
    summarize_selection_and_overlap(Path(args.work), Path(args.out))
    print("Popgen summary completed.")


if __name__ == "__main__":
    main()
