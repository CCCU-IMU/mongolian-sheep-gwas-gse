#!/usr/bin/env python3
"""
GSE Revision P1 #5.1: Equal-size downsampling stability (n = 28 per breed, 10 replicates)
for 50-kb windowed Weir-Cockerham Fst across MAIN vs HU, STH, and EF.
Verifies rank & percentile stability of BMPR1B (FecB) and the 3 GWAS candidate regions.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import subprocess
import numpy as np
import pandas as pd

ROOT = Path("/share/org/BGI/bgi_zhangsch/projects/mongolia_sheep_gwas/q2_upgrade_20261201")
ENVS = Path("/share/org/BGI/bgi_zhangsch/miniforge3/envs")
VCFT = str(ENVS / "uw_robustness/bin/vcftools")
WORK_B = ROOT / "jobB_popgen"
WORK_D = ROOT / "gse_rev_work/sel_downsample"
OUT = ROOT / "results/gse_revision"
WORK_D.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

LOCI = [
    ("BMPR1B_FecB_posctrl", 6, 29380000, 250000),
    ("OAR18_11.40Mb_eweCG", 18, 11397385, 250000),
    ("OAR18_14.29Mb_SLCO3A1", 18, 14289132, 250000),
    ("OAR13_66.81Mb_LBP_BPI", 13, 66811533, 250000),
]


def run_one(args):
    rep_i, contrast, pop1_file, pop2_file, vcf_path = args
    pref = WORK_D / f"fst_{contrast}_rep{rep_i}"
    subprocess.run([
        VCFT, "--gzvcf", str(vcf_path),
        "--weir-fst-pop", str(pop1_file),
        "--weir-fst-pop", str(pop2_file),
        "--fst-window-size", "50000", "--fst-window-step", "25000",
        "--out", str(pref),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    fpath = Path(f"{pref}.windowed.weir.fst")
    df = pd.read_csv(fpath, sep="\t")
    df = df[df["N_VARIANTS"] >= 3].copy()
    w = df["WEIGHTED_FST"].to_numpy(dtype=float)
    q99 = float(np.quantile(w, 0.99))
    q95 = float(np.quantile(w, 0.95))
    rows = []
    for lname, ch, pos, win in LOCI:
        sub = df[(df["CHROM"] == ch) & (df["BIN_END"] >= pos - win) & (df["BIN_START"] <= pos + win)]
        mx = float(sub["WEIGHTED_FST"].max()) if len(sub) else np.nan
        pct = float(np.mean(w <= mx) * 100.0) if np.isfinite(mx) else np.nan
        rows.append({
            "rep": rep_i, "contrast": contrast, "locus": lname,
            "max_fst": mx, "gw_q99": q99, "gw_q95": q95,
            "pct_rank": pct, "in_top1pct": bool(mx >= q99), "in_top5pct": bool(mx >= q95),
        })
    fpath.unlink(missing_ok=True)
    Path(f"{pref}.log").unlink(missing_ok=True)
    return rows


def main():
    vcf_path = WORK_B / "breed4_auto_v42.vcf.gz"
    if not vcf_path.exists():
        cands = list(WORK_B.glob("*.vcf.gz"))
        raise FileNotFoundError(f"breed4_auto_v42.vcf.gz not found; available: {[c.name for c in cands]}")

    pops = {}
    for br in ["MAIN", "HU", "STH", "EF"]:
        pfile = WORK_B / f"vcf_ids_{br}.txt"
        pops[br] = [ln.strip() for ln in pfile.read_text().splitlines() if ln.strip()]
        print(f"Pop {br}: n={len(pops[br])}", flush=True)

    n_sub = min(len(v) for v in pops.values())  # 28
    print(f"Equal-size downsampling n={n_sub} across 10 replicates...", flush=True)

    tasks = []
    for rep_i in range(1, 11):
        rng = random.Random(20261250 + rep_i)
        sub_files = {}
        for br, members in pops.items():
            chosen = sorted(rng.sample(members, n_sub))
            sf = WORK_D / f"sub_{br}_rep{rep_i}.txt"
            sf.write_text("\n".join(chosen) + "\n")
            sub_files[br] = sf
        for target in ["HU", "STH", "EF"]:
            tasks.append((rep_i, f"MAIN_vs_{target}", sub_files["MAIN"], sub_files[target], vcf_path))

    all_rows = []
    with ProcessPoolExecutor(max_workers=15) as ex:
        for res in ex.map(run_one, tasks):
            all_rows.extend(res)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "selection_downsampling_per_rep.tsv", sep="\t", index=False)
    agg = df.groupby(["contrast", "locus"]).agg(
        n_reps=("rep", "count"),
        mean_max_fst=("max_fst", "mean"), sd_max_fst=("max_fst", "std"),
        mean_gw_q99=("gw_q99", "mean"),
        mean_pct_rank=("pct_rank", "mean"), sd_pct_rank=("pct_rank", "std"),
        frac_top1pct=("in_top1pct", "mean"), frac_top5pct=("in_top5pct", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "selection_downsampling_stability.tsv", sep="\t", index=False)
    print("\n=== EQUAL-SIZE DOWNSAMPLING FST STABILITY (n=28/breed, 10 reps) ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
