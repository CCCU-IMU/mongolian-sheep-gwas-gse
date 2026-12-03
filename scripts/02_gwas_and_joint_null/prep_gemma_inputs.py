"""Prepare sample-aligned GEMMA phenotype & covariate files for Hu300 WGS and imputed Mongolian chip cohorts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def full_rank_design(cov_df: pd.DataFrame) -> np.ndarray:
    dummies = pd.get_dummies(cov_df, dtype=float)
    design = np.ones((len(cov_df), 1), dtype=float)
    for col in dummies.columns:
        cand = np.column_stack([design, dummies[col].to_numpy()])
        if np.linalg.matrix_rank(cand) > design.shape[1]:
            design = cand
    return design


def prep_hu300(fam_path: Path, pheno_tsv: Path, outdir: Path):
    fam = pd.read_csv(fam_path, sep=r"\s+", header=None, dtype=str, names=["fid", "iid", "pid", "mid", "sex", "ph"])
    ph = pd.read_csv(pheno_tsv, sep="\t").set_index("vcf_id").reindex(fam["iid"])
    outdir.mkdir(parents=True, exist_ok=True)
    traits = ["CG", "BW", "BH", "BL", "CBC", "litter_size"]

    # 1. All matched samples (covariates: intercept, sex_num, age_months centered)
    age_all = ph["age_months"].fillna(ph["age_months"].median())
    age_all_z = (age_all - age_all.mean()) / max(age_all.std(), 1e-6)
    cov_all = np.column_stack([np.ones(len(fam)), ph["sex_num"].fillna(0.0).to_numpy(), age_all_z.to_numpy()])
    np.savetxt(outdir / "hu300_all.covar.txt", cov_all, fmt="%.6f", delimiter="\t")
    for tr in traits:
        vals = ph[tr].to_numpy(dtype=float)
        with open(outdir / f"hu300_all_{tr}.pheno.txt", "w") as f:
            for v in vals:
                f.write(f"{v:.6f}\n" if np.isfinite(v) else "NA\n")

    # 2. Ewe-only subset (mask rams to NA in pheno; covariate: intercept, age_months centered)
    is_ewe = (ph["sex"] == "ewe").to_numpy()
    age_ewe = ph.loc[is_ewe, "age_months"]
    age_fill = ph["age_months"].fillna(age_ewe.median())
    age_ewe_z = (age_fill - age_ewe.mean()) / max(age_ewe.std(), 1e-6)
    cov_ewe = np.column_stack([np.ones(len(fam)), age_ewe_z.to_numpy()])
    np.savetxt(outdir / "hu300_ewe.covar.txt", cov_ewe, fmt="%.6f", delimiter="\t")
    for tr in traits:
        vals = ph[tr].to_numpy(dtype=float)
        with open(outdir / f"hu300_ewe_{tr}.pheno.txt", "w") as f:
            for ok, v in zip(is_ewe, vals):
                f.write(f"{v:.6f}\n" if (ok and np.isfinite(v)) else "NA\n")
    print(f"Prepared Hu300 GEMMA files for {len(fam)} samples ({is_ewe.sum()} ewes).")


def prep_mongol_imputed(fam_path: Path, samples_tsv: Path, pheno_ewe_tsv: Path, pheno_lamb_tsv: Path, outdir: Path):
    fam = pd.read_csv(fam_path, sep=r"\s+", header=None, dtype=str, names=["fid", "iid", "pid", "mid", "sex", "ph"])
    samples = pd.read_csv(samples_tsv, sep="\t").set_index("IID")
    ph_ewe = pd.read_csv(pheno_ewe_tsv, sep="\t").set_index("IID").reindex(fam["iid"])
    ph_lamb = pd.read_csv(pheno_lamb_tsv, sep="\t").set_index("IID").reindex(fam["iid"])
    outdir.mkdir(parents=True, exist_ok=True)

    # ewe_CG
    ewe_ok = (ph_ewe["in_main_qc"] == 1) & ph_ewe["ewe_CG"].notna()
    lab = samples.reindex(fam["iid"])["lab_id"].astype(str)
    cohort = np.select([lab.str.startswith("2017D"), lab.str.startswith("FS")], ["2017D", "FS"], "2016")
    cov_ewe = pd.DataFrame({"cohort": cohort}, index=fam["iid"])
    des_ewe = full_rank_design(cov_ewe.loc[ewe_ok])
    # Map full-rank design back to all fam rows (0 for non-ewe_ok)
    full_des_ewe = np.zeros((len(fam), des_ewe.shape[1]), dtype=float)
    full_des_ewe[ewe_ok.to_numpy()] = des_ewe
    full_des_ewe[:, 0] = 1.0
    np.savetxt(outdir / "mongol_ewe_CG.covar.txt", full_des_ewe, fmt="%.6f", delimiter="\t")
    with open(outdir / "mongol_ewe_CG.pheno.txt", "w") as f:
        for ok, v in zip(ewe_ok.to_numpy(), ph_ewe["ewe_CG"].to_numpy(dtype=float)):
            f.write(f"{v:.6f}\n" if ok else "NA\n")

    # Lamb CG_3m, BW_3m, BW_6m
    for tr in ["CG_3m", "BW_3m", "BW_6m"]:
        l_ok = (ph_lamb["in_main_qc"] == 1) & ph_lamb[tr].notna()
        cov_l = pd.DataFrame({
            "sex": ph_lamb["sex"].fillna("unknown"),
            "birth_type": ph_lamb["birth_type"].fillna("unknown"),
        }, index=fam["iid"])
        des_l = full_rank_design(cov_l.loc[l_ok])
        full_des_l = np.zeros((len(fam), des_l.shape[1]), dtype=float)
        full_des_l[l_ok.to_numpy()] = des_l
        full_des_l[:, 0] = 1.0
        np.savetxt(outdir / f"mongol_{tr}.covar.txt", full_des_l, fmt="%.6f", delimiter="\t")
        with open(outdir / f"mongol_{tr}.pheno.txt", "w") as f:
            for ok, v in zip(l_ok.to_numpy(), ph_lamb[tr].to_numpy(dtype=float)):
                f.write(f"{v:.6f}\n" if ok else "NA\n")
    print("Prepared imputed Mongolian GEMMA files.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["hu300", "mongol"])
    ap.add_argument("--fam", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pheno-tsv")
    ap.add_argument("--samples-tsv")
    ap.add_argument("--pheno-ewe")
    ap.add_argument("--pheno-lamb")
    args = ap.parse_args()
    if args.mode == "hu300":
        prep_hu300(Path(args.fam), Path(args.pheno_tsv), Path(args.outdir))
    else:
        prep_mongol_imputed(Path(args.fam), Path(args.samples_tsv), Path(args.pheno_ewe), Path(args.pheno_lamb), Path(args.outdir))


if __name__ == "__main__":
    main()
