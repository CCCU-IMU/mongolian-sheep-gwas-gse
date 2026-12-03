"""Prepare sample-aligned GCTA and GEMMA phenotype/covariate files for Job C."""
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


def write_covar_no_header(mat: np.ndarray, path: Path):
    np.savetxt(path, mat, fmt="%.6f", delimiter="\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", required=True)
    ap.add_argument("--samples-tsv", required=True)
    ap.add_argument("--pheno-ewe", required=True)
    ap.add_argument("--pheno-lamb", required=True)
    ap.add_argument("--derived-ewe", required=True)
    ap.add_argument("--derived-lamb", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    fam = pd.read_csv(args.fam, sep=r"\s+", header=None, dtype=str, names=["fid", "iid", "pid", "mid", "sex", "ph"])
    samples = pd.read_csv(args.samples_tsv, sep="\t").set_index("IID")
    ph_ewe = pd.read_csv(args.pheno_ewe, sep="\t").set_index("IID").reindex(fam["iid"])
    ph_lamb = pd.read_csv(args.pheno_lamb, sep="\t").set_index("IID").reindex(fam["iid"])
    der_ewe = pd.read_csv(args.derived_ewe, sep="\t").set_index("IID").reindex(fam["iid"])
    der_lamb = pd.read_csv(args.derived_lamb, sep="\t").set_index("IID").reindex(fam["iid"])

    # Ewe cohort covariate matrix (cohort_2017D, cohort_FS vs 2016)
    lab = samples.reindex(fam["iid"])["lab_id"].astype(str)
    cohort = np.select([lab.str.startswith("2017D"), lab.str.startswith("FS")], ["2017D", "FS"], "2016")
    is_ewe = (samples.reindex(fam["iid"])["category"] == "ewe").to_numpy() | ph_ewe["ewe_BW"].notna().to_numpy()
    ewe_df = pd.DataFrame({"cohort": cohort}, index=fam["iid"])
    # Subset keep list for ewes and lambs
    ewe_mask = (ph_ewe["in_main_qc"] == 1).to_numpy() & ph_ewe[[c for c in ph_ewe.columns if c.startswith("ewe_")]].notna().any(axis=1).to_numpy()
    lamb_mask = (ph_lamb["in_main_qc"] == 1).to_numpy()

    fam.loc[ewe_mask, ["fid", "iid"]].to_csv(out / "keep_ewe.txt", sep="\t", index=False, header=False)
    fam.loc[lamb_mask, ["fid", "iid"]].to_csv(out / "keep_lamb.txt", sep="\t", index=False, header=False)

    # GCTA discrete covariate files (FID IID cohort) & (FID IID sex birth_type)
    pd.DataFrame({
        "FID": fam.loc[ewe_mask, "fid"].to_numpy(),
        "IID": fam.loc[ewe_mask, "iid"].to_numpy(),
        "cohort": cohort[ewe_mask],
    }).to_csv(out / "gcta_ewe.covar", sep="\t", index=False, header=False)

    pd.DataFrame({
        "FID": fam.loc[lamb_mask, "fid"].to_numpy(),
        "IID": fam.loc[lamb_mask, "iid"].to_numpy(),
        "sex": ph_lamb.loc[lamb_mask, "sex"].fillna("unknown").to_numpy(),
        "birth_type": ph_lamb.loc[lamb_mask, "birth_type"].fillna("unknown").to_numpy(),
    }).to_csv(out / "gcta_lamb.covar", sep="\t", index=False, header=False)

    # GCTA phenotype files
    ewe_gcta_traits = ["ewe_CG", "ewe_BW", "ewe_WH", "ewe_BL", "ewe_CD", "ewe_HH", "ewe_HW", "ewe_CC"]
    for tr in ewe_gcta_traits:
        vals = ph_ewe[tr].apply(lambda x: f"{x:.6f}" if pd.notna(x) else "NA").to_numpy()
        pd.DataFrame({"FID": fam["fid"].to_numpy(), "IID": fam["iid"].to_numpy(), tr: vals}).to_csv(
            out / f"gcta_{tr}.pheno", sep="\t", index=False, header=False, na_rep="NA"
        )
    lamb_gcta_traits = ["CG_3m", "BW_3m", "BW_6m", "BW_0m", "CG_0m", "CG_6m", "CD_3m", "WH_3m", "WH_6m", "BL_6m", "CC_3m"]
    for tr in lamb_gcta_traits:
        vals = ph_lamb[tr].apply(lambda x: f"{x:.6f}" if pd.notna(x) else "NA").to_numpy()
        pd.DataFrame({"FID": fam["fid"].to_numpy(), "IID": fam["iid"].to_numpy(), tr: vals}).to_csv(
            out / f"gcta_{tr}.pheno", sep="\t", index=False, header=False, na_rep="NA"
        )

    # GEMMA Multivariate bundles (aligned to full main_qc.fam)
    bundles = {
        "mvlmm_ewe_thorax": (ph_ewe, ["ewe_CG", "ewe_CD", "ewe_BW"], "ewe"),
        "mvlmm_ewe_frame": (ph_ewe, ["ewe_WH", "ewe_BL", "ewe_HH"], "ewe"),
        "mvlmm_lamb_BW": (ph_lamb, ["BW_0m", "BW_3m", "BW_6m"], "lamb"),
        "mvlmm_lamb_CG": (ph_lamb, ["CG_0m", "CG_3m", "CG_6m"], "lamb"),
        "mvlmm_lamb_3m_size": (ph_lamb, ["BW_3m", "CG_3m", "CD_3m"], "lamb"),
    }
    for bname, (df_src, cols, grp) in bundles.items():
        # GEMMA mvLMM requires complete or handles partial; keep individuals with >=1 non-missing in group
        ok = (df_src["in_main_qc"] == 1) & df_src[cols].notna().all(axis=1)
        if grp == "ewe":
            des = full_rank_design(ewe_df.loc[ok])
        else:
            cov_l = pd.DataFrame({
                "sex": ph_lamb["sex"].fillna("unknown"),
                "birth_type": ph_lamb["birth_type"].fillna("unknown"),
            }, index=fam["iid"])
            des = full_rank_design(cov_l.loc[ok])
        full_des = np.zeros((len(fam), des.shape[1]), dtype=float)
        full_des[ok.to_numpy()] = des
        full_des[:, 0] = 1.0
        write_covar_no_header(full_des, out / f"{bname}.covar.txt")
        with open(out / f"{bname}.pheno.txt", "w") as f:
            for idx_r, is_ok in enumerate(ok.to_numpy()):
                if is_ok:
                    vals = [f"{df_src.iloc[idx_r][c]:.6f}" for c in cols]
                    f.write("\t".join(vals) + "\n")
                else:
                    f.write("\t".join(["NA"] * len(cols)) + "\n")

    # GEMMA Univariate derived integrative traits
    for tr in ["ewe_size_PC1", "ewe_size_PC2", "ewe_CG_adj_BW"]:
        ok = (der_ewe["in_main_qc"] == 1) & der_ewe[tr].notna()
        des = full_rank_design(ewe_df.loc[ok])
        full_des = np.zeros((len(fam), des.shape[1]), dtype=float)
        full_des[ok.to_numpy()] = des
        full_des[:, 0] = 1.0
        write_covar_no_header(full_des, out / f"der_{tr}.covar.txt")
        with open(out / f"der_{tr}.pheno.txt", "w") as f:
            for is_ok, val in zip(ok.to_numpy(), der_ewe[tr].to_numpy(dtype=float)):
                f.write(f"{val:.6f}\n" if is_ok else "NA\n")

    der_lamb_traits = [
        "lamb_0m_PC1", "lamb_3m_PC1", "lamb_6m_PC1", "CG_3m_adj_BW",
        "BW_gain_0_3m", "BW_gain_3_6m", "BW_gain_0_6m",
        "CG_gain_0_3m", "CG_gain_3_6m", "CG_gain_0_6m",
    ]
    for tr in der_lamb_traits:
        ok = (der_lamb["in_main_qc"] == 1) & der_lamb[tr].notna()
        cov_l = pd.DataFrame({
            "sex": ph_lamb["sex"].fillna("unknown"),
            "birth_type": ph_lamb["birth_type"].fillna("unknown"),
        }, index=fam["iid"])
        des = full_rank_design(cov_l.loc[ok])
        full_des = np.zeros((len(fam), des.shape[1]), dtype=float)
        full_des[ok.to_numpy()] = des
        full_des[:, 0] = 1.0
        write_covar_no_header(full_des, out / f"der_{tr}.covar.txt")
        with open(out / f"der_{tr}.pheno.txt", "w") as f:
            for is_ok, val in zip(ok.to_numpy(), der_lamb[tr].to_numpy(dtype=float)):
                f.write(f"{val:.6f}\n" if is_ok else "NA\n")

    print("Prepared Job C GCTA & GEMMA phenotype/covariate inputs.")


if __name__ == "__main__":
    main()
