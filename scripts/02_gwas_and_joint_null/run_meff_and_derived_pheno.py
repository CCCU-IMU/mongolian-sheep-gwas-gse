"""Step 2: Phenotypic correlation structure, Meff calibration, and derived integrative phenotypes."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
QC = ROOT / "8 整理数据"
OUT = Path(__file__).resolve().parent


def residualize_series(y: pd.Series, cov_df: pd.DataFrame) -> pd.Series:
    sub = y.notna()
    yv = y.loc[sub].to_numpy(dtype=float)
    dummies = pd.get_dummies(cov_df.loc[sub], dtype=float)
    design = np.ones((sub.sum(), 1), dtype=float)
    for col in dummies.columns:
        cand = np.column_stack([design, dummies[col].to_numpy()])
        if np.linalg.matrix_rank(cand) > design.shape[1]:
            design = cand
    coef, _, _, _ = np.linalg.lstsq(design, yv, rcond=None)
    res = yv - design @ coef
    out = pd.Series(np.nan, index=y.index, dtype=float)
    out.loc[sub] = res
    return out


def compute_meff(corr_mat: np.ndarray) -> dict:
    # Ensure symmetric PSD
    corr_mat = 0.5 * (corr_mat + corr_mat.T)
    np.fill_diagonal(corr_mat, 1.0)
    eigvals = np.linalg.eigvalsh(corr_mat)
    eigvals = np.sort(eigvals)[::-1]
    eigvals_pos = np.maximum(eigvals, 0.0)
    M = len(eigvals)
    # 1. Nyholt (2004): 1 + (M - 1)*(1 - Var(lambda)/M), using sample/population var? Nyholt uses ddof=1 usually; check both
    var_lam = np.var(eigvals, ddof=1) if M > 1 else 0.0
    meff_nyholt = 1.0 + (M - 1.0) * (1.0 - var_lam / M) if M > 1 else 1.0
    # 2. Li & Ji (2005)
    abs_lam = np.abs(eigvals_pos)
    meff_liji = float(np.sum((abs_lam >= 1.0).astype(float) + (abs_lam - np.floor(abs_lam))))
    # 3. Gao et al. (2008) simpleM: smallest k explaining >= 99.5% of total variance
    cum_prop = np.cumsum(eigvals_pos) / np.sum(eigvals_pos)
    meff_gao995 = int(np.searchsorted(cum_prop, 0.995) + 1)
    meff_gao99 = int(np.searchsorted(cum_prop, 0.99) + 1)
    return {
        "n_traits": M,
        "meff_nyholt": float(meff_nyholt),
        "meff_liji": float(meff_liji),
        "meff_gao995": meff_gao995,
        "meff_gao99": meff_gao99,
        "top_eigenvalue": float(eigvals_pos[0]),
        "pc1_var_pct": float(eigvals_pos[0] / M * 100.0),
    }


def make_corr_psd(df_traits: pd.DataFrame) -> np.ndarray:
    # Pairwise Pearson correlation; clip negative eigenvalues if pairwise missingness causes slight non-PSD
    C = df_traits.corr(min_periods=10).fillna(0.0).to_numpy(dtype=float)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    vals, vecs = np.linalg.eigh(C)
    if vals.min() < 0:
        vals = np.maximum(vals, 0.0)
        C = (vecs * vals) @ vecs.T
        d = np.sqrt(np.diag(C))
        C = C / np.outer(d, d)
        np.fill_diagonal(C, 1.0)
    return C


def fit_complete_pca(df_sub: pd.DataFrame, cols: list[str], prefix: str):
    complete = df_sub[cols].dropna()
    X = complete.to_numpy(dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    Z = (X - mu) / sd
    pca = PCA(n_components=min(2, len(cols)))
    scores = pca.fit_transform(Z)
    # Orient PC1 so mean loading is positive (larger = larger body size)
    loadings = pca.components_.copy()
    if loadings[0].sum() < 0:
        loadings[0] *= -1
        scores[:, 0] *= -1
    out = pd.DataFrame(index=df_sub.index)
    out[f"{prefix}_PC1"] = np.nan
    out.loc[complete.index, f"{prefix}_PC1"] = scores[:, 0]
    if scores.shape[1] > 1:
        out[f"{prefix}_PC2"] = np.nan
        out.loc[complete.index, f"{prefix}_PC2"] = scores[:, 1]
    load_rows = []
    for k in range(loadings.shape[0]):
        for j, col in enumerate(cols):
            load_rows.append({
                "pca_model": prefix,
                "n_complete": len(complete),
                "component": f"PC{k+1}",
                "var_explained_pct": float(pca.explained_variance_ratio_[k] * 100.0),
                "trait": col,
                "loading": float(loadings[k, j]),
            })
    return out, load_rows


def main():
    samples = pd.read_csv(QC / "phenotype/samples.tsv", sep="\t").set_index("IID")
    ph_ewe = pd.read_csv(QC / "phenotype/pheno_ewe.tsv", sep="\t").set_index("IID")
    ph_lamb = pd.read_csv(QC / "phenotype/pheno_lamb_growth.tsv", sep="\t").set_index("IID")
    ph_ewe_qc = ph_ewe.loc[ph_ewe["in_main_qc"] == 1].copy()
    ph_lamb_qc = ph_lamb.loc[ph_lamb["in_main_qc"] == 1].copy()

    lab_ewe = samples.loc[ph_ewe_qc.index, "lab_id"].astype(str)
    cohort_ewe = np.select([lab_ewe.str.startswith("2017D"), lab_ewe.str.startswith("FS")], ["2017D", "FS"], "2016")

    # 1. Build covariate-residualized trait matrices matching 12 GWAS_全规格/run.py
    lamb_traits = [c for c in ph_lamb_qc.columns if c.split("_")[0] in ["BW", "WH", "BL", "CG", "CD", "HH", "HW", "CC"]]
    cov_lamb = pd.DataFrame({
        "sex": ph_lamb_qc["sex"].fillna("unknown"),
        "birth_type": ph_lamb_qc["birth_type"].fillna("unknown"),
    }, index=ph_lamb_qc.index)
    res_lamb = pd.DataFrame({t: residualize_series(ph_lamb_qc[t], cov_lamb) for t in lamb_traits})

    ewe_body_traits = [c for c in ph_ewe_qc.columns if c.startswith("ewe_")]
    lamb1_traits = [c for c in ph_ewe_qc.columns if c.startswith("lamb1_") and c not in ("lamb1_year", "lamb1_n_lambs_recorded")]
    repro_traits = ["LS_ever_twin", "LS_mean", "LS_2017", "LS_2018"]

    res_ewe_dict = {}
    for t in ewe_body_traits + repro_traits:
        cov_e = pd.DataFrame({"cohort": cohort_ewe}, index=ph_ewe_qc.index)
        res_ewe_dict[t] = residualize_series(ph_ewe_qc[t], cov_e)
    for t in lamb1_traits:
        cov_l1 = pd.DataFrame({
            "cohort": cohort_ewe,
            "year": ph_ewe_qc["lamb1_year"].fillna(-1).astype(int).astype(str),
        }, index=ph_ewe_qc.index)
        if t != "lamb1_litter_BW":
            cov_l1["recorded_litter_size"] = ph_ewe_qc["lamb1_n_lambs_recorded"].fillna(-1).astype(int).astype(str)
        res_ewe_dict[t] = residualize_series(ph_ewe_qc[t], cov_l1)
    res_ewe_all = pd.DataFrame(res_ewe_dict)

    # Save correlation matrices
    C_ewe_body = make_corr_psd(res_ewe_all[ewe_body_traits])
    C_lamb = make_corr_psd(res_lamb[lamb_traits])
    C_lamb1 = make_corr_psd(res_ewe_all[lamb1_traits])
    C_repro = make_corr_psd(res_ewe_all[repro_traits])
    C_ewe_21 = make_corr_psd(res_ewe_all[ewe_body_traits + lamb1_traits + repro_traits])

    # Raw (unresidualized) lamb and ewe body corr for comparison
    C_ewe_body_raw = make_corr_psd(ph_ewe_qc[ewe_body_traits])
    C_lamb_raw = make_corr_psd(ph_lamb_qc[lamb_traits])

    pd.DataFrame(C_ewe_body, index=ewe_body_traits, columns=ewe_body_traits).to_csv(OUT / "corr_ewe_body_resid.tsv", sep="\t")
    pd.DataFrame(C_lamb, index=lamb_traits, columns=lamb_traits).to_csv(OUT / "corr_lamb_growth_resid.tsv", sep="\t")

    # 2. Meff calculations
    m_ewe_body = compute_meff(C_ewe_body)
    m_lamb = compute_meff(C_lamb)
    m_lamb1 = compute_meff(C_lamb1)
    m_repro = compute_meff(C_repro)
    m_ewe_21 = compute_meff(C_ewe_21)

    meff_summary = [
        {"scope": "ewe_body (residualized)", **m_ewe_body},
        {"scope": "ewe_body (raw)", **compute_meff(C_ewe_body_raw)},
        {"scope": "lamb_growth_25 (residualized)", **m_lamb},
        {"scope": "lamb_growth_25 (raw)", **compute_meff(C_lamb_raw)},
        {"scope": "lamb1_maternal_9 (residualized)", **m_lamb1},
        {"scope": "repro_4 (residualized)", **m_repro},
        {"scope": "ewe_cohort_21 (residualized)", **m_ewe_21},
        {
            "scope": "study_wide_46 (ewe21 + lamb25 block-diagonal)",
            "n_traits": 46,
            "meff_nyholt": m_ewe_21["meff_nyholt"] + m_lamb["meff_nyholt"],
            "meff_liji": m_ewe_21["meff_liji"] + m_lamb["meff_liji"],
            "meff_gao995": m_ewe_21["meff_gao995"] + m_lamb["meff_gao995"],
            "meff_gao99": m_ewe_21["meff_gao99"] + m_lamb["meff_gao99"],
            "top_eigenvalue": max(m_ewe_21["top_eigenvalue"], m_lamb["top_eigenvalue"]),
            "pc1_var_pct": np.nan,
        },
    ]
    meff_df = pd.DataFrame(meff_summary)
    meff_df.to_csv(OUT / "meff_summary.tsv", sep="\t", index=False)
    print(meff_df.to_string(index=False))

    # Apply Meff to the genome-wide significant SNP hits from 14 GWAS_投稿复核/SNP_cross_trait.tsv
    cross = pd.read_csv(ROOT / "14 GWAS_投稿复核/SNP_cross_trait.tsv", sep="\t")
    top5 = cross.head(5).copy()
    study_row = meff_df[meff_df["scope"].str.startswith("study_wide_46")].iloc[0]
    mod_map = {
        "ewe_CG": m_ewe_body,
        "ewe_WH": m_ewe_body,
        "lamb1_litter_BW": m_lamb1,
        "CG_3m": m_lamb,
        "WH_6m": m_lamb,
    }
    cal_rows = []
    for _, r in top5.iterrows():
        mm = mod_map[r["trait"]]
        pgw = float(r["p_genomewide"])
        cal_rows.append({
            "trait": r["trait"],
            "description": r["description"],
            "n": int(r["n"]),
            "min_p_nominal": float(r["min_p"]),
            "p_genomewide_single_trait": pgw,
            "module_n_traits": mm["n_traits"],
            "module_meff_liji": mm["meff_liji"],
            "module_p_meff_liji": min(1.0, pgw * mm["meff_liji"]),
            "study_meff_nyholt": study_row["meff_nyholt"],
            "study_meff_liji": study_row["meff_liji"],
            "study_meff_gao995": study_row["meff_gao995"],
            "study_p_meff_nyholt": min(1.0, pgw * study_row["meff_nyholt"]),
            "study_p_meff_liji": min(1.0, pgw * study_row["meff_liji"]),
            "study_p_meff_gao995": min(1.0, pgw * study_row["meff_gao995"]),
            "study_holm_46": float(r["holm"]),
            "study_bonferroni_46": float(r["bonferroni"]),
        })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(OUT / "meff_correction.tsv", sep="\t", index=False)

    # 3. Derived integrative phenotypes
    load_all = []
    # Ewe PCA on 8 ewe body-size traits
    ewe_pca, ld_ewe = fit_complete_pca(ph_ewe_qc, ewe_body_traits, "ewe_size")
    load_all.extend(ld_ewe)
    derived_ewe = pd.DataFrame({"IID": ph_ewe_qc.index, "in_main_qc": ph_ewe_qc["in_main_qc"]}).set_index("IID")
    derived_ewe["ewe_size_PC1"] = ewe_pca["ewe_size_PC1"]
    derived_ewe["ewe_size_PC2"] = ewe_pca["ewe_size_PC2"]
    # ewe_CG adjusted for ewe_BW (within-ewe thoracic conformation independent of body weight)
    ewe_cg_bw_ok = ph_ewe_qc[["ewe_CG", "ewe_BW"]].dropna()
    coef_eb = np.polyfit(ewe_cg_bw_ok["ewe_BW"], ewe_cg_bw_ok["ewe_CG"], 1)
    derived_ewe["ewe_CG_adj_BW"] = np.nan
    derived_ewe.loc[ewe_cg_bw_ok.index, "ewe_CG_adj_BW"] = (
        ewe_cg_bw_ok["ewe_CG"] - (coef_eb[0] * ewe_cg_bw_ok["ewe_BW"] + coef_eb[1])
    )
    derived_ewe["cohort"] = cohort_ewe
    derived_ewe.reset_index().to_csv(OUT / "derived_pheno_ewe.tsv", sep="\t", index=False)

    # Lamb age-specific PC1 (0m, 3m, 6m), CG_3m_adj_BW, and interval gains
    derived_lamb = pd.DataFrame({
        "IID": ph_lamb_qc.index,
        "in_main_qc": ph_lamb_qc["in_main_qc"],
        "sex": ph_lamb_qc["sex"],
        "birth_type": ph_lamb_qc["birth_type"],
    }).set_index("IID")
    for age in ["0m", "3m", "6m"]:
        cols_age = [f"{tr}_{age}" for tr in ["BW", "WH", "BL", "CG", "CD", "HH", "HW", "CC"]]
        pca_age, ld_age = fit_complete_pca(ph_lamb_qc, cols_age, f"lamb_{age}")
        load_all.extend(ld_age)
        derived_lamb[f"lamb_{age}_PC1"] = pca_age[f"lamb_{age}_PC1"]
    # CG_3m adjusted for BW_3m
    l_cg_bw_ok = ph_lamb_qc[["CG_3m", "BW_3m"]].dropna()
    coef_lb = np.polyfit(l_cg_bw_ok["BW_3m"], l_cg_bw_ok["CG_3m"], 1)
    derived_lamb["CG_3m_adj_BW"] = np.nan
    derived_lamb.loc[l_cg_bw_ok.index, "CG_3m_adj_BW"] = (
        l_cg_bw_ok["CG_3m"] - (coef_lb[0] * l_cg_bw_ok["BW_3m"] + coef_lb[1])
    )
    # Interval gains
    derived_lamb["BW_gain_0_3m"] = ph_lamb_qc["BW_3m"] - ph_lamb_qc["BW_0m"]
    derived_lamb["BW_gain_3_6m"] = ph_lamb_qc["BW_6m"] - ph_lamb_qc["BW_3m"]
    derived_lamb["BW_gain_0_6m"] = ph_lamb_qc["BW_6m"] - ph_lamb_qc["BW_0m"]
    derived_lamb["CG_gain_0_3m"] = ph_lamb_qc["CG_3m"] - ph_lamb_qc["CG_0m"]
    derived_lamb["CG_gain_3_6m"] = ph_lamb_qc["CG_6m"] - ph_lamb_qc["CG_3m"]
    derived_lamb["CG_gain_0_6m"] = ph_lamb_qc["CG_6m"] - ph_lamb_qc["CG_0m"]
    derived_lamb.reset_index().to_csv(OUT / "derived_pheno_lamb.tsv", sep="\t", index=False)
    pd.DataFrame(load_all).to_csv(OUT / "pca_loadings.tsv", sep="\t", index=False)

    # 4. Figure: Residualized Phenotypic Correlation Heatmaps + Meff comparison
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.0, 1.35, 1.0]})

    im0 = axes[0].imshow(C_ewe_body, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(ewe_body_traits)))
    axes[0].set_xticklabels([t.replace("ewe_", "") for t in ewe_body_traits], fontsize=8, rotation=35, ha="right")
    axes[0].set_yticks(range(len(ewe_body_traits)))
    axes[0].set_yticklabels(ewe_body_traits, fontsize=8)
    for i in range(len(ewe_body_traits)):
        for j in range(len(ewe_body_traits)):
            axes[0].text(j, i, f"{C_ewe_body[i,j]:.2f}", ha="center", va="center",
                         fontsize=6.5, color="white" if abs(C_ewe_body[i,j]) > 0.5 else "black")
    axes[0].set_title(f"A. Ewe Body Corr (M=8, Meff_LiJi={m_ewe_body['meff_liji']:.1f})", fontweight="bold", fontsize=10, loc="left")

    im1 = axes[1].imshow(C_lamb, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_xticks(range(len(lamb_traits)))
    axes[1].set_xticklabels(lamb_traits, fontsize=6.5, rotation=60, ha="right")
    axes[1].set_yticks(range(len(lamb_traits)))
    axes[1].set_yticklabels(lamb_traits, fontsize=6.5)
    axes[1].set_title(f"B. Lamb Growth Corr (M=25, Meff_LiJi={m_lamb['meff_liji']:.1f})", fontweight="bold", fontsize=10, loc="left")
    fig.colorbar(im1, ax=axes[1], fraction=0.04, pad=0.02, label="Residual Pearson r")

    # Panel C: Multiple testing calibration comparison for ewe_CG & CG_3m
    ax = axes[2]
    methods = ["Single-trait\nEmpirical", "Module Meff\n(Li & Ji)", "Study Meff\n(Nyholt)", "Study Meff\n(Li & Ji)", "Study Holm\n(M=46)"]
    vals_ewe = [
        cal_df.loc[cal_df["trait"] == "ewe_CG", "p_genomewide_single_trait"].iloc[0],
        cal_df.loc[cal_df["trait"] == "ewe_CG", "module_p_meff_liji"].iloc[0],
        cal_df.loc[cal_df["trait"] == "ewe_CG", "study_p_meff_nyholt"].iloc[0],
        cal_df.loc[cal_df["trait"] == "ewe_CG", "study_p_meff_liji"].iloc[0],
        cal_df.loc[cal_df["trait"] == "ewe_CG", "study_holm_46"].iloc[0],
    ]
    vals_lamb = [
        cal_df.loc[cal_df["trait"] == "CG_3m", "p_genomewide_single_trait"].iloc[0],
        cal_df.loc[cal_df["trait"] == "CG_3m", "module_p_meff_liji"].iloc[0],
        cal_df.loc[cal_df["trait"] == "CG_3m", "study_p_meff_nyholt"].iloc[0],
        cal_df.loc[cal_df["trait"] == "CG_3m", "study_p_meff_liji"].iloc[0],
        cal_df.loc[cal_df["trait"] == "CG_3m", "study_holm_46"].iloc[0],
    ]
    xp = np.arange(len(methods))
    w = 0.35
    ax.bar(xp - w / 2, -np.log10(vals_ewe), width=w, color="#2b5c8f", label="ewe_CG (rs402620672)")
    ax.bar(xp + w / 2, -np.log10(vals_lamb), width=w, color="#d95f02", label="CG_3m (rs407051327)")
    ax.axhline(-np.log10(0.05), color="red", linestyle="--", lw=1.2, label="Alpha = 0.05")
    ax.set_xticks(xp)
    ax.set_xticklabels(methods, fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("-log10(Adjusted Empirical P)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("C. Meff Multi-Trait Calibration", fontweight="bold", fontsize=10, loc="left")

    plt.tight_layout()
    fig.savefig(OUT / "fig_pheno_corr_meff.png", dpi=300)
    fig.savefig(OUT / "fig_pheno_corr_meff.pdf")
    plt.close(fig)
    print("Step 2 completed successfully.")


if __name__ == "__main__":
    main()
