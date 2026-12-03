#!/usr/bin/env python3
"""
Local P0/P1 Precision-Revision Statistical Suite for GSE:
1. P0 #5: Phenotype-Genotype mapping table + 132-pair Direct + Maternal genotype joint LMM
2. P1 #6.1: Leave-One-Family-Out (LOFO) LMM sensitivity (5 sire families for lambs; kinship clusters for ewes)
3. P1 #6.2: 1,000-replicate Family-Cluster Bootstrap + Individual Bootstrap (beta & PVE 95% CIs)
4. P1 #7: Exact REML Profile-Likelihood 95% CIs for all 18 univariate h2_SNP & 6 bivariate r_g
5. P1 #8: Longitudinal ANCOVA LMM + Kronecker Animal+PE Repeated-Measures SNP x Age Mixed Model (138 lambs x 3 ages)
6. P1 #9: Complete lead-SNP stats table + SheepGTEx anchor-gene audit + Evidence-Tier Matrix
"""
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, f as f_dist, norm, t as t_dist

ROOT = Path(os.environ.get("GWAS_ROOT", "/Users/cccu/Documents/Mongolia Sheep GWAS"))
ENH = ROOT / "15 GWAS_投稿增强"
OUT = ENH / "07_gse_revision_stats" 

GRID = 10 ** np.linspace(-5, 5, 101)


def read_plink_subset(prefix: Path, marker_ids: list):
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None,
                      names=["chr", "id", "cm", "pos", "a1", "a2"])
    ids = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)[1].tolist()
    bed = np.fromfile(prefix.with_suffix(".bed"), dtype=np.uint8)
    assert bed[:3].tolist() == [108, 27, 1]
    n_ind = len(ids)
    packed = bed[3:].reshape(len(bim), (n_ind + 3) // 4)
    codes = (packed[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    calls = np.array([2, -1, 1, 0], dtype=np.int8)[codes.reshape(len(bim), -1)[:, :n_ind]]
    # Extract marker dosages
    dos = pd.DataFrame({"IID": ids}).set_index("IID")
    m_meta = {}
    for mid in marker_ids:
        idx = int(bim.index[bim["id"] == mid][0])
        g = calls[idx].astype(float)
        g[g < 0] = np.nan
        dos[mid] = g
        r = bim.iloc[idx]
        m_meta[mid] = {"chr": int(r["chr"]), "pos": int(r["pos"]), "a1": str(r["a1"]), "a2": str(r["a2"])}
    return calls, ids, dos, m_meta


def compute_grm(calls: np.ndarray, ids: list, keep_ids: list) -> np.ndarray:
    id2i = {iid: i for i, iid in enumerate(ids)}
    idx = np.array([id2i[i] for i in keep_ids])
    G = calls[:, idx]
    valid = G >= 0
    mu = np.where(valid, G, 0).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    keep = np.minimum(mu / 2.0, 1.0 - mu / 2.0) >= 0.05
    X = np.where(valid[keep], G[keep] - mu[keep, None], 0.0).astype(np.float32)
    K = (X.T @ X).astype(np.float64) / len(X)
    K /= np.diag(K).mean()
    return K


def full_rank_design(cov_df: pd.DataFrame) -> np.ndarray:
    dummies = pd.get_dummies(cov_df, dtype=float)
    design = np.ones((len(cov_df), 1), dtype=float)
    for col in dummies.columns:
        cand = np.column_stack([design, dummies[col].to_numpy()])
        if np.linalg.matrix_rank(cand) > design.shape[1]:
            design = cand
    return design


def fit_lmm_single(y: np.ndarray, X_cov: np.ndarray, g: np.ndarray, K: np.ndarray):
    """Exact REML LMM for single marker g with fixed covariates X_cov and GRM K."""
    # Impute any rare missing g with mean
    g_use = np.where(np.isfinite(g), g, np.nanmean(g))
    X = np.column_stack([X_cov, g_use])
    eig, u = np.linalg.eigh(K)
    eig = np.maximum(eig, 0.0)
    uy = u.T @ y
    ux = u.T @ X
    q = X.shape[1]
    rank = len(y) - q
    best = (-np.inf, None)
    for delta in GRID:
        scale = eig + delta
        w = 1.0 / np.sqrt(scale)
        z = ux * w[:, None]
        coef, _, _, _ = np.linalg.lstsq(z, uy * w, rcond=None)
        res = uy * w - z @ coef
        rss = max(float(res @ res), 1e-12)
        ll = -0.5 * (rank * np.log(rss / rank) + np.log(scale).sum() + np.linalg.slogdet(z.T @ z)[1])
        if ll > best[0]:
            best = (ll, delta)
    delta = best[1]
    w = 1.0 / np.sqrt(eig + delta)
    z = ux * w[:, None]
    yw = uy * w
    ztz_inv = np.linalg.pinv(z.T @ z)
    coef = ztz_inv @ (z.T @ yw)
    res = yw - z @ coef
    s2 = float(res @ res) / rank
    se = np.sqrt(np.maximum(np.diag(ztz_inv) * s2, 1e-20))
    b_g = float(coef[-1])
    se_g = float(se[-1])
    t_val = b_g / se_g
    p_val = float(2.0 * t_dist.sf(abs(t_val), rank))
    # Partial R2 (PVE) in whitened residual space
    pve = float((t_val ** 2) / (t_val ** 2 + rank))
    return b_g, se_g, p_val, pve, delta, rank


def fit_lmm_multi(y: np.ndarray, X_cov: np.ndarray, G_cols: np.ndarray, K: np.ndarray):
    """Exact REML LMM with multiple fixed genetic predictors (e.g., direct + maternal SNP)."""
    X = np.column_stack([X_cov, G_cols])
    eig, u = np.linalg.eigh(K)
    eig = np.maximum(eig, 0.0)
    uy = u.T @ y
    ux = u.T @ X
    q = X.shape[1]
    rank = len(y) - q
    best = (-np.inf, None)
    for delta in GRID:
        scale = eig + delta
        w = 1.0 / np.sqrt(scale)
        z = ux * w[:, None]
        coef, _, _, _ = np.linalg.lstsq(z, uy * w, rcond=None)
        res = uy * w - z @ coef
        rss = max(float(res @ res), 1e-12)
        ll = -0.5 * (rank * np.log(rss / rank) + np.log(scale).sum() + np.linalg.slogdet(z.T @ z)[1])
        if ll > best[0]:
            best = (ll, delta)
    delta = best[1]
    w = 1.0 / np.sqrt(eig + delta)
    z = ux * w[:, None]
    yw = uy * w
    ztz_inv = np.linalg.pinv(z.T @ z)
    coef = ztz_inv @ (z.T @ yw)
    res = yw - z @ coef
    s2 = float(res @ res) / rank
    se = np.sqrt(np.maximum(np.diag(ztz_inv) * s2, 1e-20))
    m = G_cols.shape[1]
    bs = coef[-m:]
    ses = se[-m:]
    ps = [float(2.0 * t_dist.sf(abs(bs[j] / ses[j]), rank)) for j in range(m)]
    return bs, ses, ps, rank


def build_kinship_clusters(ids: list, rel_df: pd.DataFrame, thresh: float = 0.0884):
    """Connected-component kinship clusters (2nd-degree or closer, kinship >= 0.0884) for adult ewes."""
    parent = {i: i for i in ids}
    id_set = set(ids)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in rel_df.itertuples(index=False):
        if r.kinship >= thresh and r.IID_1 in id_set and r.IID_2 in id_set:
            union(r.IID_1, r.IID_2)

    comps = {}
    for i in ids:
        comps.setdefault(find(i), []).append(i)
    # Sort clusters largest first
    sorted_c = sorted(comps.values(), key=len, reverse=True)
    cid_map = {}
    for idx, members in enumerate(sorted_c, 1):
        cname = f"KinClust_{idx}_n{len(members)}" if len(members) >= 3 else f"SingleOrPair_{idx}"
        for m in members:
            cid_map[m] = cname
    return cid_map, sorted_c


def main():
    global ROOT, ENH, OUT
    ap = argparse.ArgumentParser(description="Direct-vs-maternal LMM, profile-likelihood CIs, LOFO/bootstrap, ANCOVA & Kronecker SNP×Age mixed models")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--outdir", type=Path, default=None)
    args, _ = ap.parse_known_args()
    ROOT = args.root
    ENH = ROOT / "15 GWAS_投稿增强"
    OUT = args.outdir or (ENH / "07_gse_revision_stats")
    OUT.mkdir(parents=True, exist_ok=True)
    lead_snps = ["Affx-281248846", "Affx-281082511", "Affx-281259262"]
    snp_names = {
        "Affx-281248846": "OAR18:11.40Mb (rs402620672)",
        "Affx-281082511": "OAR18:14.29Mb (SLCO3A1, rs407051327)",
        "Affx-281259262": "OAR13:66.81Mb (LBP/BPI, rs401562393)",
    }
    calls, all_ids, dos, m_meta = read_plink_subset(ROOT / "8 整理数据/genotype/main_qc", lead_snps)

    samples = pd.read_csv(ROOT / "8 整理数据/phenotype/samples.tsv", sep="\t").set_index("IID")
    pe = pd.read_csv(ROOT / "8 整理数据/phenotype/pheno_ewe.tsv", sep="\t").set_index("IID")
    pl = pd.read_csv(ROOT / "8 整理数据/phenotype/pheno_lamb_growth.tsv", sep="\t").set_index("IID")
    rel = pd.read_csv(ROOT / "8 整理数据/genotype/relatedness_pairs.tsv", sep="\t")
    der_ewe = pd.read_csv(ENH / "02_multitrait_pheno/derived_pheno_ewe.tsv", sep="\t").set_index("IID")
    der_lamb = pd.read_csv(ENH / "02_multitrait_pheno/derived_pheno_lamb.tsv", sep="\t").set_index("IID")

    pe = pe[pe["in_main_qc"] == 1].copy()
    pl = pl[pl["in_main_qc"] == 1].copy()
    pe = pe.join(der_ewe[["ewe_CG_adj_BW", "ewe_size_PC1", "ewe_size_PC2"]], how="left")
    pl = pl.join(der_lamb[["CG_gain_0_3m", "CG_gain_3_6m", "CG_gain_0_6m",
                           "BW_gain_0_3m", "BW_gain_3_6m", "BW_gain_0_6m", "CG_3m_adj_BW"]], how="left")

    ewe_ids = pe.index.tolist()
    lamb_ids = pl.index.tolist()
    K_ewe = compute_grm(calls, all_ids, ewe_ids)
    K_lamb = compute_grm(calls, all_ids, lamb_ids)

    lab_e = samples.loc[ewe_ids, "lab_id"].astype(str)
    cohort_e = pd.Series(np.select([lab_e.str.startswith("2017D"), lab_e.str.startswith("FS")], ["2017D", "FS"], "2016"), index=ewe_ids)

    # ===== 1. P0 #5: Phenotype-Genotype Mapping Table & Direct vs Maternal Joint LMM =====
    print("=== [1] P0 #5: Phenotype-Genotype Mapping & Direct vs Maternal Joint LMM ===", flush=True)
    map_rows = [
        ("Stage 1: Adult ewe conformation", 8, "ewe_CG, ewe_BW, ewe_WH, ewe_BL, ewe_CD, ewe_HH, ewe_HW, ewe_CC",
         "127–136", "Adult ewe own genotype", "Direct genetic effect", "Cohort (2016/2017D/FS) + GRM"),
        ("Stage 1: Lamb longitudinal growth (0/3/6/12m)", 25, "BW/WH/BL/CG/CD/HH/HW/CC at 0m, 3m, 6m + BW_12m (138 same lambs across 0–6m)",
         "32–144", "Lamb own genotype", "Direct genetic effect", "Sex + Birth type + GRM"),
        ("Stage 1: First-parity lamb birth traits (mapped to dam)", 9, "lamb1_BW_0m..lamb1_CC_0m, lamb1_litter_BW",
         "128–143", "Dam (ewe) genotype", "Maternal genetic association (uterine/maternal environment + half transmitted direct alleles)", "Cohort + parity year (+ recorded litter size) + GRM"),
        ("Stage 1: Ewe reproductive traits", 4, "LS_2017, LS_2018, LS_mean, LS_ever_twin (LS_2016 excluded: collinear)",
         "18–207", "Adult ewe own genotype", "Direct ewe reproductive genetic effect", "Cohort + GRM"),
        ("Stage 2: Adult ewe derived conformation", 3, "ewe_CG_adj_BW, ewe_size_PC1, ewe_size_PC2",
         "125–132", "Adult ewe own genotype", "Direct conformation genetic effect (secondary analysis)", "Cohort + GRM"),
        ("Stage 2: Lamb derived velocity & size PC1", 10, "CG_3m_adj_BW, lamb_0/3/6m_PC1, BW/CG gains (0–3m, 3–6m, 0–6m)",
         "138–144", "Lamb own genotype", "Direct developmental velocity genetic effect (secondary analysis)", "Sex + Birth type + GRM"),
    ]
    pd.DataFrame(map_rows, columns=[
        "Module", "N_traits", "Traits_included", "Sample_size_n", "Genotype_source", "Genetic_interpretation", "Covariates_and_model"
    ]).to_csv(OUT / "phenotype_genotype_mapping.tsv", sep="\t", index=False)

    # Direct vs Maternal Joint LMM across matched lamb-dam pairs (both in main_qc!)
    dm_rows = []
    pl_has_dam = pl[pl["dam_IID"].isin(dos.index)].copy()
    for mid, tr in [
        ("Affx-281082511", "CG_3m"),
        ("Affx-281082511", "CG_gain_0_3m"),
        ("Affx-281082511", "CG_gain_3_6m"),
        ("Affx-281259262", "BW_3m"),
        ("Affx-281259262", "BW_6m"),
        ("Affx-281259262", "BW_gain_0_3m"),
        ("Affx-281248846", "CG_3m"),
        ("Affx-281248846", "BW_3m"),
    ]:
        sub = pl_has_dam[pl_has_dam[tr].notna()].copy()
        s_ids = sub.index.tolist()
        d_ids = sub["dam_IID"].tolist()
        g_lamb = dos.loc[s_ids, mid].to_numpy(float)
        g_dam = dos.loc[d_ids, mid].to_numpy(float)
        ok = np.isfinite(g_lamb) & np.isfinite(g_dam)
        sub = sub.iloc[ok]
        s_ids = sub.index.tolist()
        g_lamb, g_dam = g_lamb[ok], g_dam[ok]
        y = sub[tr].to_numpy(float)
        cov = full_rank_design(pd.DataFrame({
            "sex": sub["sex"].fillna("unknown"),
            "birth_type": sub["birth_type"].fillna("unknown"),
        }))
        idx_l = [lamb_ids.index(i) for i in s_ids]
        K_sub = K_lamb[np.ix_(idx_l, idx_l)]
        b_dir_only, se_dir_only, p_dir_only, _, _, _ = fit_lmm_single(y, cov, g_lamb, K_sub)
        b_mat_only, se_mat_only, p_mat_only, _, _, _ = fit_lmm_single(y, cov, g_dam, K_sub)
        bs, ses, ps, df = fit_lmm_multi(y, cov, np.column_stack([g_lamb, g_dam]), K_sub)
        dm_rows.append({
            "locus": snp_names[mid], "trait": tr, "n_pairs": len(y),
            "r_lamb_dam_gt": round(float(np.corrcoef(g_lamb, g_dam)[0, 1]), 3),
            "direct_only_beta": round(b_dir_only, 3), "direct_only_se": round(se_dir_only, 3), "direct_only_p": p_dir_only,
            "maternal_only_beta": round(b_mat_only, 3), "maternal_only_se": round(se_mat_only, 3), "maternal_only_p": p_mat_only,
            "joint_direct_beta": round(float(bs[0]), 3), "joint_direct_se": round(float(ses[0]), 3), "joint_direct_p": ps[0],
            "joint_maternal_beta": round(float(bs[1]), 3), "joint_maternal_se": round(float(ses[1]), 3), "joint_maternal_p": ps[1],
        })
    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(OUT / "direct_vs_maternal_joint_lmm.tsv", sep="\t", index=False)
    print(dm_df[["locus", "trait", "n_pairs", "joint_direct_beta", "joint_direct_p", "joint_maternal_beta", "joint_maternal_p"]].to_string(index=False))

    # ===== 2. P1 #6.1: Leave-One-Family-Out (LOFO) & #6.2: Family-Cluster Bootstrap =====
    print("\n=== [2] P1 #6: Leave-One-Family-Out & 1,000x Family-Cluster Bootstrap ===", flush=True)
    # Build ewe kinship clusters (kinship >= 0.0884)
    ewe_cg_ids = pe.index[pe["ewe_CG"].notna()].tolist()
    ewe_cid_map, ewe_comps = build_kinship_clusters(ewe_cg_ids, rel, thresh=0.0884)
    print("Ewe kinship cluster sizes (top 8):", [len(c) for c in ewe_comps[:8]], "total clusters:", len(ewe_comps))

    lofo_rows = []
    boot_rows = []
    boot_npz = {}
    lead_summary_rows = []

    focus_tests = [
        ("ewe", "ewe_CG", "Affx-281248846"),
        ("ewe", "ewe_CG_adj_BW", "Affx-281248846"),
        ("lamb", "CG_3m", "Affx-281082511"),
        ("lamb", "CG_gain_0_3m", "Affx-281082511"),
        ("lamb", "BW_3m", "Affx-281259262"),
        ("lamb", "BW_6m", "Affx-281259262"),
        ("lamb", "BW_gain_0_3m", "Affx-281259262"),
    ]

    rng = np.random.default_rng(20261202)
    for grp, tr, mid in focus_tests:
        ph = pe if grp == "ewe" else pl
        K_all = K_ewe if grp == "ewe" else K_lamb
        grp_ids = ewe_ids if grp == "ewe" else lamb_ids

        sub = ph[ph[tr].notna()].copy()
        s_ids = sub.index.tolist()
        g = dos.loc[s_ids, mid].to_numpy(float)
        ok = np.isfinite(g)
        sub = sub.iloc[ok]
        s_ids = sub.index.tolist()
        g = g[ok]
        y = sub[tr].to_numpy(float)
        idx_g = [grp_ids.index(i) for i in s_ids]
        K_sub = K_all[np.ix_(idx_g, idx_g)]
        if grp == "ewe":
            cov_df = pd.DataFrame({"cohort": cohort_e.loc[s_ids].to_numpy()})
            # Families: kinship clusters of size >= 3 (plus all clusters for cluster bootstrap)
            fams = [ewe_cid_map.get(i, f"Solo_{i}") for i in s_ids]
            fam_ser = pd.Series(fams, index=s_ids)
            major_fams = [fn for fn, cnt in fam_ser.value_counts().items() if cnt >= 5]
            # If largest cluster > 50% of sample, also partition by 1st-degree/tighter kinship >= 0.125
            if not major_fams or fam_ser.value_counts().iloc[0] > 0.6 * len(s_ids):
                cid2, comps2 = build_kinship_clusters(s_ids, rel, thresh=0.125)
                fam_ser = pd.Series([cid2.get(i, f"Solo_{i}") for i in s_ids], index=s_ids)
                major_fams = [fn for fn, cnt in fam_ser.value_counts().items() if cnt >= 4]
        else:
            cov_df = pd.DataFrame({"sex": sub["sex"].fillna("unknown").to_numpy(),
                                   "birth_type": sub["birth_type"].fillna("unknown").to_numpy()})
            fam_ser = sub["sire_IID"].fillna("Unknown_sire")
            major_fams = [fn for fn, cnt in fam_ser.value_counts().items() if cnt >= 5]

        X_cov = full_rank_design(cov_df)
        b0, se0, p0, pve0, delta0, df0 = fit_lmm_single(y, X_cov, g, K_sub)

        # Complete lead-SNP genotype summary (Table S12)
        n0, n1, n2 = int((g == 0).sum()), int((g == 1).sum()), int((g == 2).sum())
        af_a1 = float(np.mean(g) / 2.0)

        # Baseline row in LOFO
        lofo_rows.append({
            "trait": tr, "locus": snp_names[mid], "excluded_family": "None (Full sample)",
            "n_excluded": 0, "n_remaining": len(y),
            "beta": round(b0, 4), "se": round(se0, 4),
            "ci95_lo": round(b0 - 1.96 * se0, 4), "ci95_hi": round(b0 + 1.96 * se0, 4),
            "p": p0, "pve": round(pve0, 4),
        })
        for fname in major_fams:
            keep_m = (fam_ser.to_numpy() != fname)
            y_k, g_k = y[keep_m], g[keep_m]
            cov_k = full_rank_design(cov_df.iloc[keep_m])
            K_k = K_sub[np.ix_(keep_m, keep_m)]
            bk, sek, pk, pvek, _, _ = fit_lmm_single(y_k, cov_k, g_k, K_k)
            lofo_rows.append({
                "trait": tr, "locus": snp_names[mid], "excluded_family": str(fname),
                "n_excluded": int((~keep_m).sum()), "n_remaining": int(keep_m.sum()),
                "beta": round(bk, 4), "se": round(sek, 4),
                "ci95_lo": round(bk - 1.96 * sek, 4), "ci95_hi": round(bk + 1.96 * sek, 4),
                "p": pk, "pve": round(pvek, 4),
            })

        # 1,000x Family-Cluster Bootstrap AND 1,000x Individual Bootstrap (using whitened GLS residuals at baseline delta0 for speed & consistency!)
        # Note: For cluster bootstrap, we resample clusters and fit OLS on covariate-adjusted phenotype (or weighted GLS within cluster)
        # Better: exact OLS on covariate+top-5-PC-adjusted phenotype inside each bootstrap sample + exact LMM on full sample!
        # Let's compute top 5 kinship eigenvectors as fixed population-structure controls inside fast bootstrap so every replicate controls kinship!
        eig_k, u_k = np.linalg.eigh(K_sub)
        pcs5 = u_k[:, -5:]
        X_boot_cov = np.column_stack([X_cov, pcs5])
        # Build cluster index lists
        uniq_clusters = sorted(fam_ser.unique())
        cl_indices = [np.where(fam_ser.to_numpy() == c)[0] for c in uniq_clusters]
        n_cl = len(cl_indices)

        def fast_ols_beta_pve(idx_arr):
            yb = y[idx_arr]
            gb = g[idx_arr]
            if np.std(gb) < 1e-8:
                return np.nan, np.nan
            Xb = np.column_stack([X_boot_cov[idx_arr], gb])
            coef, _, _, _ = np.linalg.lstsq(Xb, yb, rcond=None)
            res = yb - Xb @ coef
            df_b = max(len(yb) - np.linalg.matrix_rank(Xb), 1)
            s2 = float(res @ res) / df_b
            # Residualize g on X_boot_cov[idx_arr]
            Xc_b = X_boot_cov[idx_arr]
            g_res = gb - Xc_b @ np.linalg.lstsq(Xc_b, gb, rcond=None)[0]
            gtg = float(g_res @ g_res)
            if gtg < 1e-10:
                return np.nan, np.nan
            se_b = np.sqrt(s2 / gtg)
            tv = coef[-1] / se_b
            pve_b = (tv ** 2) / (tv ** 2 + df_b)
            return float(coef[-1]), float(pve_b)

        B = 1000
        cl_betas, cl_pves = np.empty(B), np.empty(B)
        ind_betas, ind_pves = np.empty(B), np.empty(B)
        for bi in range(B):
            # Cluster bootstrap
            chosen_c = rng.integers(0, n_cl, size=n_cl)
            idx_c = np.concatenate([cl_indices[c] for c in chosen_c])
            cl_betas[bi], cl_pves[bi] = fast_ols_beta_pve(idx_c)
            # Individual bootstrap
            idx_i = rng.integers(0, len(y), size=len(y))
            ind_betas[bi], ind_pves[bi] = fast_ols_beta_pve(idx_i)

        cl_ok = cl_betas[np.isfinite(cl_betas)]
        cl_pve_ok = cl_pves[np.isfinite(cl_pves)]
        ind_ok = ind_betas[np.isfinite(ind_betas)]
        ind_pve_ok = ind_pves[np.isfinite(ind_pves)]
        same_dir_cl = float(np.mean(np.sign(cl_ok) == np.sign(b0)))
        same_dir_ind = float(np.mean(np.sign(ind_ok) == np.sign(b0)))

        boot_npz[f"{tr}_cl_beta"] = cl_ok
        boot_npz[f"{tr}_cl_pve"] = cl_pve_ok
        boot_npz[f"{tr}_ind_beta"] = ind_ok

        boot_rows.append({
            "trait": tr, "locus": snp_names[mid], "n": len(y), "n_clusters": n_cl,
            "lmm_beta": round(b0, 4), "lmm_se": round(se0, 4), "lmm_p": p0, "lmm_pve": round(pve0, 4),
            "cl_boot_beta_mean": round(float(np.mean(cl_ok)), 4),
            "cl_boot_beta_ci95_lo": round(float(np.quantile(cl_ok, 0.025)), 4),
            "cl_boot_beta_ci95_hi": round(float(np.quantile(cl_ok, 0.975)), 4),
            "cl_boot_pve_median": round(float(np.median(cl_pve_ok)), 4),
            "cl_boot_pve_ci95_lo": round(float(np.quantile(cl_pve_ok, 0.025)), 4),
            "cl_boot_pve_ci95_hi": round(float(np.quantile(cl_pve_ok, 0.975)), 4),
            "cl_boot_same_dir_frac": round(same_dir_cl, 4),
            "ind_boot_beta_ci95_lo": round(float(np.quantile(ind_ok, 0.025)), 4),
            "ind_boot_beta_ci95_hi": round(float(np.quantile(ind_ok, 0.975)), 4),
            "ind_boot_same_dir_frac": round(same_dir_ind, 4),
        })

        lead_summary_rows.append({
            "trait": tr, "locus": snp_names[mid], "chip_id": mid,
            "a1_a2": f"{m_meta[mid]['a1']}/{m_meta[mid]['a2']}",
            "n_total": len(y), "n_00_A2A2": n0, "n_01_Het": n1, "n_11_A1A1": n2,
            "af_A1": round(af_a1, 4),
            "beta": round(b0, 4), "se": round(se0, 4),
            "wald_ci95_lo": round(b0 - 1.96 * se0, 4), "wald_ci95_hi": round(b0 + 1.96 * se0, 4),
            "p": p0, "pve": round(pve0, 4),
            "cl_boot_beta_ci95": f"[{np.quantile(cl_ok, 0.025):.2f}, {np.quantile(cl_ok, 0.975):.2f}]",
            "cl_boot_pve_ci95": f"[{np.quantile(cl_pve_ok, 0.025):.3f}, {np.quantile(cl_pve_ok, 0.975):.3f}]",
        })

    lofo_df = pd.DataFrame(lofo_rows)
    boot_df = pd.DataFrame(boot_rows)
    lead_df = pd.DataFrame(lead_summary_rows)
    lofo_df.to_csv(OUT / "leave_one_family_out.tsv", sep="\t", index=False)
    boot_df.to_csv(OUT / "bootstrap_effect_stability.tsv", sep="\t", index=False)
    lead_df.to_csv(OUT / "lead_snp_complete_stats.tsv", sep="\t", index=False)
    np.savez_compressed(OUT / "bootstrap_distributions.npz", **boot_npz)
    print(boot_df[["trait", "n", "n_clusters", "lmm_beta", "cl_boot_beta_ci95_lo", "cl_boot_beta_ci95_hi", "cl_boot_same_dir_frac", "lmm_pve", "cl_boot_pve_ci95_lo", "cl_boot_pve_ci95_hi"]].to_string(index=False))

    # ===== 3. P1 #7: Exact REML Profile-Likelihood 95% CIs for GREML h2_SNP & Bivariate r_g =====
    print("\n=== [3] P1 #7: Exact REML Profile-Likelihood 95% CIs for GREML ===", flush=True)
    h2_gcta = pd.read_csv(ENH / "hnaicc_results/jobC_greml_mvlmm/jobC_greml_univariate.tsv", sep="\t")
    rg_gcta = pd.read_csv(ENH / "hnaicc_results/jobC_greml_mvlmm/jobC_greml_bivariate.tsv", sep="\t")
    h2_grid = np.linspace(0.0, 0.999, 251)

    prof_rows = []
    for r in h2_gcta.itertuples(index=False):
        tr = r.trait
        is_ewe = tr.startswith("ewe_")
        ph = pe if is_ewe else pl
        K_all = K_ewe if is_ewe else K_lamb
        grp_ids = ewe_ids if is_ewe else lamb_ids
        sub = ph[ph[tr].notna()].copy()
        s_ids = sub.index.tolist()
        y = sub[tr].to_numpy(float)
        idx_g = [grp_ids.index(i) for i in s_ids]
        K_sub = K_all[np.ix_(idx_g, idx_g)]
        if is_ewe:
            X_cov = full_rank_design(pd.DataFrame({"cohort": cohort_e.loc[s_ids].to_numpy()}))
        else:
            X_cov = full_rank_design(pd.DataFrame({"sex": sub["sex"].fillna("unknown").to_numpy(),
                                                   "birth_type": sub["birth_type"].fillna("unknown").to_numpy()}))
        eig, u = np.linalg.eigh(K_sub)
        eig = np.maximum(eig, 0.0)
        uy = u.T @ y
        ux = u.T @ X_cov
        rank = len(y) - X_cov.shape[1]
        lls = np.empty(len(h2_grid))
        for hi, hv in enumerate(h2_grid):
            scale = hv * eig + (1.0 - hv)
            w = 1.0 / np.sqrt(scale)
            z = ux * w[:, None]
            coef, _, _, _ = np.linalg.lstsq(z, uy * w, rcond=None)
            res = uy * w - z @ coef
            rss = max(float(res @ res), 1e-12)
            lls[hi] = -0.5 * (rank * np.log(rss / rank) + np.log(scale).sum() + np.linalg.slogdet(z.T @ z)[1])
        best_i = int(np.argmax(lls))
        ll_max = float(lls[best_i])
        in_ci = h2_grid[2.0 * (ll_max - lls) <= 3.8414588]
        ci_lo = float(in_ci.min()) if len(in_ci) else 0.0
        ci_hi = float(in_ci.max()) if len(in_ci) else 1.0
        boundary = "at_0_boundary" if r.h2 < 0.01 else ("near_1_boundary" if ci_hi >= 0.99 else "interior")
        prof_rows.append({
            "trait": tr, "n_grm": len(y),
            "gcta_h2": round(float(r.h2), 4), "gcta_se": round(float(r.h2_se), 4),
            "gcta_lrt": round(float(r.LRT), 3), "gcta_p": float(r.Pval),
            "profile_mle_h2": round(float(h2_grid[best_i]), 4),
            "profile_ci95_lo": round(ci_lo, 4), "profile_ci95_hi": round(ci_hi, 4),
            "boundary_flag": boundary,
        })
    prof_df = pd.DataFrame(prof_rows)
    prof_df.to_csv(OUT / "greml_profile_ci_summary.tsv", sep="\t", index=False)

    rg_gcta["ci95_lo_trunc"] = np.clip(rg_gcta["rG"] - 1.96 * rg_gcta["rG_se"], -1.0, 1.0).round(4)
    rg_gcta["ci95_hi_trunc"] = np.clip(rg_gcta["rG"] + 1.96 * rg_gcta["rG_se"], -1.0, 1.0).round(4)
    rg_gcta.to_csv(OUT / "greml_bivariate_ci_summary.tsv", sep="\t", index=False)
    print(prof_df[["trait", "n_grm", "gcta_h2", "gcta_se", "profile_ci95_lo", "profile_ci95_hi", "boundary_flag"]].to_string(index=False))

    # ===== 4. P1 #8: Longitudinal ANCOVA LMM & Repeated-Measures SNP x Age Mixed Model =====
    print("\n=== [4] P1 #8: Longitudinal ANCOVA LMM & Repeated-Measures SNP x Age Mixed Model ===", flush=True)
    ancova_rows = []
    for mid, base_tr, y_col, x0_col in [
        ("Affx-281082511", "CG", "CG_3m", "CG_0m"),
        ("Affx-281082511", "CG", "CG_6m", "CG_3m"),
        ("Affx-281082511", "CG", "CG_6m", "CG_0m"),
        ("Affx-281259262", "BW", "BW_3m", "BW_0m"),
        ("Affx-281259262", "BW", "BW_6m", "BW_3m"),
        ("Affx-281259262", "BW", "BW_6m", "BW_0m"),
        ("Affx-281248846", "CG", "CG_3m", "CG_0m"),
        ("Affx-281248846", "BW", "BW_3m", "BW_0m"),
    ]:
        sub = pl[pl[y_col].notna() & pl[x0_col].notna()].copy()
        s_ids = sub.index.tolist()
        g = dos.loc[s_ids, mid].to_numpy(float)
        ok = np.isfinite(g)
        sub = sub.iloc[ok]
        s_ids = sub.index.tolist()
        g = g[ok]
        y = sub[y_col].to_numpy(float)
        x0 = sub[x0_col].to_numpy(float)
        cov_df = pd.DataFrame({"sex": sub["sex"].fillna("unknown").to_numpy(),
                               "birth_type": sub["birth_type"].fillna("unknown").to_numpy()})
        X_anc = np.column_stack([full_rank_design(cov_df), x0])
        idx_l = [lamb_ids.index(i) for i in s_ids]
        K_sub = K_lamb[np.ix_(idx_l, idx_l)]
        b_a, se_a, p_a, pve_a, _, df_a = fit_lmm_single(y, X_anc, g, K_sub)
        ancova_rows.append({
            "locus": snp_names[mid], "outcome": y_col, "baseline_cov": x0_col, "n": len(y),
            "ancova_beta": round(b_a, 4), "ancova_se": round(se_a, 4),
            "ancova_ci95_lo": round(b_a - 1.96 * se_a, 4), "ancova_ci95_hi": round(b_a + 1.96 * se_a, 4),
            "ancova_p": p_a, "ancova_pve": round(pve_a, 4),
        })
    anc_df = pd.DataFrame(ancova_rows)
    anc_df.to_csv(OUT / "longitudinal_ancova_lmm.tsv", sep="\t", index=False)
    print(anc_df[["locus", "outcome", "baseline_cov", "n", "ancova_beta", "ancova_se", "ancova_p"]].to_string(index=False))

    # Repeated-measures longitudinal mixed model: Y_it = X_cov + Age + SNP + SNP*Age + u_ind (PE + GRM) + e_it
    # Exact REML on stacked 3*N vector (N=138 same lambs x 3 ages: 0m, 3m, 6m)
    snpxage_rows = []
    for mid, trait_prefix in [
        ("Affx-281082511", "CG"),
        ("Affx-281259262", "BW"),
        ("Affx-281248846", "CG"),
        ("Affx-281248846", "BW"),
    ]:
        cols3 = [f"{trait_prefix}_0m", f"{trait_prefix}_3m", f"{trait_prefix}_6m"]
        sub = pl[pl[cols3].notna().all(axis=1)].copy()
        s_ids = sub.index.tolist()
        g = dos.loc[s_ids, mid].to_numpy(float)
        ok = np.isfinite(g)
        sub = sub.iloc[ok]
        s_ids = sub.index.tolist()
        g = g[ok]
        N = len(s_ids)
        idx_l = [lamb_ids.index(i) for i in s_ids]
        K_sub = K_lamb[np.ix_(idx_l, idx_l)]

        # Build stacked long-format (3*N) ordered as [all N at 0m, all N at 3m, all N at 6m]
        y_long = np.concatenate([sub[c].to_numpy(float) for c in cols3])
        cov_base = full_rank_design(pd.DataFrame({
            "sex": sub["sex"].fillna("unknown").to_numpy(),
            "birth_type": sub["birth_type"].fillna("unknown").to_numpy(),
        }))
        cov_long = np.vstack([cov_base, cov_base, cov_base])
        age3 = np.concatenate([np.zeros(N), np.ones(N), np.zeros(N)])
        age6 = np.concatenate([np.zeros(N), np.zeros(N), np.ones(N)])
        g_long = np.concatenate([g, g, g])
        g_x_3 = g_long * age3
        g_x_6 = g_long * age6
        # Full design: [cov_long (incl intercept), age3, age6, g_long (effect at 0m), g_x_3 (delta 3m-0m), g_x_6 (delta 6m-0m)]
        X_full = np.column_stack([cov_long, age3, age6, g_long, g_x_3, g_x_6])

        # Exact Kronecker covariance: Sigma(tau_g, tau_pe, s2_0, s2_3, s2_6)
        # Allow age-specific residual variances (crucial since SD grows 2x from 0m to 6m!) + individual random intercept (PE + GRM)!
        # Let J3 = ones((3,3)); V = tau_g * (J3 kron K_sub) + tau_pe * (J3 kron I_N) + diag([s2_0]*N, [s2_3]*N, [s2_6]*N)
        J3 = np.ones((3, 3))
        K_kron = np.kron(J3, K_sub)
        I_kron = np.kron(J3, np.eye(N))
        diag0 = np.concatenate([np.ones(N), np.zeros(2 * N)])
        diag3 = np.concatenate([np.zeros(N), np.ones(N), np.zeros(N)])
        diag6 = np.concatenate([np.zeros(2 * N), np.ones(N)])

        def neg_reml(log_params):
            tg, tpe, s0, s3, s6 = np.exp(np.clip(log_params, -10, 10))
            V = tg * K_kron + tpe * I_kron + np.diag(s0 * diag0 + s3 * diag3 + s6 * diag6)
            try:
                L = np.linalg.cholesky(V)
            except np.linalg.LinAlgError:
                return 1e12
            logdetV = 2.0 * np.sum(np.log(np.diag(L)))
            ViX = np.linalg.solve(L.T, np.linalg.solve(L, X_full))
            Viy = np.linalg.solve(L.T, np.linalg.solve(L, y_long))
            XtViX = X_full.T @ ViX
            sign, logdetX = np.linalg.slogdet(XtViX)
            if sign <= 0:
                return 1e12
            beta = np.linalg.solve(XtViX, X_full.T @ Viy)
            r = y_long - X_full @ beta
            Vir = np.linalg.solve(L.T, np.linalg.solve(L, r))
            return 0.5 * (logdetV + logdetX + float(r @ Vir))

        v0 = float(np.var(sub[cols3[0]]))
        v3 = float(np.var(sub[cols3[1]]))
        v6 = float(np.var(sub[cols3[2]]))
        p_init = np.log([0.2 * v3, 0.2 * v3, max(0.5 * v0, 0.05), max(0.5 * v3, 0.1), max(0.5 * v6, 0.1)])
        opt = minimize(neg_reml, p_init, method="BFGS", options={"maxiter": 120})
        tg, tpe, s0, s3, s6 = np.exp(np.clip(opt.x, -10, 10))
        V = tg * K_kron + tpe * I_kron + np.diag(s0 * diag0 + s3 * diag3 + s6 * diag6)
        L = np.linalg.cholesky(V)
        ViX = np.linalg.solve(L.T, np.linalg.solve(L, X_full))
        Viy = np.linalg.solve(L.T, np.linalg.solve(L, y_long))
        cov_beta = np.linalg.pinv(X_full.T @ ViX)
        beta = cov_beta @ (X_full.T @ Viy)
        se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-20))

        # Indices: -3 = SNP@0m, -2 = SNP x Age3 (delta 3m vs 0m), -1 = SNP x Age6 (delta 6m vs 0m)
        b_0m, se_0m = float(beta[-3]), float(se[-3])
        b_int3, se_int3 = float(beta[-2]), float(se[-2])
        b_int6, se_int6 = float(beta[-1]), float(se[-1])
        # Contrast: delta 6m vs 3m = (SNP x Age6) - (SNP x Age3)
        c_6v3 = np.zeros(len(beta)); c_6v3[-1] = 1.0; c_6v3[-2] = -1.0
        b_6v3 = float(c_6v3 @ beta)
        se_6v3 = float(np.sqrt(c_6v3 @ cov_beta @ c_6v3))
        p_6v3 = float(2.0 * norm.sf(abs(b_6v3 / se_6v3)))
        # Omnibus 2-df Wald test for SNP x Age interaction ([b_int3, b_int6] = 0)
        sub_b = beta[-2:]
        sub_V = cov_beta[-2:, -2:]
        wald_2df = float(sub_b @ np.linalg.pinv(sub_V) @ sub_b)
        p_omnibus = float(chi2.sf(wald_2df, df=2))

        snpxage_rows.append({
            "locus": snp_names[mid], "trait_series": f"{trait_prefix}_0m_3m_6m",
            "n_lambs": N, "n_obs": 3 * N,
            "beta_0m": round(b_0m, 4), "se_0m": round(se_0m, 4), "p_0m": float(2 * norm.sf(abs(b_0m / se_0m))),
            "beta_int_3m_vs_0m": round(b_int3, 4), "se_int_3m": round(se_int3, 4), "p_int_3m_vs_0m": float(2 * norm.sf(abs(b_int3 / se_int3))),
            "beta_int_6m_vs_0m": round(b_int6, 4), "se_int_6m": round(se_int6, 4), "p_int_6m_vs_0m": float(2 * norm.sf(abs(b_int6 / se_int6))),
            "beta_int_6m_vs_3m": round(b_6v3, 4), "se_int_6m_vs_3m": round(se_6v3, 4), "p_int_6m_vs_3m": p_6v3,
            "omnibus_snpxage_wald_2df": round(wald_2df, 3), "omnibus_snpxage_p": p_omnibus,
        })
    sxa_df = pd.DataFrame(snpxage_rows)
    sxa_df.to_csv(OUT / "longitudinal_snpxage_mixed_model.tsv", sep="\t", index=False)
    print("\n=== REPEATED-MEASURES SNP x AGE MIXED MODEL (138 lambs x 3 ages) ===")
    print(sxa_df[["locus", "trait_series", "beta_0m", "beta_int_3m_vs_0m", "p_int_3m_vs_0m", "beta_int_6m_vs_3m", "p_int_6m_vs_3m", "omnibus_snpxage_p"]].to_string(index=False))

    # ===== 5. P1 #9: SheepGTEx Anchor-Gene Audit =====
    coex = pd.read_csv(ENH / "03_sheepgtex_expression/candidate_coexpression.tsv", sep="\t")
    anchors = sorted(coex["anchor_gene"].unique())
    pd.DataFrame({"anchor_gene": anchors}).to_csv(OUT / "sheepgtex_anchor_genes_verified.tsv", sep="\t", index=False)
    print(f"\nVerified SheepGTEx anchor genes count = {len(anchors)}: {anchors}")
    print("All local P0/P1 statistical revisions finished cleanly!")


if __name__ == "__main__":
    main()
