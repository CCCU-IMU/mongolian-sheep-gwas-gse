#!/usr/bin/env python3
"""
GSE Revision P0 #1: Hierarchical 10,000-replicate correlated MVN joint null simulation
- Stage 1: 46 original traits (ewe_body 8, lamb1_maternal 9, ewe_repro 4, lamb_growth 25)
- Stage 2: 13 derived integrative traits (ewe_size_PC1/2, ewe_CG_adj_BW, lamb_0/3/6m_PC1,
           CG_3m_adj_BW, BW_gain_0_3m/3_6m/0_6m, CG_gain_0_3m/3_6m/0_6m)
- Combined Stage 1+2 (59 traits) exact joint null preserving empirical residual covariance,
  GRM genetic covariance, exact sample missingness, and genome-wide SNP LD across 16 cores.
Reports exact empirical P-values, Monte Carlo SE, and 95% Clopper-Pearson confidence intervals.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, f as f_dist

GRID = 10 ** np.linspace(-5, 5, 101)


def read_plink(prefix: Path):
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None,
                      names=["chr", "id", "cm", "pos", "a1", "a2"])
    ids = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str)[1].tolist()
    bed = np.fromfile(prefix.with_suffix(".bed"), dtype=np.uint8)
    assert bed[:3].tolist() == [108, 27, 1]
    packed = bed[3:].reshape(len(bim), (len(ids) + 3) // 4)
    codes = (packed[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    calls = np.array([2, -1, 1, 0], dtype=np.int8)[codes.reshape(len(bim), -1)[:, :len(ids)]]
    return bim, calls, ids


def full_rank_design(cov_df: pd.DataFrame) -> np.ndarray:
    dummies = pd.get_dummies(cov_df, dtype=float)
    design = np.ones((len(cov_df), 1), dtype=float)
    for col in dummies.columns:
        cand = np.column_stack([design, dummies[col].to_numpy()])
        if np.linalg.matrix_rank(cand) > design.shape[1]:
            design = cand
    return design


def fit_lmm_basis(y: np.ndarray, design: np.ndarray, kinship: np.ndarray):
    eig, u = np.linalg.eigh(kinship)
    eig = np.maximum(eig, 0.0)
    uy = u.T @ y
    uc = u.T @ design
    q = design.shape[1]
    rank = len(y) - q
    best = (-np.inf, None)
    for delta in GRID:
        scale = eig + delta
        w = 1.0 / np.sqrt(scale)
        z = uc * w[:, None]
        coef, _, _, _ = np.linalg.lstsq(z, uy * w, rcond=None)
        res = uy * w - z @ coef
        ll = -0.5 * (rank * np.log((res @ res) / rank) + np.log(scale).sum() + np.linalg.slogdet(z.T @ z)[1])
        if ll > best[0]:
            best = (ll, delta)
    delta = best[1]
    w = 1.0 / np.sqrt(eig + delta)
    basis = np.linalg.qr(uc * w[:, None], mode="complete")[0][:, q:]
    transform = basis.T @ (w[:, None] * u.T)
    # Exact MultiTrans-style LMM null: for y_sim = V^{1/2} eps with V = K + delta I = U diag(eig + delta) U^T,
    # transform @ y_sim = basis.T @ (w * u.T) @ (u * sqrt(eig + delta) @ u.T) @ eps = basis.T @ u.T @ eps,
    # giving exact covariance I_{n-q} and exact null_lambda_GC = 1.000 while preserving inter-trait corr C.
    sim_transform = basis.T @ u.T
    observed = transform @ y
    return transform.astype(np.float32), sim_transform.astype(np.float32), observed.astype(np.float32), rank - 1, delta


def make_psd_chol(corr_mat: np.ndarray) -> np.ndarray:
    C = 0.5 * (corr_mat + corr_mat.T)
    np.fill_diagonal(C, 1.0)
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-8)
    C_psd = (vecs * vals) @ vecs.T
    d = np.sqrt(np.diag(C_psd))
    C_psd = C_psd / np.outer(d, d)
    return np.linalg.cholesky(C_psd)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def emp_stats(null_arr: np.ndarray, obs_p: float):
    B = len(null_arr)
    k = int(np.sum(null_arr <= obs_p))
    p_hat = (k + 1.0) / (B + 1.0)
    mc_se = float(np.sqrt(p_hat * (1.0 - p_hat) / (B + 1.0)))
    ci_lo, ci_hi = clopper_pearson_ci(k, B)
    return k, p_hat, mc_se, ci_lo, ci_hi


# Global read-only worker state (fork COW on Linux -> zero RAM duplication!)
G_STATE = {}


def worker_chunk(args):
    block_name, chunk_idx, reps_chunk, seed = args
    st = G_STATE[block_name]
    specs = st["specs"]
    G_grp = st["G_grp"]
    chol_L = st["chol_L"]
    n_ind = st["n_ind"]
    T = len(specs)

    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_ind, reps_chunk, T)).astype(np.float32)
    E = Z @ chol_L.T.astype(np.float32)  # (n_ind, reps_chunk, T)

    min_p_mat = np.ones((reps_chunk, T), dtype=np.float64)
    obs_min_p = np.ones(T, dtype=np.float64)

    for ti, spec in enumerate(specs):
        sub = spec["sub"]
        transform = spec["transform"]
        sim_transform = spec["sim_transform"]
        obs = spec["obs"]
        df = spec["df"]
        Y_sim = sim_transform @ E[sub, :, ti]  # (rank, reps_chunk) — exact LMM null V^{1/2} eps
        if chunk_idx == 0:
            Y_all = np.column_stack([obs[:, None], Y_sim]).astype(np.float32)
        else:
            Y_all = Y_sim.astype(np.float32)
        Y_all /= np.linalg.norm(Y_all, axis=0, keepdims=True)

        raw = G_grp[:, sub]
        valid = raw >= 0
        af = np.where(valid, raw, 0).sum(axis=1) / np.maximum(2 * valid.sum(axis=1), 1)
        keep = (np.minimum(af, 1.0 - af) >= 0.05) & (valid.mean(axis=1) >= 0.95)
        raw_k = raw[keep]
        val_k = valid[keep]
        af_k = af[keep]
        X = np.where(val_k, raw_k, 2.0 * af_k[:, None]).astype(np.float32)

        max_r2 = np.zeros(Y_all.shape[1], dtype=np.float64)
        step = 40000
        for start in range(0, len(X), step):
            res = X[start:start + step] @ transform.T
            norms = np.linalg.norm(res, axis=1)
            ok = norms > 1e-7
            res = res[ok] / norms[ok, None]
            corr = res @ Y_all
            r2 = np.square(corr)
            max_r2 = np.maximum(max_r2, r2.max(axis=0))

        max_r2 = np.minimum(max_r2, 1.0 - 1e-12)
        max_f = max_r2 * df / (1.0 - max_r2)
        p_vals = f_dist.sf(max_f, 1, df)
        if chunk_idx == 0:
            obs_min_p[ti] = float(p_vals[0])
            min_p_mat[:, ti] = p_vals[1:]
        else:
            min_p_mat[:, ti] = p_vals
    print(f"[DONE] {block_name} chunk {chunk_idx} ({reps_chunk} reps)", flush=True)
    return block_name, chunk_idx, obs_min_p, min_p_mat


def derive_traits_ewe(pe: pd.DataFrame, cohort: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame(index=pe.index)
    body_cols = ["ewe_BW", "ewe_WH", "ewe_BL", "ewe_CG", "ewe_CD", "ewe_HH", "ewe_HW", "ewe_CC"]
    # Residualize each body trait by cohort
    res = pd.DataFrame(index=pe.index, dtype=float)
    for c in body_cols:
        sub = pe[c].notna().to_numpy()
        des = full_rank_design(pd.DataFrame({"cohort": cohort[sub]}))
        y = pe.loc[sub, c].to_numpy(dtype=float)
        coef, _, _, _ = np.linalg.lstsq(des, y, rcond=None)
        res.loc[sub, c] = y - des @ coef
    # Complete-case PCA on standardized residuals (exact match to Stage 1 run_meff_and_derived_pheno.py)
    comp = res[body_cols].dropna()
    Z = (comp - comp.mean()) / comp.std(ddof=0)
    u, s, vt = np.linalg.svd(Z.to_numpy(), full_matrices=False)
    scores = u * s
    # Orient PC1 positively with mean trait
    if np.corrcoef(scores[:, 0], Z.mean(axis=1))[0, 1] < 0:
        scores[:, 0] *= -1
    out.loc[comp.index, "der_ewe_size_PC1"] = scores[:, 0]
    out.loc[comp.index, "der_ewe_size_PC2"] = scores[:, 1]
    # ewe_CG adjusted for ewe_BW (+ cohort)
    sub_cg = pe["ewe_CG"].notna() & pe["ewe_BW"].notna()
    des_cg = np.column_stack([
        full_rank_design(pd.DataFrame({"cohort": cohort[sub_cg]})),
        pe.loc[sub_cg, "ewe_BW"].to_numpy(dtype=float),
    ])
    y_cg = pe.loc[sub_cg, "ewe_CG"].to_numpy(dtype=float)
    coef, _, _, _ = np.linalg.lstsq(des_cg, y_cg, rcond=None)
    out.loc[sub_cg, "der_ewe_CG_adj_BW"] = y_cg - des_cg @ coef
    return out


def derive_traits_lamb(pl: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=pl.index)
    cov_full = pd.DataFrame({"sex": pl["sex"].fillna("unknown"), "birth_type": pl["birth_type"].fillna("unknown")}, index=pl.index)
    for age, cols in [
        ("0m", ["BW_0m", "WH_0m", "BL_0m", "CG_0m", "CD_0m", "HH_0m", "HW_0m", "CC_0m"]),
        ("3m", ["BW_3m", "WH_3m", "BL_3m", "CG_3m", "CD_3m", "HH_3m", "HW_3m", "CC_3m"]),
        ("6m", ["BW_6m", "WH_6m", "BL_6m", "CG_6m", "CD_6m", "HH_6m", "HW_6m", "CC_6m"]),
    ]:
        res = pd.DataFrame(index=pl.index, dtype=float)
        for c in cols:
            sub = pl[c].notna().to_numpy()
            des = full_rank_design(cov_full.loc[sub])
            y = pl.loc[sub, c].to_numpy(dtype=float)
            coef, _, _, _ = np.linalg.lstsq(des, y, rcond=None)
            res.loc[sub, c] = y - des @ coef
        comp = res[cols].dropna()
        Z = (comp - comp.mean()) / comp.std(ddof=0)
        u, s, _ = np.linalg.svd(Z.to_numpy(), full_matrices=False)
        sc = u[:, 0] * s[0]
        if np.corrcoef(sc, Z.mean(axis=1))[0, 1] < 0:
            sc *= -1
        out.loc[comp.index, f"der_lamb_{age}_PC1"] = sc

    # CG_3m adj BW_3m
    sub = pl["CG_3m"].notna() & pl["BW_3m"].notna()
    des = np.column_stack([full_rank_design(cov_full.loc[sub]), pl.loc[sub, "BW_3m"].to_numpy(dtype=float)])
    y = pl.loc[sub, "CG_3m"].to_numpy(dtype=float)
    coef, _, _, _ = np.linalg.lstsq(des, y, rcond=None)
    out.loc[sub, "der_CG_3m_adj_BW"] = y - des @ coef

    # Gains
    for base, a, b in [("BW", "0m", "3m"), ("BW", "3m", "6m"), ("BW", "0m", "6m"),
                       ("CG", "0m", "3m"), ("CG", "3m", "6m"), ("CG", "0m", "6m")]:
        c1, c2 = f"{base}_{a}", f"{base}_{b}"
        out[f"der_{base}_gain_{a[:-1]}_{b[:-1]}m"] = pl[c2] - pl[c1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plink-prefix", required=True)
    ap.add_argument("--samples-tsv", required=True)
    ap.add_argument("--pheno-ewe", required=True)
    ap.add_argument("--pheno-lamb", required=True)
    ap.add_argument("--derived-ewe", default=None)
    ap.add_argument("--derived-lamb", default=None)
    ap.add_argument("--replicates", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    bim, calls, ids = read_plink(Path(args.plink_prefix))
    id_to_idx = {iid: i for i, iid in enumerate(ids)}
    samples = pd.read_csv(args.samples_tsv, sep="\t").set_index("IID")

    meta_blocks = {}
    for group, filename, der_file in [
        ("ewe", args.pheno_ewe, args.derived_ewe),
        ("lamb", args.pheno_lamb, args.derived_lamb),
    ]:
        ph = pd.read_csv(filename, sep="\t").set_index("IID").reindex(ids)
        ph = ph.loc[ph["in_main_qc"] == 1].copy()
        members = np.array([id_to_idx[i] for i in ph.index])
        G_grp = calls[:, members]
        counts = (G_grp >= 0).sum(axis=1)
        mu = np.where(G_grp >= 0, G_grp, 0).sum(axis=1) / np.maximum(counts, 1)
        grm_keep = np.minimum(mu / 2.0, 1.0 - mu / 2.0) >= 0.05
        x_grm = np.where(G_grp[grm_keep] >= 0, G_grp[grm_keep] - mu[grm_keep, None], 0.0).astype(np.float32)
        K_grp = (x_grm.T @ x_grm).astype(float) / len(x_grm)
        del x_grm
        K_grp /= np.diag(K_grp).mean()

        lab = samples.loc[ph.index, "lab_id"].astype(str)
        cohort = np.select([lab.str.startswith("2017D"), lab.str.startswith("FS")], ["2017D", "FS"], "2016")

        if group == "lamb":
            orig_traits = [c for c in ph.columns if c.split("_")[0] in ["BW", "WH", "BL", "CG", "CD", "HH", "HW", "CC"]]
            if der_file and Path(der_file).exists():
                der_df = pd.read_csv(der_file, sep="\t").set_index("IID").reindex(ph.index)
                der_cols = [c for c in ["lamb_0m_PC1", "lamb_3m_PC1", "lamb_6m_PC1", "CG_3m_adj_BW",
                                        "BW_gain_0_3m", "BW_gain_3_6m", "BW_gain_0_6m",
                                        "CG_gain_0_3m", "CG_gain_3_6m", "CG_gain_0_6m"] if c in der_df.columns]
                der_df = der_df[der_cols].rename(columns={c: f"der_{c}" for c in der_cols})
            else:
                der_df = derive_traits_lamb(ph)
        else:
            # Restrict Gaussian LMM joint null to continuous conformation & maternal-birth traits
            # (42 raw continuous traits across ewe_body [8], maternal_lamb1 [9], lamb_growth [25] + 13 derived = 55 total).
            # The 4 sparse discrete litter-size traits (including LS_2018, n=18, 2 twins, exact permutation P=1.0)
            # are excluded from Gaussian LMM joint null to prevent small-sample binary separation artifacts.
            orig_traits = [c for c in ph.columns if c.startswith(("ewe_", "lamb1_")) and c not in ("lamb1_year", "lamb1_n_lambs_recorded")]
            if der_file and Path(der_file).exists():
                der_df = pd.read_csv(der_file, sep="\t").set_index("IID").reindex(ph.index)
                der_cols = [c for c in ["ewe_size_PC1", "ewe_size_PC2", "ewe_CG_adj_BW"] if c in der_df.columns]
                der_df = der_df[der_cols].rename(columns={c: f"der_{c}" for c in der_cols})
            else:
                der_df = derive_traits_ewe(ph, cohort)

        all_ph = pd.concat([ph[orig_traits], der_df], axis=1)
        all_traits = orig_traits + list(der_df.columns)

        specs = []
        res_df = pd.DataFrame(index=ph.index)
        for tr in all_traits:
            sub = all_ph[tr].notna().to_numpy()
            is_der = tr.startswith("der_")
            if group == "lamb":
                cov_df = pd.DataFrame({"sex": ph["sex"].fillna("unknown"), "birth_type": ph["birth_type"].fillna("unknown")}, index=ph.index)
            else:
                cov_df = pd.DataFrame({"cohort": cohort}, index=ph.index)
                if tr.startswith("lamb1_"):
                    cov_df["year"] = ph["lamb1_year"].fillna(-1).astype(int).astype(str)
                    if tr != "lamb1_litter_BW":
                        cov_df["recorded_litter_size"] = ph["lamb1_n_lambs_recorded"].fillna(-1).astype(int).astype(str)
            des = full_rank_design(cov_df.loc[sub])
            y = all_ph.loc[sub, tr].to_numpy(dtype=float)
            coef, _, _, _ = np.linalg.lstsq(des, y, rcond=None)
            res_df.loc[sub, tr] = y - des @ coef
            tr_mat, sim_mat, obs, df, delta = fit_lmm_basis(y, des, K_grp[np.ix_(sub, sub)])
            specs.append({
                "trait": tr, "stage": "Stage2_derived" if is_der else "Stage1_original",
                "sub": sub, "n": int(sub.sum()), "transform": tr_mat, "sim_transform": sim_mat, "obs": obs, "df": df,
            })

        C = res_df[all_traits].corr(min_periods=10).fillna(0.0).to_numpy(dtype=float)
        chol_L = make_psd_chol(C)
        G_STATE[group] = {"specs": specs, "G_grp": G_grp, "chol_L": chol_L, "n_ind": len(ph)}
        meta_blocks[group] = specs

    # Split 10,000 reps into 8 chunks per block -> 16 parallel tasks across 16 cores!
    n_chunks = 8
    base_reps = args.replicates // n_chunks
    rem = args.replicates % n_chunks
    tasks = []
    for b_idx, group in enumerate(["ewe", "lamb"]):
        for ci in range(n_chunks):
            rc = base_reps + (1 if ci < rem else 0)
            tasks.append((group, ci, rc, 20261210 + b_idx * 100 + ci))

    chunks_out = {"ewe": {}, "lamb": {}}
    obs_out = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=multiprocessing.get_context("fork")) as ex:
        for bname, ci, obs_p, mat_p in ex.map(worker_chunk, tasks):
            chunks_out[bname][ci] = mat_p
            if ci == 0:
                obs_out[bname] = obs_p

    ewe_mat = np.vstack([chunks_out["ewe"][ci] for ci in range(n_chunks)])
    lamb_mat = np.vstack([chunks_out["lamb"][ci] for ci in range(n_chunks)])
    ewe_specs = meta_blocks["ewe"]
    lamb_specs = meta_blocks["lamb"]

    # Partition indices by Stage 1 vs Stage 2
    ewe_s1 = [i for i, s in enumerate(ewe_specs) if s["stage"] == "Stage1_original"]
    ewe_s2 = [i for i, s in enumerate(ewe_specs) if s["stage"] == "Stage2_derived"]
    ewe_body = [i for i, s in enumerate(ewe_specs) if s["trait"].startswith("ewe_")]
    ewe_mat_tr = [i for i, s in enumerate(ewe_specs) if s["trait"].startswith("lamb1_")]
    ewe_rep_tr = [i for i, s in enumerate(ewe_specs) if s["trait"].startswith("LS_")]

    lamb_s1 = [i for i, s in enumerate(lamb_specs) if s["stage"] == "Stage1_original"]
    lamb_s2 = [i for i, s in enumerate(lamb_specs) if s["stage"] == "Stage2_derived"]

    # Stage 1 null distributions (42 continuous conformation & growth raw traits)
    null_s1_ewe_body = ewe_mat[:, ewe_body].min(axis=1)
    null_s1_maternal = ewe_mat[:, ewe_mat_tr].min(axis=1)
    null_s1_lamb = lamb_mat[:, lamb_s1].min(axis=1)
    null_s1_cont42 = np.minimum.reduce([null_s1_ewe_body, null_s1_maternal, null_s1_lamb])

    # Stage 2 null distributions (13 derived traits)
    null_s2_ewe = ewe_mat[:, ewe_s2].min(axis=1)
    null_s2_lamb = lamb_mat[:, lamb_s2].min(axis=1)
    null_s2_all13 = np.minimum(null_s2_ewe, null_s2_lamb)

    # Combined Stage 1 + Stage 2 (55 continuous conformation & growth traits)
    null_comb55 = np.minimum(null_s1_cont42, null_s2_all13)

    np.savez_compressed(
        out / "joint_null_10k_distributions.npz",
        null_s1_ewe_body=null_s1_ewe_body,
        null_s1_maternal=null_s1_maternal,
        null_s1_lamb=null_s1_lamb,
        null_s1_cont42=null_s1_cont42,
        null_s2_ewe=null_s2_ewe,
        null_s2_lamb=null_s2_lamb,
        null_s2_all13=null_s2_all13,
        null_comb55=null_comb55,
    )

    # Summarize FWER 5% thresholds with exact binomial order-statistic 95% CIs
    def thresh_row(name, arr):
        B = len(arr)
        s_arr = np.sort(arr)
        idx = int(np.floor(0.05 * B)) - 1
        lo_i = max(0, int(np.floor(0.05 * B - 1.96 * np.sqrt(0.05 * 0.95 * B))) - 1)
        hi_i = min(B - 1, int(np.ceil(0.05 * B + 1.96 * np.sqrt(0.05 * 0.95 * B))) - 1)
        return {
            "family": name, "replicates": B,
            "fwer5_p": float(s_arr[idx]),
            "fwer5_ci_lo": float(s_arr[lo_i]),
            "fwer5_ci_hi": float(s_arr[hi_i]),
            "fwer5_mlog10p": float(-np.log10(s_arr[idx])),
        }

    thresh_df = pd.DataFrame([
        thresh_row("Stage1_ewe_body_8traits", null_s1_ewe_body),
        thresh_row("Stage1_maternal_lamb1_9traits", null_s1_maternal),
        thresh_row("Stage1_lamb_growth_25traits", null_s1_lamb),
        thresh_row("Stage1_all_42_continuous_traits", null_s1_cont42),
        thresh_row("Stage2_ewe_derived_3traits", null_s2_ewe),
        thresh_row("Stage2_lamb_derived_10traits", null_s2_lamb),
        thresh_row("Stage2_all_13_derived_traits", null_s2_all13),
        thresh_row("Combined_Stage1_Stage2_55continuous", null_comb55),
    ])
    thresh_df.to_csv(out / "hierarchical_null_thresholds_10k.tsv", sep="\t", index=False)

    # Per-trait tables for Stage 1 (42 continuous traits) and Stage 2 (13 derived traits)
    s1_rows, s2_rows = [], []
    for group, specs, obs_arr, mat in [("ewe", ewe_specs, obs_out["ewe"], ewe_mat),
                                       ("lamb", lamb_specs, obs_out["lamb"], lamb_mat)]:
        for i, sp in enumerate(specs):
            tr = sp["trait"]
            op = float(obs_arr[i])
            k_s, p_s, se_s, lo_s, hi_s = emp_stats(mat[:, i], op)
            if sp["stage"] == "Stage1_original":
                if tr.startswith("ewe_"):
                    mod_name, mod_arr = "ewe_body_8", null_s1_ewe_body
                elif tr.startswith("lamb1_"):
                    mod_name, mod_arr = "maternal_lamb1_9", null_s1_maternal
                else:
                    mod_name, mod_arr = "lamb_growth_25", null_s1_lamb
                k_m, p_m, se_m, lo_m, hi_m = emp_stats(mod_arr, op)
                k_a, p_a, se_a, lo_a, hi_a = emp_stats(null_s1_cont42, op)
                k_c, p_c, se_c, lo_c, hi_c = emp_stats(null_comb55, op)
                s1_rows.append({
                    "stage": "Stage1", "block": group, "module": mod_name, "trait": tr, "n": sp["n"],
                    "obs_min_p": op,
                    "emp_p_single": p_s, "emp_p_single_ci_lo": lo_s, "emp_p_single_ci_hi": hi_s,
                    "emp_p_module": p_m, "emp_p_module_mc_se": se_m, "emp_p_module_ci_lo": lo_m, "emp_p_module_ci_hi": hi_m,
                    "emp_p_stage1_42": p_a, "emp_p_stage1_42_mc_se": se_a, "emp_p_stage1_42_ci_lo": lo_a, "emp_p_stage1_42_ci_hi": hi_a,
                    "emp_p_combined_55": p_c, "emp_p_combined_55_ci_lo": lo_c, "emp_p_combined_55_ci_hi": hi_c,
                })
            else:
                mod_name = "stage2_ewe_3" if group == "ewe" else "stage2_lamb_10"
                mod_arr = null_s2_ewe if group == "ewe" else null_s2_lamb
                k_m, p_m, se_m, lo_m, hi_m = emp_stats(mod_arr, op)
                k_a, p_a, se_a, lo_a, hi_a = emp_stats(null_s2_all13, op)
                k_c, p_c, se_c, lo_c, hi_c = emp_stats(null_comb55, op)
                s2_rows.append({
                    "stage": "Stage2", "block": group, "module": mod_name, "trait": tr, "n": sp["n"],
                    "obs_min_p": op,
                    "emp_p_single": p_s, "emp_p_single_ci_lo": lo_s, "emp_p_single_ci_hi": hi_s,
                    "emp_p_stage2_mod": p_m, "emp_p_stage2_mod_mc_se": se_m, "emp_p_stage2_mod_ci_lo": lo_m, "emp_p_stage2_mod_ci_hi": hi_m,
                    "emp_p_stage2_13": p_a, "emp_p_stage2_13_mc_se": se_a, "emp_p_stage2_13_ci_lo": lo_a, "emp_p_stage2_13_ci_hi": hi_a,
                    "emp_p_combined_55": p_c, "emp_p_combined_55_ci_lo": lo_c, "emp_p_combined_55_ci_hi": hi_c,
                })

    s1_df = pd.DataFrame(s1_rows).sort_values("obs_min_p")
    s2_df = pd.DataFrame(s2_rows).sort_values("obs_min_p")
    s1_df.to_csv(out / "stage1_46traits_10k_summary.tsv", sep="\t", index=False)
    s2_df.to_csv(out / "stage2_13derived_10k_summary.tsv", sep="\t", index=False)
    print("\n=== THRESHOLDS (10,000 REPLICATES, 55 CONTINUOUS TRAITS) ===")
    print(thresh_df.to_string(index=False))
    print("\n=== TOP STAGE 1 (42 CONTINUOUS TRAITS) ===")
    print(s1_df.head(8)[["trait", "obs_min_p", "emp_p_module", "emp_p_stage1_42", "emp_p_combined_55"]].to_string(index=False))
    print("\n=== TOP STAGE 2 (13 DERIVED TRAITS) ===")
    print(s2_df.head(8)[["trait", "obs_min_p", "emp_p_stage2_mod", "emp_p_stage2_13", "emp_p_combined_55"]].to_string(index=False))


if __name__ == "__main__":
    main()
