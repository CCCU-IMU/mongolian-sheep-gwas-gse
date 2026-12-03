"""Step 1: Probe/rsID consolidation, plate-batch QC, 4-breed MAF/Fst, and 46-trait pleiotropy scan."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, f as f_dist, t as t_dist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
QC = ROOT / "8 整理数据"
OUT = Path(__file__).resolve().parent

GRID = 10 ** np.linspace(-5, 5, 101)

FOCUS_SNPS = [
    {
        "marker": "Affx-281248846",
        "probeset": "AX-173903065",
        "rsid": "rs402620672",
        "oar3_chr": 18,
        "oar3_pos": 11397385,
        "ramb2_chr": 18,
        "ramb2_pos": 11652243,
        "primary_trait": "ewe_CG",
        "gene_label": "OAR18:11.40 Mb (MCTP2 -350kb)",
    },
    {
        "marker": "Affx-281082511",
        "probeset": "AX-173838751",
        "rsid": "rs407051327",
        "oar3_chr": 18,
        "oar3_pos": 14289132,
        "ramb2_chr": 18,
        "ramb2_pos": 14510411,
        "primary_trait": "CG_3m",
        "gene_label": "SLCO3A1",
    },
    {
        "marker": "Affx-281259262",
        "probeset": "AX-174003507",
        "rsid": "rs401562393",
        "oar3_chr": 13,
        "oar3_pos": 66811533,
        "ramb2_chr": 13,
        "ramb2_pos": 67216297,
        "primary_trait": "BW_3m / BW_6m",
        "gene_label": "LBP / BPI",
    },
    {
        "marker": "Affx-281086400",
        "probeset": "AX-173581744",
        "rsid": "",
        "oar3_chr": 1,
        "oar3_pos": 269403896,
        "ramb2_chr": None,
        "ramb2_pos": None,
        "primary_trait": "lamb1_litter_BW",
        "gene_label": "LOC101110904",
    },
    {
        "marker": "Affx-280815839",
        "probeset": "AX-173735552",
        "rsid": "",
        "oar3_chr": 5,
        "oar3_pos": 67958639,
        "ramb2_chr": None,
        "ramb2_pos": None,
        "primary_trait": "LS_mean / LS_ever_twin",
        "gene_label": "EBF1",
    },
    {
        "marker": "Affx-280811112",
        "probeset": "",
        "rsid": "",
        "oar3_chr": 6,
        "oar3_pos": 29382188,
        "ramb2_chr": None,
        "ramb2_pos": None,
        "primary_trait": "Positive control (FecB)",
        "gene_label": "BMPR1B (FecB)",
    },
]


def read_plink(prefix: Path, marker_subset=None):
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None,
                      names=["chr", "id", "cm", "pos", "a1", "a2"])
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str,
                      names=["fid", "iid", "pid", "mid", "sex", "pheno"])
    n_snp = len(bim)
    n_ind = len(fam)
    bed = np.fromfile(prefix.with_suffix(".bed"), dtype=np.uint8)
    assert bed[:3].tolist() == [108, 27, 1], f"Bad magic in {prefix}.bed"
    bytes_per_snp = (n_ind + 3) // 4
    packed = bed[3:].reshape(n_snp, bytes_per_snp)
    if marker_subset is not None:
        idx = bim.index[bim["id"].isin(marker_subset)].to_numpy()
        bim = bim.iloc[idx].reset_index(drop=True)
        packed = packed[idx]
    codes = (packed[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    calls = np.array([2, -1, 1, 0], dtype=np.int8)[codes.reshape(len(bim), -1)[:, :n_ind]]
    return bim, fam, calls


def exact_hwe_p(n_aa: int, n_ab: int, n_bb: int) -> float:
    """Exact two-sided HWE p-value (Wigginton et al., 2005)."""
    n = n_aa + n_ab + n_bb
    if n == 0:
        return np.nan
    obs_hom1 = min(n_aa, n_bb)
    obs_hom2 = max(n_aa, n_bb)
    obs_hets = n_ab
    rare_copies = 2 * obs_hom1 + obs_hets
    if rare_copies == 0:
        return 1.0
    het_probs = np.zeros(rare_copies + 1, dtype=float)
    mid = rare_copies * (2 * n - rare_copies) // (2 * n)
    if (rare_copies & 1) != (mid & 1):
        mid += 1
    het_probs[mid] = 1.0
    curr_hets = mid
    curr_homr = (rare_copies - mid) // 2
    curr_homc = n - curr_hets - curr_homr
    while curr_hets > 1:
        het_probs[curr_hets - 2] = (
            het_probs[curr_hets] * curr_hets * (curr_hets - 1.0)
            / (4.0 * (curr_homr + 1.0) * (curr_homc + 1.0))
        )
        curr_hets -= 2
        curr_homr += 1
        curr_homc += 1
    curr_hets = mid
    curr_homr = (rare_copies - mid) // 2
    curr_homc = n - curr_hets - curr_homr
    while curr_hets <= rare_copies - 2:
        het_probs[curr_hets + 2] = (
            het_probs[curr_hets] * 4.0 * curr_homr * curr_homc
            / ((curr_hets + 2.0) * (curr_hets + 1.0))
        )
        curr_hets += 2
        curr_homr -= 1
        curr_homc -= 1
    het_probs /= het_probs.sum()
    p_obs = het_probs[obs_hets]
    return float(min(1.0, het_probs[het_probs <= p_obs + 1e-12].sum()))


def hudson_fst(p1, n1, p2, n2):
    """Bhatia et al. (2013) Hudson Fst estimator for a single biallelic SNP."""
    if n1 < 2 or n2 < 2:
        return np.nan
    num = (p1 - p2) ** 2 - (p1 * (1 - p1)) / (n1 - 1) - (p2 * (1 - p2)) / (n2 - 1)
    den = p1 * (1 - p2) + p2 * (1 - p1)
    if den <= 0:
        return np.nan
    return float(num / den)


def fit_lmm(y: np.ndarray, design: np.ndarray, kinship: np.ndarray):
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
    observed = transform @ y
    ynorm = float(np.linalg.norm(observed))
    y_unit = observed / ynorm
    return transform, y_unit, rank - 1, delta, ynorm


def score_snps(X: np.ndarray, model):
    transform, y_unit, df, delta, ynorm = model
    res = X @ transform.T
    norms = np.linalg.norm(res, axis=1)
    valid = norms > 1e-7
    res_u = res / np.where(valid, norms, 1.0)[:, None]
    corr = res_u @ y_unit
    r2 = np.minimum(corr ** 2, 1.0 - 1e-12)
    f_stat = r2 * df / (1.0 - r2)
    beta = corr * ynorm / np.where(valid, norms, np.nan)
    se = np.abs(beta) / np.sqrt(np.where(f_stat > 0, f_stat, np.nan))
    p = np.where(valid, f_dist.sf(f_stat, 1, df), np.nan)
    z = np.sign(beta) * np.sqrt(np.maximum(f_stat, 0.0))
    return beta, se, z, p, r2


def full_rank_design(cov_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    dummies = pd.get_dummies(cov_df, dtype=float)
    design = np.ones((len(cov_df), 1), dtype=float)
    names = ["intercept"]
    for col in dummies.columns:
        cand = np.column_stack([design, dummies[col].to_numpy()])
        if np.linalg.matrix_rank(cand) > design.shape[1]:
            design = cand
            names.append(str(col))
    return design, names


def main():
    samples = pd.read_csv(QC / "phenotype/samples.tsv", sep="\t").set_index("IID")
    samples["plate"] = samples.index.to_series().str.split("-").str[0]
    focus_df = pd.DataFrame(FOCUS_SNPS)
    focus_ids = set(focus_df["marker"])

    # 1. Read all480_raw for the focus SNPs
    bim_480, fam_480, calls_480 = read_plink(QC / "genotype/all480_raw", marker_subset=focus_ids)
    # 2. Read main_qc (full genotypes for GRM + focus SNPs)
    bim_qc, fam_qc, calls_qc = read_plink(QC / "genotype/main_qc")
    qc_ids = fam_qc["iid"].tolist()
    id_to_qc_idx = {iid: i for i, iid in enumerate(qc_ids)}
    id_to_480_idx = {iid: i for i, iid in enumerate(fam_480["iid"].tolist())}

    # Save consolidated marker manifest
    bim_480_idx = bim_480.set_index("id")
    manifest_rows = []
    for row in FOCUS_SNPS:
        m = row["marker"]
        b = bim_480_idx.loc[m]
        manifest_rows.append({
            **row,
            "a1": b["a1"],
            "a2": b["a2"],
            "in_main_qc": m in set(bim_qc["id"]),
        })
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(OUT / "focus_snp_manifest.tsv", sep="\t", index=False)

    # Load phenotypes
    ph_ewe = pd.read_csv(QC / "phenotype/pheno_ewe.tsv", sep="\t").set_index("IID")
    ph_lamb = pd.read_csv(QC / "phenotype/pheno_lamb_growth.tsv", sep="\t").set_index("IID")
    trait_dict = pd.read_csv(QC / "phenotype/trait_dictionary.tsv", sep="\t").set_index("trait")
    summary_12 = pd.read_csv(ROOT / "12 GWAS_全规格/最终汇总.tsv", sep="\t")
    summary_snp = summary_12[summary_12["test"] == "SNP"].set_index("trait")

    # Identify sample subsets for plate QC
    main_qc_ids = fam_qc["iid"].tolist()
    ewe_cg_ids = ph_ewe.index[(ph_ewe["in_main_qc"] == 1) & ph_ewe["ewe_CG"].notna()].tolist()
    cg_3m_ids = ph_lamb.index[(ph_lamb["in_main_qc"] == 1) & ph_lamb["CG_3m"].notna()].tolist()

    # 3. Plate-batch QC across MAIN (366), ewe_CG (132), CG_3m (139)
    plate_rows = []
    plate_het_rows = []
    for cohort_name, sub_ids in [("MAIN_QC_366", main_qc_ids), ("ewe_CG_132", ewe_cg_ids), ("CG_3m_139", cg_3m_ids)]:
        col_idx = [id_to_480_idx[i] for i in sub_ids]
        plates = samples.loc[sub_ids, "plate"].to_numpy()
        for row in FOCUS_SNPS[:5]:
            m = row["marker"]
            r_idx = bim_480_idx.index.get_loc(m)
            g_sub = calls_480[r_idx, col_idx]
            a1 = bim_480_idx.loc[m, "a1"]
            a2 = bim_480_idx.loc[m, "a2"]
            # Overall
            called = g_sub >= 0
            g0 = int((g_sub == 0).sum())
            g1 = int((g_sub == 1).sum())
            g2 = int((g_sub == 2).sum())
            nc = int(called.sum())
            af = (2 * g2 + g1) / (2 * nc) if nc else np.nan
            plate_rows.append({
                "cohort": cohort_name, "plate": "ALL", "marker": m, "rsid": row["rsid"],
                "a1": a1, "a2": a2, "n_total": len(sub_ids), "n_called": nc,
                "call_rate": nc / len(sub_ids), "n_a2a2_0": g0, "n_a1a2_1": g1, "n_a1a1_2": g2,
                "a1_freq": af, "hwe_p": exact_hwe_p(g2, g1, g0),
            })
            cont_table = []
            plate_names = []
            for p_name in sorted(np.unique(plates)):
                pmask = plates == p_name
                gp = g_sub[pmask]
                c_p = gp >= 0
                p0, p1, p2 = int((gp == 0).sum()), int((gp == 1).sum()), int((gp == 2).sum())
                nc_p = int(c_p.sum())
                af_p = (2 * p2 + p1) / (2 * nc_p) if nc_p else np.nan
                plate_rows.append({
                    "cohort": cohort_name, "plate": p_name, "marker": m, "rsid": row["rsid"],
                    "a1": a1, "a2": a2, "n_total": int(pmask.sum()), "n_called": nc_p,
                    "call_rate": nc_p / int(pmask.sum()), "n_a2a2_0": p0, "n_a1a2_1": p1, "n_a1a1_2": p2,
                    "a1_freq": af_p, "hwe_p": exact_hwe_p(p2, p1, p0),
                })
                if p0 + p1 + p2 > 0:
                    cont_table.append([p0, p1, p2])
                    plate_names.append(p_name)
            arr = np.array(cont_table)
            keep_cols = arr.sum(axis=0) > 0
            arr = arr[:, keep_cols]
            if arr.shape[0] >= 2 and arr.shape[1] >= 2:
                chi2_val, p_het, dof, _ = chi2_contingency(arr)
                # Also allele-level heterogeneity test across plates
                allele_tab = []
                for row_g in cont_table:
                    c_a2 = 2 * row_g[0] + row_g[1]
                    c_a1 = 2 * row_g[2] + row_g[1]
                    allele_tab.append([c_a2, c_a1])
                _, p_allele_het, _, _ = chi2_contingency(np.array(allele_tab))
                plate_het_rows.append({
                    "cohort": cohort_name, "marker": m, "rsid": row["rsid"],
                    "plates_tested": ",".join(plate_names),
                    "geno_chi2": chi2_val, "geno_df": dof, "geno_het_p": p_het,
                    "allele_het_p": p_allele_het,
                })
    pd.DataFrame(plate_rows).to_csv(OUT / "lead_snp_plate_qc.tsv", sep="\t", index=False)
    pd.DataFrame(plate_het_rows).to_csv(OUT / "lead_snp_plate_heterogeneity.tsv", sep="\t", index=False)

    # 4. 4-breed MAF & Fst on all480_raw
    # Check non-MAIN samples in samples.tsv
    breed_keep = (
        samples["in_main_qc"].eq(1)
        | (samples["population"].isin(["HU", "STH", "EF"]) & (samples["call_rate"] >= 0.90) & samples["duplicate_of"].isna())
    )
    valid_samples = samples.loc[breed_keep].copy()
    breed_rows = []
    fst_rows = []
    for row in FOCUS_SNPS:
        m = row["marker"]
        r_idx = bim_480_idx.index.get_loc(m)
        a1 = bim_480_idx.loc[m, "a1"]
        a2 = bim_480_idx.loc[m, "a2"]
        pop_stats = {}
        for pop in ["MAIN", "HU", "STH", "EF"]:
            p_ids = valid_samples.index[valid_samples["population"] == pop].tolist()
            c_idx = [id_to_480_idx[i] for i in p_ids]
            gp = calls_480[r_idx, c_idx]
            p0, p1, p2 = int((gp == 0).sum()), int((gp == 1).sum()), int((gp == 2).sum())
            nc = p0 + p1 + p2
            af = (2 * p2 + p1) / (2 * nc) if nc else np.nan
            pop_stats[pop] = (af, 2 * nc)
            breed_rows.append({
                "marker": m, "rsid": row["rsid"], "gene_label": row["gene_label"],
                "a1": a1, "a2": a2, "population": pop,
                "n_samples": len(p_ids), "n_called": nc, "call_rate": nc / len(p_ids),
                "n_a2a2_0": p0, "n_a1a2_1": p1, "n_a1a1_2": p2,
                "a1_freq": af, "hwe_p": exact_hwe_p(p2, p1, p0),
            })
        p_main, n_main = pop_stats["MAIN"]
        for comp in ["HU", "STH", "EF"]:
            p_c, n_c = pop_stats[comp]
            fst_rows.append({
                "marker": m, "rsid": row["rsid"], "gene_label": row["gene_label"],
                "pop1": "MAIN", "pop2": comp,
                "af_pop1": p_main, "af_pop2": p_c,
                "hudson_fst": hudson_fst(p_main, n_main, p_c, n_c),
            })
    pd.DataFrame(breed_rows).to_csv(OUT / "lead_snp_breed_maf.tsv", sep="\t", index=False)
    pd.DataFrame(fst_rows).to_csv(OUT / "lead_snp_breed_fst.tsv", sep="\t", index=False)

    # 5. Build exact group GRMs & run:
    #    (a) Leave-one-plate-out + plate-adjusted LMM for ewe_CG, CG_3m, BW_3m, BW_6m
    #    (b) Complete 46-trait Pleiotropy Scan for the 5 focus SNPs
    focus_5 = [r["marker"] for r in FOCUS_SNPS[:5]]
    qc_bim_idx = bim_qc.set_index("id")
    focus_qc_rows = [qc_bim_idx.index.get_loc(m) for m in focus_5]

    pleio_rows = []
    lopo_rows = []

    for group, filename in [("lamb", "pheno_lamb_growth.tsv"), ("ewe", "pheno_ewe.tsv")]:
        ph = pd.read_csv(QC / "phenotype" / filename, sep="\t").set_index("IID").reindex(qc_ids)
        ph = ph.loc[ph["in_main_qc"] == 1].copy()
        members = np.array([id_to_qc_idx[i] for i in ph.index])
        G_grp = calls_qc[:, members]
        counts = (G_grp >= 0).sum(axis=1)
        mu = np.where(G_grp >= 0, G_grp, 0).sum(axis=1) / np.maximum(counts, 1)
        grm_keep = np.minimum(mu / 2.0, 1.0 - mu / 2.0) >= 0.05
        x_grm = np.where(G_grp[grm_keep] >= 0, G_grp[grm_keep] - mu[grm_keep, None], 0.0).astype(np.float32)
        K_grp = (x_grm.T @ x_grm).astype(float) / len(x_grm)
        del x_grm
        K_grp /= np.diag(K_grp).mean()

        lab = samples.loc[ph.index, "lab_id"].astype(str)
        cohort = np.select([lab.str.startswith("2017D"), lab.str.startswith("FS")], ["2017D", "FS"], "2016")
        plates_grp = samples.loc[ph.index, "plate"].to_numpy()

        if group == "lamb":
            trait_list = [c for c in ph.columns if c.split("_")[0] in ["BW", "WH", "BL", "CG", "CD", "HH", "HW", "CC"]]
        else:
            trait_list = [c for c in ph.columns if c.startswith(("ewe_", "lamb1_")) and c not in ("lamb1_year", "lamb1_n_lambs_recorded")]
            trait_list += ["LS_ever_twin", "LS_mean", "LS_2017", "LS_2018"]  # LS_2016 is unestimable (collinear with cohort)

        for trait in trait_list:
            sub = ph[trait].notna().to_numpy()
            if group == "lamb":
                cov_df = pd.DataFrame({"sex": ph["sex"].fillna("unknown"), "birth_type": ph["birth_type"].fillna("unknown")}, index=ph.index)
            else:
                cov_df = pd.DataFrame({"cohort": cohort}, index=ph.index)
                if trait.startswith("lamb1_"):
                    cov_df["year"] = ph["lamb1_year"].fillna(-1).astype(int).astype(str)
                    if trait != "lamb1_litter_BW":
                        cov_df["recorded_litter_size"] = ph["lamb1_n_lambs_recorded"].fillna(-1).astype(int).astype(str)

            design, cov_names = full_rank_design(cov_df.loc[sub])
            y = ph.loc[sub, trait].to_numpy(dtype=float)
            kin = K_grp[np.ix_(sub, sub)]
            model = fit_lmm(y, design, kin)

            # Extract focus 5 SNPs with exact trait-level mean-imputation (matching run.py)
            raw_f = G_grp[focus_qc_rows][:, sub]
            valid_f = raw_f >= 0
            af_f = np.where(valid_f, raw_f, 0).sum(axis=1) / np.maximum(2 * valid_f.sum(axis=1), 1)
            X_f = np.where(valid_f, raw_f, 2.0 * af_f[:, None]).astype(float)
            beta, se, z, p, r2 = score_snps(X_f, model)

            desc = trait_dict.loc[trait, "description"] if trait in trait_dict.index else trait
            unit = trait_dict.loc[trait, "unit"] if trait in trait_dict.index else ""
            for k, m in enumerate(focus_5):
                meta = FOCUS_SNPS[k]
                a1 = qc_bim_idx.loc[m, "a1"]
                a2 = qc_bim_idx.loc[m, "a2"]
                pleio_rows.append({
                    "trait": trait, "description": desc, "unit": unit, "group": group,
                    "n": len(y), "n_called": int(valid_f[k].sum()),
                    "marker": m, "rsid": meta["rsid"], "gene_label": meta["gene_label"],
                    "a1": a1, "a2": a2, "a1_freq": float(af_f[k]),
                    "beta": float(beta[k]), "se": float(se[k]),
                    "ci_low": float(beta[k] - t_dist.ppf(0.975, model[2]) * se[k]),
                    "ci_high": float(beta[k] + t_dist.ppf(0.975, model[2]) * se[k]),
                    "z": float(z[k]), "p": float(p[k]), "pve_r2": float(r2[k]),
                })

            # Leave-one-plate-out & plate-adjusted sensitivity for key traits
            target_map = {"ewe_CG": 0, "CG_3m": 1, "BW_3m": 2, "BW_6m": 2}
            if trait in target_map:
                k_idx = target_map[trait]
                m_target = focus_5[k_idx]
                rsid_target = FOCUS_SNPS[k_idx]["rsid"]
                p_sub = plates_grp[sub]
                # Baseline
                lopo_rows.append({
                    "trait": trait, "marker": m_target, "rsid": rsid_target,
                    "scenario": "baseline", "n": len(y), "n_called": int(valid_f[k_idx].sum()),
                    "a1_freq": float(af_f[k_idx]),
                    "beta": float(beta[k_idx]), "se": float(se[k_idx]), "p": float(p[k_idx]),
                })
                # + Plate fixed effects
                cov_plate = cov_df.loc[sub].copy()
                cov_plate["plate"] = p_sub
                des_pl, _ = full_rank_design(cov_plate)
                mod_pl = fit_lmm(y, des_pl, kin)
                b_pl, se_pl, _, p_pl, _ = score_snps(X_f[[k_idx]], mod_pl)
                lopo_rows.append({
                    "trait": trait, "marker": m_target, "rsid": rsid_target,
                    "scenario": "adjust_plate_fe", "n": len(y), "n_called": int(valid_f[k_idx].sum()),
                    "a1_freq": float(af_f[k_idx]),
                    "beta": float(b_pl[0]), "se": float(se_pl[0]), "p": float(p_pl[0]),
                })
                # Leave-one-plate-out
                for pl in sorted(np.unique(p_sub)):
                    keep_mask = p_sub != pl
                    if keep_mask.sum() < 20:
                        continue
                    des_lopo, _ = full_rank_design(cov_df.loc[sub].loc[keep_mask])
                    mod_lopo = fit_lmm(y[keep_mask], des_lopo, kin[np.ix_(keep_mask, keep_mask)])
                    raw_k = raw_f[k_idx, keep_mask]
                    val_k = raw_k >= 0
                    af_k = raw_k[val_k].sum() / (2.0 * val_k.sum())
                    x_k = np.where(val_k, raw_k, 2.0 * af_k)[None, :].astype(float)
                    b_k, se_k, _, p_k, _ = score_snps(x_k, mod_lopo)
                    lopo_rows.append({
                        "trait": trait, "marker": m_target, "rsid": rsid_target,
                        "scenario": f"exclude_{pl}", "n": int(keep_mask.sum()), "n_called": int(val_k.sum()),
                        "a1_freq": float(af_k),
                        "beta": float(b_k[0]), "se": float(se_k[0]), "p": float(p_k[0]),
                    })

    pleio_df = pd.DataFrame(pleio_rows)
    pleio_df.to_csv(OUT / "pleiotropy_46traits.tsv", sep="\t", index=False)
    lopo_df = pd.DataFrame(lopo_rows)
    lopo_df.to_csv(OUT / "leave_one_plate_out.tsv", sep="\t", index=False)

    # Cross-check exact match with 12 GWAS_全规格/最终汇总.tsv
    ewe_p = pleio_df[(pleio_df["trait"] == "ewe_CG") & (pleio_df["marker"] == "Affx-281248846")].iloc[0]
    cg3_p = pleio_df[(pleio_df["trait"] == "CG_3m") & (pleio_df["marker"] == "Affx-281082511")].iloc[0]
    print(f"Cross-check ewe_CG: beta={ewe_p['beta']:.4f} (expected ~4.395), p={ewe_p['p']:.3e} (12_summary={summary_snp.loc['ewe_CG', 'min_p']:.3e})")
    print(f"Cross-check CG_3m : beta={cg3_p['beta']:.4f} (expected ~6.645), p={cg3_p['p']:.3e} (12_summary={summary_snp.loc['CG_3m', 'min_p']:.3e})")

    # 6. Plots
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    # Figure 1: Plate-batch QC, 4-breed MAF, Leave-one-plate-out
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    plate_colors = {"P1": "#1f77b4", "P2": "#ff7f0e", "P3": "#2ca02c", "P4": "#d62728", "P5": "#9467bd"}

    # Panel A: ewe_CG rs402620672 boxplot + plate jitter
    ax = axes[0, 0]
    r_ewe = bim_480_idx.index.get_loc("Affx-281248846")
    g_ewe = calls_480[r_ewe, [id_to_480_idx[i] for i in ewe_cg_ids]]
    y_ewe = ph_ewe.loc[ewe_cg_ids, "ewe_CG"].to_numpy()
    p_ewe = samples.loc[ewe_cg_ids, "plate"].to_numpy()
    rng = np.random.default_rng(42)
    geno_labels = ["TT (0)", "CT (1)", "CC (2)"]
    data_box = [y_ewe[g_ewe == d] for d in [0, 1, 2]]
    ax.boxplot(data_box, positions=[0, 1, 2], widths=0.45, showfliers=False,
               boxprops=dict(color="#333333"), medianprops=dict(color="#000000", lw=1.8))
    for pl in sorted(np.unique(p_ewe)):
        for d in [0, 1, 2]:
            mask = (g_ewe == d) & (p_ewe == pl)
            if mask.any():
                jitter = d + rng.uniform(-0.14, 0.14, size=mask.sum())
                ax.scatter(jitter, y_ewe[mask], color=plate_colors.get(pl, "gray"), s=24, alpha=0.85,
                           label=pl if d == 0 or pl not in ax.get_legend_handles_labels()[1] else "")
    handles, labels_l = ax.get_legend_handles_labels()
    by_lbl = dict(zip(labels_l, handles))
    ax.legend(by_lbl.values(), by_lbl.keys(), title="Plate", frameon=False, fontsize=8, loc="upper left")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([f"{geno_labels[d]}\n(n={len(data_box[d])})" for d in [0, 1, 2]])
    ax.set_ylabel("Ewe Chest Girth (cm)")
    ax.set_title("A. Ewe CG ~ rs402620672 by Plate", fontweight="bold", loc="left", fontsize=10.5)

    # Panel B: CG_3m rs407051327 boxplot + plate jitter
    ax = axes[0, 1]
    r_lamb = bim_480_idx.index.get_loc("Affx-281082511")
    g_lamb = calls_480[r_lamb, [id_to_480_idx[i] for i in cg_3m_ids]]
    y_lamb = ph_lamb.loc[cg_3m_ids, "CG_3m"].to_numpy()
    p_lamb = samples.loc[cg_3m_ids, "plate"].to_numpy()
    data_box_l = [y_lamb[g_lamb == d] for d in [0, 1, 2] if (g_lamb == d).any()]
    pos_l = [d for d in [0, 1, 2] if (g_lamb == d).any()]
    ax.boxplot(data_box_l, positions=pos_l, widths=0.45, showfliers=False,
               boxprops=dict(color="#333333"), medianprops=dict(color="#000000", lw=1.8))
    for pl in sorted(np.unique(p_lamb)):
        for d in pos_l:
            mask = (g_lamb == d) & (p_lamb == pl)
            if mask.any():
                jitter = d + rng.uniform(-0.14, 0.14, size=mask.sum())
                ax.scatter(jitter, y_lamb[mask], color=plate_colors.get(pl, "gray"), s=24, alpha=0.85, label=pl)
    handles, labels_l = ax.get_legend_handles_labels()
    by_lbl = dict(zip(labels_l, handles))
    ax.legend(by_lbl.values(), by_lbl.keys(), title="Plate", frameon=False, fontsize=8, loc="upper left")
    ax.set_xticks(pos_l)
    ax.set_xticklabels([f"{geno_labels[d]}\n(n={(g_lamb == d).sum()})" for d in pos_l])
    ax.set_ylabel("Lamb 3m Chest Girth (cm)")
    ax.set_title("B. Lamb 3m CG ~ rs407051327 by Plate", fontweight="bold", loc="left", fontsize=10.5)

    # Panel C: 4-breed allele frequency barplot
    ax = axes[1, 0]
    bdf = pd.read_csv(OUT / "lead_snp_breed_maf.tsv", sep="\t")
    snps_plot = ["Affx-281248846", "Affx-281082511", "Affx-281259262", "Affx-280815839", "Affx-280811112"]
    snp_names = ["rs402620672\n(ewe_CG)", "rs407051327\n(CG_3m)", "rs401562393\n(LBP/BPI)", "Affx-280815839\n(EBF1)", "FecB\n(BMPR1B)"]
    pops = ["MAIN", "HU", "STH", "EF"]
    pop_colors = {"MAIN": "#2b5c8f", "HU": "#e66101", "STH": "#5e3c99", "EF": "#1b9e77"}
    x_pos = np.arange(len(snps_plot))
    width = 0.19
    for idx_p, pop in enumerate(pops):
        vals = [bdf[(bdf["marker"] == m) & (bdf["population"] == pop)]["a1_freq"].iloc[0] for m in snps_plot]
        ax.bar(x_pos + (idx_p - 1.5) * width, vals, width=width, label=pop, color=pop_colors[pop], alpha=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(snp_names, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("A1 Allele Frequency")
    ax.legend(title="Breed", frameon=False, ncol=4, fontsize=8, loc="upper left")
    ax.set_title("C. 4-Breed Effect Allele Frequency (600K Array)", fontweight="bold", loc="left")

    # Panel D: Leave-one-plate-out forest plot for ewe_CG & CG_3m
    ax = axes[1, 1]
    sub_lopo = lopo_df[lopo_df["trait"].isin(["ewe_CG", "CG_3m"])].copy().reset_index(drop=True)
    y_coords = np.arange(len(sub_lopo))[::-1]
    for idx_r, row in sub_lopo.iterrows():
        yc = y_coords[idx_r]
        col = "#2b5c8f" if row["trait"] == "ewe_CG" else "#d95f02"
        ci = 1.96 * row["se"]
        ax.errorbar(row["beta"], yc, xerr=ci, fmt="o", color=col, capsize=3, markersize=5)
        ax.text(row["beta"] + ci + 0.25, yc, f"p={row['p']:.2e} (n={int(row['n'])})", va="center", fontsize=7.5)
    ax.axvline(0, color="gray", linestyle="--", lw=1)
    ax.set_yticks(y_coords)
    ax.set_yticklabels([f"{r['trait']} | {r['scenario']}" for _, r in sub_lopo.iterrows()], fontsize=8)
    ax.set_xlim(-0.5, 13.5)
    ax.set_xlabel("Additive Effect Beta ± 95% CI (cm)")
    ax.set_title("D. Plate-Adjusted & Leave-One-Plate-Out Sensitivity", fontweight="bold", loc="left")

    plt.tight_layout()
    fig.savefig(OUT / "fig_plate_breed_qc.png", dpi=300)
    fig.savefig(OUT / "fig_plate_breed_qc.pdf")
    plt.close(fig)

    # Figure 2: 46-trait Pleiotropy Z-score Heatmap + Longitudinal Trajectory
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 10), gridspec_kw={"width_ratios": [1.35, 1.0]})

    piv_z = pleio_df.pivot(index="trait", columns="marker", values="z")
    piv_p = pleio_df.pivot(index="trait", columns="marker", values="p")
    trait_order = [t for t in trait_dict.index if t in piv_z.index]
    piv_z = piv_z.loc[trait_order, focus_5]
    piv_p = piv_p.loc[trait_order, focus_5]

    im = ax1.imshow(piv_z.to_numpy(), cmap="RdBu_r", vmin=-5, vmax=5, aspect="auto")
    ax1.set_xticks(range(len(focus_5)))
    ax1.set_xticklabels(["rs402620672\n(OAR18:11.4)", "rs407051327\n(OAR18:14.3)", "rs401562393\n(OAR13 LBP/BPI)",
                         "Affx-281086400\n(OAR1 LitterBW)", "Affx-280815839\n(OAR5 EBF1)"], fontsize=8.5, rotation=20, ha="right")
    ax1.set_yticks(range(len(trait_order)))
    ax1.set_yticklabels(trait_order, fontsize=7.5)
    for i in range(len(trait_order)):
        for j in range(len(focus_5)):
            pv = piv_p.iloc[i, j]
            if pv < 1e-6:
                txt = "***"
            elif pv < 1e-4:
                txt = "**"
            elif pv < 0.01:
                txt = "*"
            else:
                txt = ""
            if txt:
                ax1.text(j, i, txt, ha="center", va="center", color="black", fontsize=8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.02)
    cbar.set_label("Signed Z-score (A1 effect)")
    ax1.set_title("A. Cross-Trait Pleiotropy Across 46 Traits (* p<0.01, ** p<1e-4, *** p<1e-6)", fontweight="bold", loc="left")

    # Panel B: Longitudinal age trajectories (0m, 3m, 6m, 12m, Adult Ewe)
    ages_cg = ["CG_0m", "CG_3m", "CG_6m", "ewe_CG"]
    ages_bw = ["BW_0m", "BW_3m", "BW_6m", "BW_12m", "ewe_BW"]
    x_cg = np.array([0, 1, 2, 3.2])
    x_bw = np.array([0, 1, 2, 2.7, 3.2])

    def get_traj(marker, tlist):
        sub_t = pleio_df[(pleio_df["marker"] == marker) & (pleio_df["trait"].isin(tlist))].set_index("trait").loc[tlist]
        return sub_t["beta"].to_numpy(), 1.96 * sub_t["se"].to_numpy(), sub_t["p"].to_numpy()

    b1, ci1, p1 = get_traj("Affx-281248846", ages_cg)
    b2, ci2, p2 = get_traj("Affx-281082511", ages_cg)
    b3, ci3, p3 = get_traj("Affx-281259262", ages_bw)

    ax2_top = ax2
    ax2_top.errorbar(x_cg - 0.04, b1, yerr=ci1, fmt="-o", color="#2b5c8f", capsize=4, lw=2, label="OAR18:11.40 Mb rs402620672 (Chest Girth, cm)")
    ax2_top.errorbar(x_cg + 0.04, b2, yerr=ci2, fmt="-s", color="#d95f02", capsize=4, lw=2, label="OAR18:14.29 Mb rs407051327 (Chest Girth, cm)")
    ax2_top.errorbar(x_bw, b3, yerr=ci3, fmt="-^", color="#1b9e77", capsize=4, lw=2, label="OAR13:66.81 Mb rs401562393 (Body Weight, kg)")
    ax2_top.axhline(0, color="gray", linestyle="--", lw=1)
    ax2_top.set_xticks([0, 1, 2, 2.7, 3.2])
    ax2_top.set_xticklabels(["Birth\n(0m)", "Weaning\n(3m)", "6m", "12m\n(BW only)", "Adult\nEwe"])
    ax2_top.set_ylabel("Additive Effect Beta ± 95% CI (cm or kg)")
    ax2_top.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax2_top.set_title("B. Age-Specific / Longitudinal Effect Trajectories", fontweight="bold", loc="left")

    plt.tight_layout()
    fig.savefig(OUT / "fig_pleiotropy_longitudinal.png", dpi=300)
    fig.savefig(OUT / "fig_pleiotropy_longitudinal.pdf")
    plt.close(fig)
    print("Step 1 completed successfully.")


if __name__ == "__main__":
    main()
