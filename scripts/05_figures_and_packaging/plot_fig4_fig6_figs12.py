"""Redraw Figure 4 (Pleiotropy Dotplot-Clarity Square Heatmap + Longitudinal Trajectories),
Figure 6 (SheepGTEx Co-Expression Dotplot-Clarity Square Heatmap + 51-Tissue Profile),
Figure S1 (Plate QC & Breed MAF), and Figure S2 (Phenotype Correlation Square Heatmap & M_eff)
in NC 2026 Fig. 2d-f / Fig. 7 + NSR 2025 Fig. 5a hybrid style.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nc2026_style import (
    apply_nc2026_rc, panel_letter, draw_nc_square_heatmap,
    GENO_COLS, BREED_ORDER, BREED_COLS, BREED_SHORT, NC_DIV_CMAP, NC_SEQ_CMAP,
)

ROOT = Path("/Users/cccu/Documents/Mongolia Sheep GWAS")
BASE = ROOT / "15 GWAS_投稿增强"
OUT = BASE / "06_nc2026_figures"
OUT.mkdir(parents=True, exist_ok=True)

apply_nc2026_rc()


def read_snp_dosages(prefix: Path, marker_ids: list):
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None,
                      names=["chr", "id", "cm", "pos", "a1", "a2"])
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str,
                      names=["fid", "iid", "pid", "mid", "sex", "ph"])
    bed = np.fromfile(prefix.with_suffix(".bed"), dtype=np.uint8)
    n_ind, n_snp = len(fam), len(bim)
    b_per_snp = (n_ind + 3) // 4
    packed = bed[3:].reshape(n_snp, b_per_snp)
    res = pd.DataFrame({"IID": fam["iid"]})
    meta = {}
    for mid in marker_ids:
        idx = int(bim.index[bim["id"] == mid][0])
        codes = ((packed[idx][:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(-1)[:n_ind]
        res[mid] = np.array([2.0, np.nan, 1.0, 0.0])[codes]
        r = bim.iloc[idx]
        meta[mid] = (str(r["a1"]).upper(), str(r["a2"]).upper())
    return res, meta


def make_fig4():
    pl = pd.read_csv(BASE / "01_probe_plate_breed_qc/pleiotropy_46traits.tsv", sep="\t")
    # Focus on the 3 core loci + 2 secondary loci across clean grouped body/growth traits
    trait_blocks = [
        ("Adult Ewe", ["ewe_CG", "ewe_BW", "ewe_CD", "ewe_WH", "ewe_BL", "ewe_HH", "ewe_HW", "ewe_CC"]),
        ("Lamb Birth (0m)", ["BW_0m", "CG_0m", "CD_0m", "WH_0m", "BL_0m", "HH_0m", "HW_0m", "CC_0m"]),
        ("Lamb Weaning (3m)", ["BW_3m", "CG_3m", "CD_3m", "WH_3m", "BL_3m", "HH_3m", "HW_3m", "CC_3m"]),
        ("Lamb 6m", ["BW_6m", "CG_6m", "CD_6m", "WH_6m", "BL_6m", "HH_6m", "HW_6m", "CC_6m"]),
        ("First Parity", ["lamb1_litter_BW", "lamb1_BW_0m", "lamb1_CG_0m", "LS_mean"]),
    ]
    traits, t_groups = [], []
    for grp, tlist in trait_blocks:
        for t in tlist:
            if t in pl["trait"].values:
                traits.append(t)
                t_groups.append(grp)

    loci = [
        ("Affx-281248846", "rs402620672\nOAR18:11.40 Mb"),
        ("Affx-281082511", "rs407051327\n" + r"$\it{SLCO3A1}$"),
        ("Affx-281259262", "rs401562393\n" + r"$\it{LBP/BPI}$"),
    ]
    val_mat = np.full((len(loci), len(traits)), np.nan)
    sig_mat = np.full((len(loci), len(traits)), "", dtype=object)
    for r_i, (mid, _) in enumerate(loci):
        sub = pl[pl["marker"] == mid].set_index("trait")
        for c_i, t in enumerate(traits):
            if t not in sub.index:
                continue
            row = sub.loc[t]
            z = float(row["z"])
            p = float(row["p"])
            val_mat[r_i, c_i] = np.clip(z, -6.0, 6.0)
            if p < 5e-8:
                sig_mat[r_i, c_i] = "***"
            elif p < 1e-4:
                sig_mat[r_i, c_i] = "**"
            elif p < 0.05:
                sig_mat[r_i, c_i] = "*"

    # Load longitudinal genotype trajectories
    dos, gmeta = read_snp_dosages(ROOT / "8 整理数据/genotype/main_qc", ["Affx-281082511", "Affx-281259262"])
    ph_lamb = pd.read_csv(ROOT / "8 整理数据/phenotype/pheno_lamb_growth.tsv", sep="\t")
    lm = dos.merge(ph_lamb, on="IID")

    fig = plt.figure(figsize=(11.6, 7.1))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.15, 1.0], hspace=0.48)

    # Panel a: Dotplot-clarity scaled-square pleiotropy heatmap + module color strip
    gs_a = gs[0].subgridspec(2, 1, height_ratios=[0.12, 1.0], hspace=0.05)
    axStrip = fig.add_subplot(gs_a[0, 0])
    grp_cols = {
        "Adult Ewe": "#4A81B0", "Lamb Birth (0m)": "#9EA7B0",
        "Lamb Weaning (3m)": "#4F9D69", "Lamb 6m": "#DF9A57", "First Parity": "#C45B4D",
    }
    for c_i, g in enumerate(t_groups):
        axStrip.add_patch(Rectangle((c_i - 0.48, 0), 0.96, 1.0, facecolor=grp_cols[g], edgecolor="white", lw=0.7))
    # Module text labels centered on each span
    for grp, _ in trait_blocks:
        idxs = [i for i, g in enumerate(t_groups) if g == grp]
        if idxs:
            axStrip.text((idxs[0] + idxs[-1]) / 2.0, 1.25, grp, ha="center", va="bottom",
                         fontsize=7.3, fontweight="bold", color=grp_cols[grp])
    axStrip.set_xlim(-0.55, len(traits) - 0.45)
    axStrip.set_ylim(0, 1.1)
    axStrip.axis("off")
    panel_letter(axStrip, "a", x=-0.10, y=1.30)

    axA = fig.add_subplot(gs_a[1, 0])
    sm = draw_nc_square_heatmap(
        axA, val_mat, sig_mat,
        [lbl for _, lbl in loci], traits,
        cmap=NC_DIV_CMAP, vmin=-5.5, vmax=5.5,
        size_scale=True, show_nums=False,
        col_groups=t_groups, top_col_labels=False,
    )
    axA.tick_params(axis="x", labelsize=6.9)
    axA.tick_params(axis="y", labelsize=7.8)
    cbar = fig.colorbar(sm, ax=axA, fraction=0.018, pad=0.015, aspect=14)
    cbar.set_label("Signed Z-score\n(tile size = |Z|)", fontsize=7.4)
    cbar.ax.tick_params(labelsize=7.0)
    axA.text(1.01, -0.35, "* P<0.05  ** P<1e-4  *** P<5e-8", transform=axA.transAxes,
             fontsize=6.8, color="#444444", ha="right")

    # Panels b & c: Longitudinal 0 -> 3 -> 6 month trajectories (NC Fig. 7a colors!)
    gs_b = gs[1].subgridspec(1, 2, wspace=0.28)
    traj_specs = [
        (0, "b", "Affx-281082511", r"$\it{SLCO3A1}$ (rs407051327): lamb chest girth", ["CG_0m", "CG_3m", "CG_6m"], "Chest girth (cm)"),
        (1, "c", "Affx-281259262", r"$\it{LBP/BPI}$ (rs401562393): lamb body weight", ["BW_0m", "BW_3m", "BW_6m"], "Body weight (kg)"),
    ]
    for col_i, let, mid, title, cols_3, ylab in traj_specs:
        ax = fig.add_subplot(gs_b[0, col_i])
        a1, a2 = gmeta[mid]
        x_ages = np.array([0, 3, 6], dtype=float)
        g_map = {0.0: (f"{a2}/{a2}", GENO_COLS[0], "s"), 1.0: (f"{a2}/{a1}", GENO_COLS[1], "o"), 2.0: (f"{a1}/{a1}", GENO_COLS[2], "^")}
        for g_val, (glbl, gcol, gmk) in g_map.items():
            sub = lm[lm[mid] == g_val]
            if len(sub) < 3:
                continue
            means = [sub[c].mean() for c in cols_3]
            ses = [sub[c].std(ddof=1) / np.sqrt(sub[c].notna().sum()) for c in cols_3]
            n_3m = int(sub[cols_3[1]].notna().sum())
            ax.errorbar(
                x_ages, means, yerr=ses, fmt=f"{gmk}-", color=gcol,
                lw=1.8, ms=5.5, capsize=3.0, mec="white", mew=0.45,
                label=f"{glbl} (n = {n_3m})",
            )
        ax.set_xticks([0, 3, 6])
        ax.set_xticklabels(["Birth (0m)", "Weaning (3m)", "Post-weaning (6m)"], fontsize=8.0)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=8.6, fontweight="bold", loc="left", pad=6)
        ax.grid(axis="y", color="#EFEFEF", lw=0.7)
        ax.legend(loc="upper left", frameon=False, fontsize=7.6)
        panel_letter(ax, let, x=-0.12, y=1.05)

    fig.savefig(OUT / "Fig4_pleiotropy_longitudinal.png", bbox_inches="tight")
    fig.savefig(OUT / "Fig4_pleiotropy_longitudinal.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig4_pleiotropy_longitudinal.{png,pdf}")


def make_fig6():
    co = pd.read_csv(BASE / "03_sheepgtex_expression/candidate_coexpression.tsv", sep="\t")
    tmm = pd.read_csv(BASE / "03_sheepgtex_expression/candidate_tissue_tmm.tsv", sep="\t")

    # Select key tissues & focal genes -> rows; grouped growth/skeletal/metabolic anchor genes -> cols
    row_specs = [
        ("Muscle", "MCTP2", r"$\it{MCTP2}$ · Muscle (n=713)"),
        ("Longissimus_muscle", "MCTP2", r"$\it{MCTP2}$ · Longissimus (n=419)"),
        ("Liver", "MCTP2", r"$\it{MCTP2}$ · Liver (n=567)"),
        ("Adipose", "MCTP2", r"$\it{MCTP2}$ · Adipose (n=491)"),
        ("Muscle", "SLCO3A1", r"$\it{SLCO3A1}$ · Muscle (n=713)"),
        ("Longissimus_muscle", "SLCO3A1", r"$\it{SLCO3A1}$ · Longissimus (n=419)"),
        ("Kidney", "SLCO3A1", r"$\it{SLCO3A1}$ · Kidney (n=171)"),
        ("Liver", "SLCO3A1", r"$\it{SLCO3A1}$ · Liver (n=567)"),
        ("Muscle", "BPI", r"$\it{BPI}$ · Muscle (n=713)"),
        ("Liver", "BPI", r"$\it{BPI}$ · Liver (n=567)"),
        ("Adipose", "BPI", r"$\it{BPI}$ · Adipose (n=491)"),
        ("Muscle", "MAP2K4", r"$\it{MAP2K4}$ · Muscle (n=713)"),
    ]
    row_groups = [fg for _, fg, _ in row_specs]

    anchor_blocks = [
        ("Stature & Skeleton", ["LCORL", "NCAPG", "FGFR3", "RUNX2", "SOX9", "COL1A1", "BMP2", "BMP4"]),
        ("Somatotropic & Muscle", ["IGF1", "IGF2", "GHR", "MSTN", "MYOD1", "MYOG"]),
        ("Adipose & Metabolic", ["PPARG", "ADIPOQ", "FABP4"]),
        ("Candidate / Repro", ["BMPR1B", "ESR1", "MAP2K4", "EBF1"]),
    ]
    anchors, a_groups = [], []
    for grp, alist in anchor_blocks:
        for g in alist:
            if g in co["anchor_gene"].values:
                anchors.append(g)
                a_groups.append(grp)

    val_mat = np.full((len(row_specs), len(anchors)), np.nan)
    sig_mat = np.full((len(row_specs), len(anchors)), "", dtype=object)
    co_idx = co.set_index(["tissue", "focal_gene", "anchor_gene"])
    for r_i, (tis, fg, _) in enumerate(row_specs):
        for c_i, ag in enumerate(anchors):
            if ag == fg:
                continue
            key = (tis, fg, ag)
            if key in co_idx.index:
                rec = co_idx.loc[key]
                if isinstance(rec, pd.DataFrame):
                    rec = rec.iloc[0]
                rv = float(rec["pearson_r"])
                fdr = float(rec["fdr_bh"])
                val_mat[r_i, c_i] = rv
                if fdr < 1e-6 and abs(rv) >= 0.25:
                    sig_mat[r_i, c_i] = "***"
                elif fdr < 1e-3 and abs(rv) >= 0.20:
                    sig_mat[r_i, c_i] = "**"
                elif fdr < 0.05 and abs(rv) >= 0.15:
                    sig_mat[r_i, c_i] = "*"

    fig = plt.figure(figsize=(11.6, 8.8))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.55, 0.85], hspace=0.36)

    # Panel a: Dotplot-clarity scaled-square co-expression heatmap (aligned left/right with Panel b!)
    gs_a = gs[0].subgridspec(2, 2, height_ratios=[0.07, 1.0], width_ratios=[1.0, 0.032], hspace=0.06, wspace=0.025)
    axStrip = fig.add_subplot(gs_a[0, 0])
    agrp_cols = {
        "Stature & Skeleton": "#C45B4D",
        "Somatotropic & Muscle": "#4A81B0",
        "Adipose & Metabolic": "#DF9A57",
        "Candidate / Repro": "#4F9D69",
    }
    for c_i, g in enumerate(a_groups):
        axStrip.add_patch(Rectangle((c_i - 0.48, 0), 0.96, 1.0, facecolor=agrp_cols[g], edgecolor="white", lw=0.7))
    for grp, _ in anchor_blocks:
        idxs = [i for i, g in enumerate(a_groups) if g == grp]
        if idxs:
            axStrip.text((idxs[0] + idxs[-1]) / 2.0, 1.35, grp, ha="center", va="bottom",
                         fontsize=7.5, fontweight="bold", color=agrp_cols[grp])
    axStrip.set_xlim(-0.55, len(anchors) - 0.45)
    axStrip.set_ylim(0, 1.1)
    axStrip.axis("off")
    panel_letter(axStrip, "a", x=-0.20, y=1.35)

    axA = fig.add_subplot(gs_a[1, 0])
    caxA = fig.add_subplot(gs_a[1, 1])
    sm = draw_nc_square_heatmap(
        axA, val_mat, sig_mat,
        [lbl for _, _, lbl in row_specs],
        [rf"$\it{{{g}}}$" for g in anchors],
        cmap=NC_DIV_CMAP, vmin=-0.65, vmax=0.65,
        size_scale=True, show_nums=True,
        col_groups=a_groups, row_groups=row_groups,
        top_col_labels=False,
    )
    axA.tick_params(axis="x", labelsize=7.8)
    axA.tick_params(axis="y", labelsize=7.5)
    cbar = fig.colorbar(sm, cax=caxA)
    cbar.set_label("Pearson r\n(tile size = |r|)", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.0)
    axA.text(1.00, -0.22, "BH-FDR: * <0.05 (|r|≥0.15)  ** <1e-3 (|r|≥0.20)  *** <1e-6 (|r|≥0.25); values for |r|≥0.16",
             transform=axA.transAxes, fontsize=6.7, color="#444444", ha="right")

    # Panel b: Top 22 SheepGTEx v0 tissues by sample size (with full 51-tissue detection counts in row labels)
    gs_b = gs[1].subgridspec(1, 2, width_ratios=[1.0, 0.032], wspace=0.025)
    axB = fig.add_subplot(gs_b[0, 0])
    caxB = fig.add_subplot(gs_b[0, 1])
    top_tis = tmm[["tissue", "n_samples"]].drop_duplicates().sort_values("n_samples", ascending=False).head(22)["tissue"].tolist()
    genes_b = ["MCTP2", "SLCO3A1", "BPI", "EBF1", "MAP2K4"]
    sub_b = tmm[tmm["tissue"].isin(top_tis) & tmm["gene"].isin(genes_b)]
    mat_b = np.full((len(genes_b), len(top_tis)), np.nan)
    sig_b = np.full((len(genes_b), len(top_tis)), "", dtype=object)
    sub_idx = sub_b.set_index(["gene", "tissue"])
    for r_i, g in enumerate(genes_b):
        for c_i, t in enumerate(top_tis):
            if (g, t) in sub_idx.index:
                val = float(sub_idx.loc[(g, t), "frac_above_floor"])
                mat_b[r_i, c_i] = val
    sm_b = draw_nc_square_heatmap(
        axB, mat_b, sig_b,
        [rf"$\it{{{g}}}$ (51/51)" for g in genes_b],
        [t.replace("_", " ") for t in top_tis],
        cmap=NC_SEQ_CMAP, vmin=0.0, vmax=1.0,
        size_scale=True, show_nums=False,
        top_col_labels=False,
    )
    axB.set_title("Top 22 SheepGTEx v0 tissues by sample size (total detection across all 51 tissues in parentheses; LBP 0/51)",
                  fontsize=7.3, fontweight="bold", loc="left", pad=6, color="#222222")
    axB.tick_params(axis="x", labelsize=7.2)
    axB.tick_params(axis="y", labelsize=7.6)
    cbar_b = fig.colorbar(sm_b, cax=caxB)
    cbar_b.set_label("Fraction > floor\n(SheepGTEx v0)", fontsize=7.3)
    cbar_b.ax.tick_params(labelsize=7.0)
    panel_letter(axB, "b", x=-0.20, y=1.08)

    fig.savefig(OUT / "Fig6_sheepgtex_coexpression.png", bbox_inches="tight")
    fig.savefig(OUT / "Fig6_sheepgtex_coexpression.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig6_sheepgtex_coexpression.{png,pdf}")


def make_figs1():
    pqc = pd.read_csv(BASE / "01_probe_plate_breed_qc/lead_snp_plate_qc.tsv", sep="\t")
    lopo = pd.read_csv(BASE / "01_probe_plate_breed_qc/leave_one_plate_out.tsv", sep="\t")
    bmaf = pd.read_csv(BASE / "01_probe_plate_breed_qc/lead_snp_breed_maf.tsv", sep="\t")

    fig = plt.figure(figsize=(11.2, 7.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)

    # a. Plate allele frequency stability for ewe_CG (rs402620672) and CG_3m (rs407051327)
    axA = fig.add_subplot(gs[0, 0])
    for mid, lbl, col, mk in [
        ("Affx-281248846", "rs402620672 (ewe_CG, het P=0.964)", "#C45B4D", "o"),
        ("Affx-281082511", r"rs407051327 ($\it{SLCO3A1}$, het P=0.482)", "#4F9D69", "s"),
        ("Affx-281259262", r"rs401562393 ($\it{LBP/BPI}$)", "#4A81B0", "^"),
    ]:
        sub = pqc[(pqc["marker"] == mid) & (pqc["cohort"] == "MAIN_QC_366") & (pqc["plate"] != "ALL")].sort_values("plate")
        axA.plot(sub["plate"], sub["a1_freq"], f"{mk}-", color=col, lw=1.6, ms=5.5, mec="white", mew=0.45, label=lbl)
    axA.set_xlabel("96-well genotyping plate")
    axA.set_ylabel("Effect allele frequency (A1)")
    axA.set_ylim(0.0, 1.02)
    axA.grid(axis="y", color="#EFEFEF", lw=0.7)
    axA.legend(loc="lower right", frameon=False, fontsize=7.4)
    panel_letter(axA, "a", x=-0.14, y=1.04)

    # b. Leave-one-plate-out effect size stability (NC Fig. 5 / forest style)
    axB = fig.add_subplot(gs[0, 1])
    sub_ewe = lopo[(lopo["trait"] == "ewe_CG") & (lopo["marker"] == "Affx-281248846")].reset_index(drop=True)
    y = np.arange(len(sub_ewe))
    cols_b = ["#C45B4D" if "all" in s.lower() or "plate" in s.lower() and "drop" not in s.lower() else "#4A81B0" for s in sub_ewe["scenario"]]
    axB.errorbar(sub_ewe["beta"], y, xerr=1.96 * sub_ewe["se"], fmt="o", color="#4A81B0",
                 capsize=2.4, ms=5.0, lw=1.2)
    axB.axvline(sub_ewe.iloc[0]["beta"], color="#C45B4D", ls="--", lw=0.9)
    axB.set_yticks(y)
    axB.set_yticklabels(sub_ewe["scenario"], fontsize=7.4)
    axB.set_xlabel(r"ewe_CG allelic effect ($\beta \pm 95\%$ CI, cm)")
    axB.grid(axis="x", color="#EFEFEF", lw=0.7)
    panel_letter(axB, "b", x=-0.16, y=1.04)

    # c. Four-breed MAF comparison including FecB positive control (NC Fig. 5a bordered bars)
    axC = fig.add_subplot(gs[1, :])
    loci_order = bmaf["marker"].unique().tolist()
    loci_lbls = []
    for m in loci_order:
        r = bmaf[bmaf["marker"] == m].iloc[0]
        gl = str(r["gene_label"])
        rs = str(r["rsid"]) if pd.notna(r["rsid"]) else m
        loci_lbls.append(f"{gl}\n({rs})")
    x = np.arange(len(loci_order))
    w = 0.19
    for b_i, pop in enumerate(BREED_ORDER):
        vals = []
        for m in loci_order:
            s = bmaf[(bmaf["marker"] == m) & (bmaf["population"] == pop)]
            vals.append(float(s.iloc[0]["a1_freq"]) if not s.empty else 0.0)
        axC.bar(
            x + (b_i - 1.5) * w, vals, width=w,
            color=BREED_COLS[pop], edgecolor="#222222", lw=0.65,
            label=BREED_SHORT[pop], alpha=0.90,
        )
    axC.set_xticks(x)
    axC.set_xticklabels(loci_lbls, fontsize=7.6)
    axC.set_ylabel("A1 allele frequency across 4 sheep breeds")
    axC.set_ylim(0, 1.05)
    axC.grid(axis="y", color="#EFEFEF", lw=0.7)
    axC.legend(loc="upper right", ncol=4, frameon=False, fontsize=8.0)
    panel_letter(axC, "c", x=-0.06, y=1.04)

    fig.align_ylabels([axA, axC])
    fig.savefig(OUT / "FigS1_plate_breed_qc.png", bbox_inches="tight")
    fig.savefig(OUT / "FigS1_plate_breed_qc.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved FigS1_plate_breed_qc.{png,pdf}")


def make_figs2():
    ce = pd.read_csv(BASE / "02_multitrait_pheno/corr_ewe_body_resid.tsv", sep="\t", index_col=0)
    cl = pd.read_csv(BASE / "02_multitrait_pheno/corr_lamb_growth_resid.tsv", sep="\t", index_col=0)
    meff = pd.read_csv(BASE / "02_multitrait_pheno/meff_summary.tsv", sep="\t")

    fig = plt.figure(figsize=(11.6, 5.4))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.78, 1.25], wspace=0.30)

    # a. Ewe residual correlation scaled-square heatmap
    axA = fig.add_subplot(gs[0, 0])
    mat_e = ce.to_numpy(dtype=float)
    np.fill_diagonal(mat_e, np.nan)
    sm_e = draw_nc_square_heatmap(
        axA, mat_e, None, ce.index.tolist(), ce.columns.tolist(),
        cmap=NC_DIV_CMAP, vmin=-1.0, vmax=1.0,
        size_scale=True, show_nums=True, top_col_labels=False,
    )
    axA.set_title(r"Adult ewe body traits ($M_{\mathrm{eff}} = 7.0$ / 8)", fontsize=8.6, fontweight="bold", pad=6)
    panel_letter(axA, "a", x=-0.16, y=1.05)

    # b. Lamb growth residual correlation scaled-square heatmap (subset 0m/3m/6m core 15 traits for ultra-sharp legibility)
    keep_l = [c for c in ["BW_0m", "CG_0m", "WH_0m", "BL_0m", "CD_0m",
                          "BW_3m", "CG_3m", "WH_3m", "BL_3m", "CD_3m",
                          "BW_6m", "CG_6m", "WH_6m", "BL_6m", "CD_6m"] if c in cl.index]
    cl_sub = cl.loc[keep_l, keep_l]
    mat_l = cl_sub.to_numpy(dtype=float)
    np.fill_diagonal(mat_l, np.nan)
    l_grps = [t.split("_")[1] for t in keep_l]
    axB = fig.add_subplot(gs[0, 1])
    sm_l = draw_nc_square_heatmap(
        axB, mat_l, None, keep_l, keep_l,
        cmap=NC_DIV_CMAP, vmin=-1.0, vmax=1.0,
        size_scale=True, show_nums=False,
        col_groups=l_grps, row_groups=l_grps, top_col_labels=False,
    )
    axB.set_title(r"Lamb growth 0–6m traits (study-wide $M_{\mathrm{eff}} = 31.0$ / 46)", fontsize=8.6, fontweight="bold", pad=6)
    cbar = fig.colorbar(sm_l, ax=axB, fraction=0.028, pad=0.02, aspect=18)
    cbar.set_label("Residual Pearson r\n(tile size = |r|)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7.0)
    panel_letter(axB, "b", x=-0.12, y=1.05)

    fig.savefig(OUT / "FigS2_pheno_corr_meff.png", bbox_inches="tight")
    fig.savefig(OUT / "FigS2_pheno_corr_meff.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved FigS2_pheno_corr_meff.{png,pdf}")


if __name__ == "__main__":
    make_fig4()
    make_fig6()
    make_figs1()
    make_figs2()
