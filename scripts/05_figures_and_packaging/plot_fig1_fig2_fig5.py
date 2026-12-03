"""Redraw Figure 1 (PopGen), Figure 2 (Genetic Arch + NC-Fig7 Manhattan & QQ), and Figure 5 (Selection Scans) in NC 2026 style."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nc2026_style import (
    apply_nc2026_rc, panel_letter, draw_nc_geno_box, draw_nc_manhattan, draw_nc_qq,
    BREED_ORDER, BREED_COLS, BREED_LABELS, BREED_SHORT, QQ_CORAL, QQ_TEAL,
)

BASE = Path("/Users/cccu/Documents/Mongolia Sheep GWAS/15 GWAS_投稿增强")
BDIR = BASE / "hnaicc_results" / "jobB_popgen"
CDIR = BASE / "hnaicc_results" / "jobC_greml_mvlmm"
OUT = BASE / "06_nc2026_figures"
OUT.mkdir(parents=True, exist_ok=True)

apply_nc2026_rc()


def make_fig1():
    ev = pd.read_csv(BDIR / "breed4_pca.eigenvec", sep=r"\s+").rename(columns={"#FID": "FID"})
    evals = pd.read_csv(BDIR / "breed4_pca.eigenval", header=None)[0].to_numpy(dtype=float)
    pct = evals / evals.sum() * 100.0
    het = pd.read_csv(BDIR / "breed4_het.het", sep=r"\s+")
    het["H_obs"] = 1.0 - het["O(HOM)"] / het["N(NM)"]
    ld = pd.read_csv(BDIR / "ld_decay_summary.tsv", sep="\t")
    roh = pd.concat([
        pd.read_csv(BDIR / f"roh_{p}.hom.indiv", sep=r"\s+").assign(FID=p, F_ROH=lambda d: d["KB"] / 2450000.0)
        for p in BREED_ORDER
    ], ignore_index=True)

    fig = plt.figure(figsize=(10.6, 7.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.24)

    # a. PCA
    axA = fig.add_subplot(gs[0, 0])
    for pop in BREED_ORDER:
        sub = ev[ev["FID"] == pop]
        axA.scatter(
            sub["PC1"], sub["PC2"],
            c=BREED_COLS[pop], label=BREED_LABELS[pop],
            s=18 if pop == "MAIN" else 28,
            alpha=0.72 if pop == "MAIN" else 0.90,
            edgecolors="white", linewidths=0.35, zorder=2 if pop == "MAIN" else 3,
        )
    axA.axhline(0, color="#dcdcdc", lw=0.7, ls="--", zorder=1)
    axA.axvline(0, color="#dcdcdc", lw=0.7, ls="--", zorder=1)
    axA.set_xlabel(f"PC1 ({pct[0]:.1f}% of top-10 variance)")
    axA.set_ylabel(f"PC2 ({pct[1]:.1f}% of top-10 variance)")
    axA.legend(loc="upper right", fontsize=8.0, markerscale=1.15)
    panel_letter(axA, "a", x=-0.12, y=1.03)

    # b. ADMIXTURE K=2..4 + CV
    gsB = gs[0, 1].subgridspec(5, 1, height_ratios=[1, 1, 1, 0.32, 0.95], hspace=0.16)
    q2_raw = pd.read_csv(BDIR / "breed4_pruned.2.Q", sep=r"\s+", header=None)
    order_df = ev[["FID", "IID"]].copy()
    order_df["breed_rank"] = order_df["FID"].map({b: i for i, b in enumerate(BREED_ORDER)})
    order_df["q2_0"] = q2_raw[0].to_numpy()
    order_idx = order_df.sort_values(["breed_rank", "q2_0"]).index.to_numpy()
    breeds_sorted = order_df.loc[order_idx, "FID"].to_numpy()

    admix_pal = ["#4A81B0", "#DF9A57", "#4F9D69", "#C45B4D", "#8E7BB3", "#7BB5B2"]
    for row_i, K in enumerate([2, 3, 4]):
        ax = fig.add_subplot(gsB[row_i, 0])
        Q = pd.read_csv(BDIR / f"breed4_pruned.{K}.Q", sep=r"\s+", header=None).to_numpy()[order_idx]
        x = np.arange(len(Q))
        bottom = np.zeros(len(Q))
        for k in range(K):
            ax.bar(x, Q[:, k], bottom=bottom, width=1.0, color=admix_pal[k], edgecolor="none", linewidth=0)
            bottom += Q[:, k]
        boundaries = []
        for pop in BREED_ORDER:
            idxs = np.where(breeds_sorted == pop)[0]
            boundaries.append((pop, idxs[0], idxs[-1]))
        for _, s, e in boundaries[:-1]:
            ax.axvline(e + 0.5, color="white", lw=1.1)
        ax.set_xlim(-0.5, len(Q) - 0.5)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["0", "1"], fontsize=7.2)
        ax.set_ylabel(f"K={K}", fontsize=8.2, rotation=0, labelpad=14, va="center")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if row_i == 0:
            panel_letter(ax, "b", x=-0.12, y=1.12)
        if row_i < 2:
            ax.set_xticks([])
        else:
            centers = [(s + e) / 2.0 for _, s, e in boundaries]
            ax.set_xticks(centers)
            ax.set_xticklabels([BREED_SHORT[p] for p, _, _ in boundaries], fontsize=8.0)
            ax.tick_params(axis="x", length=0, pad=3)

    axCV = fig.add_subplot(gsB[4, 0])
    ks, cvs = [], []
    for k in range(2, 7):
        m = re.search(r"CV error \(K=\d+\):\s*([\d.]+)", (BDIR / f"admix_K{k}.log").read_text())
        if m:
            ks.append(k)
            cvs.append(float(m.group(1)))
    axCV.plot(ks, cvs, "o-", color="#333333", lw=1.3, ms=4.5, mfc="#4A81B0", mec="#222222", mew=0.6)
    axCV.set_xticks(ks)
    axCV.set_xlabel("Ancestral clusters (K)", fontsize=8.2)
    axCV.set_ylabel("CV error", fontsize=8.2)
    axCV.grid(axis="y", color="#EBEBEB", lw=0.7)

    # c. LD decay
    axC = fig.add_subplot(gs[1, 0])
    for pop in BREED_ORDER:
        sub = ld[ld["population"] == pop].sort_values("dist_kb_mid")
        axC.plot(
            sub["dist_kb_mid"], sub["mean_r2"],
            "o-", color=BREED_COLS[pop], label=BREED_LABELS[pop],
            lw=1.7, ms=4.0, mec="white", mew=0.4,
        )
    axC.set_xlabel("Physical distance between SNP pairs (kb)")
    axC.set_ylabel(r"Mean linkage disequilibrium ($r^2$)")
    axC.set_xlim(0, 910)
    axC.set_ylim(0, 0.53)
    axC.grid(color="#EFEFEF", lw=0.7)
    axC.legend(loc="upper right", fontsize=8.0)
    panel_letter(axC, "c", x=-0.12, y=1.03)

    # d. NC Fig 7a style F_ROH jitter-boxplot + H_obs errorbar
    axD = fig.add_subplot(gs[1, 1])
    froh_groups = [roh.loc[roh["FID"] == p, "F_ROH"].to_numpy() for p in BREED_ORDER]
    draw_nc_geno_box(
        axD, froh_groups,
        [BREED_SHORT[p] for p in BREED_ORDER],
        [BREED_COLS[p] for p in BREED_ORDER],
        point_size=12.0, box_width=0.38, seed=101,
    )
    axD.set_ylabel(r"Genomic inbreeding ($F_{\mathrm{ROH}}$)")
    axD.set_ylim(-0.008, 0.25)

    axD2 = axD.twinx()
    axD2.spines["top"].set_visible(False)
    axD2.spines["right"].set_linewidth(0.8)
    pos = np.arange(len(BREED_ORDER))
    h_means = [het.loc[het["FID"] == p, "H_obs"].mean() for p in BREED_ORDER]
    h_sds = [het.loc[het["FID"] == p, "H_obs"].std() for p in BREED_ORDER]
    axD2.errorbar(
        pos + 0.22, h_means, yerr=h_sds,
        fmt="D-", color="#222222", mfc="white", mec="#222222",
        ms=5.0, lw=1.1, capsize=2.8, label=r"$H_{\mathrm{obs}}$ (mean $\pm$ SD)", zorder=5,
    )
    axD2.set_ylabel(r"Observed heterozygosity ($H_{\mathrm{obs}}$)")
    axD2.set_ylim(0.24, 0.415)
    axD2.legend(loc="upper left", frameon=False, fontsize=8.0)
    panel_letter(axD, "d", x=-0.12, y=1.03)

    fig.align_ylabels([axA, axC])
    fig.savefig(OUT / "Fig1_popgen_structure_diversity.png", bbox_inches="tight")
    fig.savefig(OUT / "Fig1_popgen_structure_diversity.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig1_popgen_structure_diversity.{png,pdf}")


def make_fig2():
    h2 = pd.read_csv(BASE / "07_gse_revision_stats" / "greml_profile_ci_summary.tsv", sep="\t")
    jn_npz = np.load(BASE / "hnaicc_results" / "gse_revision" / "joint_null_10k_distributions.npz")
    man = pd.read_csv(CDIR / "jobC_manhattan_thin.tsv.gz", sep="\t")

    fig = plt.figure(figsize=(11.4, 8.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.15], width_ratios=[1.50, 0.90], hspace=0.28, wspace=0.24)

    # a. Univariate GREML h2_SNP with exact REML profile-likelihood 95% CIs (bounded in [0, 1])
    axA = fig.add_subplot(gs[0, 0])
    h2["group"] = np.where(h2["trait"].str.startswith("ewe_"), "Adult Ewe", "Lamb Growth")
    h2_s = h2.sort_values(["group", "gcta_h2"], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(h2_s))
    cols = ["#4A81B0" if g == "Adult Ewe" else "#4F9D69" for g in h2_s["group"]]
    err_lo = np.clip(h2_s["gcta_h2"] - h2_s["profile_ci95_lo"], 0.0, None)
    err_hi = np.clip(h2_s["profile_ci95_hi"] - h2_s["gcta_h2"], 0.0, None)
    axA.barh(
        y, h2_s["gcta_h2"], xerr=[err_lo, err_hi], color=cols, alpha=0.88,
        edgecolor="#222222", linewidth=0.65,
        capsize=2.0, error_kw={"lw": 0.75, "ecolor": "#222222"}, height=0.70,
    )
    axA.axvline(1.0, color="#CCCCCC", ls=":", lw=0.7, zorder=0)
    for i, r in h2_s.iterrows():
        star = "***" if r["gcta_p"] < 0.001 else ("**" if r["gcta_p"] < 0.01 else ("*" if r["gcta_p"] < 0.05 else ""))
        if star:
            x_txt = min(r["profile_ci95_hi"] + 0.025, 1.03)
            axA.text(x_txt, i, f"{r['gcta_h2']:.2f}{star}", va="center", ha="left", fontsize=7.2, fontweight="bold", color="#222222")
    axA.set_yticks(y)
    axA.set_yticklabels(h2_s["trait"], fontsize=7.7)
    axA.set_xlim(0, 1.24)
    axA.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axA.set_xlabel(r"SNP heritability ($h^2_{\mathrm{SNP}}$ & profile-likelihood 95% CI, GCTA GREML)")
    axA.legend(handles=[
        Patch(facecolor="#4A81B0", edgecolor="#222222", lw=0.65, label="Adult ewe traits (n = 127–136)"),
        Patch(facecolor="#4F9D69", edgecolor="#222222", lw=0.65, label="Lamb growth traits (n = 138–144)"),
    ], loc="lower right", frameon=False, fontsize=7.5)
    axA.text(
        0.52, 0.48,
        "Bivariate genetic correlation (95% CI):\n"
        r"BW$_{3\mathrm{m}}$–BW$_{6\mathrm{m}}$: $r_g = 0.995$ [0.91, 1.00]" + "\n"
        r"BW$_{0\mathrm{m}}$–BW$_{3\mathrm{m}}$: $r_g = 1.000$ [0.37, 1.00]" + "\n"
        r"ewe_CG–ewe_WH: $r_g = 0.356$ [−0.28, 0.99]",
        transform=axA.transAxes, fontsize=6.9, color="#222222",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#F8F9FA", "ec": "#D5D8DC", "lw": 0.7},
    )
    panel_letter(axA, "a", x=-0.12, y=1.03)

    # b. 10,000-replicate Hierarchical Joint Null Calibration (Stage 1: 46 raw vs Stage 2: 13 derived)
    axB = fig.add_subplot(gs[0, 1])
    arr_s1 = -np.log10(np.clip(jn_npz["null_s1_all46"].astype(float), 1e-300, 1.0))
    arr_s2 = -np.log10(np.clip(jn_npz["null_s2_all13"].astype(float), 1e-300, 1.0))
    arr_c59 = -np.log10(np.clip(jn_npz["null_comb59"].astype(float), 1e-300, 1.0))
    axB.hist(arr_s1, bins=38, density=True, color="#4A81B0", edgecolor="white", alpha=0.38,
             label="Stage 1: 46 raw traits (10,000×)")
    axB.hist(arr_s2, bins=34, density=True, color="#DF9A57", edgecolor="white", alpha=0.40,
             label="Stage 2: 13 derived traits (10,000×)")
    q95_s1 = float(np.quantile(arr_s1, 0.95))
    q95_s2 = float(np.quantile(arr_s2, 0.95))
    q95_c59 = float(np.quantile(arr_c59, 0.95))

    ymax = axB.get_ylim()[1]
    ymax2 = ymax * 1.48
    axB.set_ylim(0, ymax2)
    vline_top = ymax * 1.00  # Strictly below top legend zone!

    x_ewe = -np.log10(9.4086e-9)
    x_cg3 = -np.log10(3.3824e-8)
    x_adj = -np.log10(1.3184e-11)
    axB.plot([q95_s2, q95_s2], [0, vline_top], color="#C4792B", ls=":", lw=1.05,
             label=f"Stage 2 5% FWER ({10**(-q95_s2):.2e})")
    axB.plot([q95_s1, q95_s1], [0, vline_top], color="#222222", ls="--", lw=0.95,
             label=f"Stage 1 5% FWER ({10**(-q95_s1):.2e})")
    axB.plot([x_ewe, x_ewe], [0, vline_top], color="#4A81B0", lw=1.5)
    axB.plot([x_cg3, x_cg3], [0, vline_top], color="#4F9D69", lw=1.5)
    axB.plot([x_adj, x_adj], [0, vline_top], color="#C45B4D", lw=1.6)

    ann_box = {"boxstyle": "round,pad=0.16", "fc": (1, 1, 1, 0.94), "ec": "none"}
    axB.annotate(
        "Stage 2: ewe_CG adj. BW\n" + r"$P=1.32\times 10^{-11}$" + "\ncomb59 P = 0.0022",
        xy=(x_adj, vline_top * 0.84), xytext=(10.58, vline_top * 0.84),
        fontsize=6.4, fontweight="bold", color="#C45B4D", ha="right", va="center",
        arrowprops={"arrowstyle": "->", "color": "#C45B4D", "lw": 0.85}, bbox=ann_box,
    )
    axB.annotate(
        "Stage 1 Primary:\newe_CG (mod P = 0.018\n46-tr P = 0.091)",
        xy=(x_ewe, vline_top * 0.50), xytext=(8.52, vline_top * 0.50),
        fontsize=6.4, fontweight="bold", color="#4A81B0", ha="left", va="center",
        arrowprops={"arrowstyle": "->", "color": "#4A81B0", "lw": 0.85}, bbox=ann_box,
    )
    axB.annotate(
        "Stage 1 Secondary:\n" + r"CG$_{3\mathrm{m}}$ ($\it{SLCO3A1}$)" + "\nmod P = 0.144",
        xy=(x_cg3, vline_top * 0.17), xytext=(8.52, vline_top * 0.17),
        fontsize=6.3, fontweight="bold", color="#4F9D69", ha="left", va="center",
        arrowprops={"arrowstyle": "->", "color": "#4F9D69", "lw": 0.85}, bbox=ann_box,
    )
    axB.set_xlim(5.6, 11.35)
    axB.set_xlabel(r"Maximum $-\log_{10}(P)$ across correlated traits (10,000×)")
    axB.set_ylabel("Empirical null density")
    axB.legend(loc="upper right", frameon=False, fontsize=6.4, borderaxespad=0.22, labelspacing=0.24)
    panel_letter(axB, "b", x=-0.14, y=1.03)

    # c. Stacked NC Fig 7b/c style multi-color hollow/solid Manhattan plots
    gsM = gs[1, 0].subgridspec(2, 1, hspace=0.28)
    axC1 = fig.add_subplot(gsM[0, 0])
    d1 = man[man["model"] == "der_ewe_CG_adj_BW"].copy()
    d1["mlogp"] = -np.log10(np.clip(d1["p_wald"].to_numpy(dtype=float), 1e-300, 1.0))
    offs1, _ = draw_nc_manhattan(
        axC1, d1, "chr", "ps", "mlogp",
        thresh=-np.log10(5e-8), solid_thresh=4.0, show_xticks=False,
    )
    axC1.set_ylim(0, 12.6)
    axC1.set_ylabel(r"$-\log_{10}(P)$")
    axC1.set_title("ewe_CG adj. BW", loc="left", fontsize=8.6, fontweight="bold", pad=3)
    hit1 = d1[d1["rs"] == "Affx-281248846"].iloc[0]
    gx1 = offs1[18] + hit1["ps"]
    axC1.annotate(
        r"rs402620672 (OAR18:11.40 Mb, $P = 1.32\times 10^{-11}$)",
        xy=(gx1, hit1["mlogp"]), xytext=(gx1 - 1.42e9, 10.1),
        fontsize=7.4, fontweight="bold", color="#9B2C32",
        arrowprops={"arrowstyle": "->", "color": "#9B2C32", "lw": 0.85},
    )
    panel_letter(axC1, "c", x=-0.12, y=1.10)

    axC2 = fig.add_subplot(gsM[1, 0])
    d2 = man[man["model"] == "mvlmm_ewe_thorax"].copy()
    d2["mlogp"] = -np.log10(np.clip(d2["p_wald"].to_numpy(dtype=float), 1e-300, 1.0))
    offs2, _ = draw_nc_manhattan(
        axC2, d2, "chr", "ps", "mlogp",
        thresh=-np.log10(5e-8), solid_thresh=4.0, show_xticks=True,
    )
    axC2.set_ylim(0, 10.6)
    axC2.set_ylabel(r"$-\log_{10}(P)$")
    axC2.set_title("mvLMM ewe thorax (CG + CD + BW)", loc="left", fontsize=8.6, fontweight="bold", pad=3)
    hit2 = d2[d2["rs"] == "Affx-281248846"].iloc[0]
    gx2 = offs2[18] + hit2["ps"]
    axC2.annotate(
        r"rs402620672 ($P = 2.22\times 10^{-9}$)",
        xy=(gx2, hit2["mlogp"]), xytext=(gx2 - 1.08e9, 8.6),
        fontsize=7.4, fontweight="bold", color="#3B6E9C",
        arrowprops={"arrowstyle": "->", "color": "#3B6E9C", "lw": 0.85},
    )

    # d. NC Fig 7d style dual-series QQ plot (coral & teal)
    axD = fig.add_subplot(gs[1, 1])
    def expand_qq_pvals(sub_df):
        p_hi = sub_df.loc[sub_df["p_wald"] < 1e-3, "p_wald"].to_numpy(dtype=float)
        p_bg = sub_df.loc[sub_df["p_wald"] >= 1e-3, "p_wald"].to_numpy(dtype=float)
        return np.concatenate([p_hi, np.repeat(p_bg, 20)])

    draw_nc_qq(axD, [
        (expand_qq_pvals(d1), r"ewe_CG adj. BW ($\lambda_{\mathrm{GC}}$ = 1.044)", QQ_CORAL),
        (expand_qq_pvals(d2), r"mvLMM ewe thorax ($\lambda_{\mathrm{GC}}$ = 1.055)", QQ_TEAL),
    ])
    axD.text(
        0.04, 0.68,
        "Additional genome-wide #1 hits:\n"
        r"• CG gain 0–3m: $\it{SLCO3A1}$ ($P = 7.60\times 10^{-8}$)" + "\n"
        r"• mvLMM lamb 3m: $\it{SLCO3A1}$ ($P = 9.95\times 10^{-8}$)" + "\n"
        r"• BW gain 0–3m: $\it{LBP/BPI}$ ($P = 5.81\times 10^{-7}$)",
        transform=axD.transAxes, fontsize=7.4, color="#333333",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F8F9FA", "ec": "#D5D8DC", "lw": 0.7},
    )
    panel_letter(axD, "d", x=-0.13, y=1.02)

    fig.align_ylabels([axA, axC1, axC2])
    fig.align_ylabels([axB, axD])
    fig.savefig(OUT / "Fig2_genetic_arch_gwas_qq.png", bbox_inches="tight")
    fig.savefig(OUT / "Fig2_genetic_arch_gwas_qq.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig2_genetic_arch_gwas_qq.{png,pdf}")


def make_fig5():
    ihs = pd.read_csv(BDIR / "ihs_MAIN_50kb_windows.tsv", sep="\t")
    fst_hu = pd.read_csv(BDIR / "fst_MAIN_vs_HU.windowed.weir.fst", sep="\t")
    fst_ef = pd.read_csv(BDIR / "fst_MAIN_vs_EF.windowed.weir.fst", sep="\t")
    xp_hu = pd.read_csv(BDIR / "xpehh_MAIN_vs_HU_50kb.tsv", sep="\t")

    fst_hu["val"] = np.clip(fst_hu["WEIGHTED_FST"], 0, None)
    fst_ef["val"] = np.clip(fst_ef["WEIGHTED_FST"], 0, None)

    fig, axes = plt.subplots(4, 1, figsize=(11.4, 9.0), gridspec_kw={"hspace": 0.34})

    specs = [
        (axes[0], "a", ihs, "chr", "win", "mean_abs_ihs", r"Mongolian within-breed $|iHS|$", r"Mean $|iHS|$", False, 1.75, (0.0, 4.15)),
        (axes[1], "b", fst_hu, "CHROM", "BIN_START", "val", r"Mongolian vs. Hu ($F_{\mathrm{ST}}$)", r"Weighted $F_{\mathrm{ST}}$", False, 0.085, (-0.01, 0.56)),
        (axes[2], "c", xp_hu, "chr", "win", "mean_xpehh", r"Mongolian vs. Hu (XP-EHH; negative = Hu sweep)", "Mean XP-EHH", True, 2.0, (-7.2, 6.2)),
        (axes[3], "d", fst_ef, "CHROM", "BIN_START", "val", r"Mongolian vs. East Friesian ($F_{\mathrm{ST}}$)", r"Weighted $F_{\mathrm{ST}}$", False, 0.42, (-0.02, 1.15)),
    ]

    highlights = [
        (r"$\it{BMPR1B}$ ($\it{FecB}$)", 6, 29382188, "#C45B4D"),
        (r"OAR18:11.40 Mb ($\it{ewe\_CG}$)", 18, 11397385, "#4A81B0"),
        (r"$\it{SLCO3A1}$ ($\it{CG\_3m}$)", 18, 14289132, "#4F9D69"),
        (r"$\it{LBP/BPI}$ ($\it{BW}$)", 13, 66811533, "#7E6EA8"),
    ]

    for idx, (ax, let, df, ccol, pcol, vcol, tag, ylab, two_s, sthresh, ylims) in enumerate(specs):
        q99 = float(np.nanquantile(df[vcol], 0.99))
        q01 = float(np.nanquantile(df[vcol], 0.01)) if two_s else None
        offs, _ = draw_nc_manhattan(
            ax, df, ccol, pcol, vcol,
            thresh=q99, thresh2=q01 if two_s else None,
            solid_thresh=sthresh, two_sided=two_s,
            show_xticks=(idx == 3),
        )
        if two_s:
            ax.axhline(0, color="#999999", lw=0.6, zorder=1)
        ax.set_ylim(*ylims)
        ax.set_ylabel(ylab)
        # Put titles & thresholds CLEANLY OUTSIDE TOP AXIS -> ZERO overlap with dots!
        ax.set_title(tag, loc="left", fontsize=8.8, fontweight="bold", pad=5)
        thr_txt = f"Top/bottom 1% ({q99:.2f} / {q01:.2f})" if two_s else f"99th percentile ({q99:.3f})"
        ax.text(1.0, 1.04, thr_txt, transform=ax.transAxes, fontsize=7.6, color="#444444", ha="right", va="bottom")
        panel_letter(ax, let, x=-0.055, y=1.04)

        for lbl, ch, pos, hcol in highlights:
            gx = offs[ch] + pos
            ax.axvline(gx, color=hcol, lw=0.75, ls=":", alpha=0.65, zorder=1)
            sub_loc = df[(df[ccol] == ch) & (df[pcol].between(pos - 250000, pos + 250000))]
            if len(sub_loc):
                y_pt = float(sub_loc[vcol].min()) if (two_s and "FecB" in lbl) else float(sub_loc[vcol].max())
                ax.scatter([gx], [y_pt], s=44, c=hcol, edgecolors="black", linewidths=0.75, zorder=6)
                show_ann = (
                    (idx == 0 and "11.40" in lbl)
                    or (idx == 1 and "FecB" in lbl)
                    or (idx == 2 and "FecB" in lbl)
                    or (idx == 3 and "SLCO3A1" in lbl)
                )
                if show_ann:
                    if idx == 0:
                        y_txt, x_off = 3.65, -2.6e8
                    elif idx == 1:
                        y_txt, x_off = 0.44, 1.2e8
                    elif idx == 2:
                        y_txt, x_off = -6.45, 1.2e8
                    else:
                        y_txt, x_off = 0.99, -2.4e8
                    ax.annotate(
                        f"{lbl} ({y_pt:.3f})", xy=(gx, y_pt), xytext=(gx + x_off, y_txt),
                        fontsize=7.6, fontweight="bold", color=hcol, zorder=8,
                        arrowprops={"arrowstyle": "->", "color": hcol, "lw": 0.9},
                        bbox={"boxstyle": "round,pad=0.18", "fc": (1, 1, 1, 0.95), "ec": "none"},
                    )

    fig.align_ylabels(axes)
    axes[-1].set_xlabel("Ovine Autosome (OAR1–OAR26, Oar_v3.1)")
    fig.savefig(OUT / "Fig5_selection_signatures.png", bbox_inches="tight")
    fig.savefig(OUT / "Fig5_selection_signatures.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig5_selection_signatures.{png,pdf}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig5()
