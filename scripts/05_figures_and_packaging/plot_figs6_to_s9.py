#!/usr/bin/env python3
"""
Generate new GSE Precision-Revision Supplementary Figures S6-S9 in exact NC 2026 aesthetic:
- FigS6_leave_one_family_out.{png,pdf}: LOFO sensitivity across ewe kinship clusters & 5 lamb sire families
- FigS7_cluster_bootstrap.{png,pdf}: 1,000x Family-Cluster Bootstrap beta & PVE distributions + 95% CIs
- FigS8_longitudinal_snpxage.{png,pdf}: ANCOVA & Kronecker Repeated-Measures SNP x Age interaction profiles (138 lambs x 3 ages)
- FigS9_susie_finemapping.{png,pdf}: SuSiE IBSS PIP, 95% Credible Sets, Conditional GWAS & Mongolian LD across all 3 regions
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nc2026_style import apply_nc2026_rc, panel_letter

ROOT = Path("/Users/cccu/Documents/Mongolia Sheep GWAS")
ENH = ROOT / "15 GWAS_投稿增强"
LOC = ENH / "07_gse_revision_stats"
REM = ENH / "hnaicc_results/gse_revision"
OUT = ENH / "06_nc2026_figures"
OUT.mkdir(parents=True, exist_ok=True)

apply_nc2026_rc()


def make_figs6():
    df = pd.read_csv(LOC / "leave_one_family_out.tsv", sep="\t")
    panels = [
        ("ewe_CG", "OAR18:11.40 Mb (rs402620672)\nAdult ewe chest girth (cm)", "#4A81B0"),
        ("ewe_CG_adj_BW", "OAR18:11.40 Mb (rs402620672)\nEwe CG adjusted for BW (cm)", "#C45B4D"),
        ("CG_3m", "OAR18:14.29 Mb (SLCO3A1)\n3-month lamb chest girth (cm)", "#4F9D69"),
        ("BW_3m", "OAR13:66.81 Mb (LBP/BPI)\n3-month lamb body weight (kg)", "#7E5AA2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2))
    plt.subplots_adjust(hspace=0.38, wspace=0.40)
    for idx, (tr, title, col) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        sub = df[df["trait"] == tr].copy().reset_index(drop=True)
        y = np.arange(len(sub))[::-1]
        base_b = float(sub.loc[0, "beta"])
        ax.axvline(base_b, color=col, ls="--", lw=1.0, alpha=0.8)
        ax.axvline(0.0, color="#999999", ls=":", lw=0.8)
        for ri, r in sub.iterrows():
            yi = y[ri]
            is_base = (ri == 0)
            ax.errorbar(
                r["beta"], yi, xerr=1.96 * r["se"],
                fmt="D" if is_base else "o",
                color="#222222" if is_base else col,
                mfc="#222222" if is_base else col,
                capsize=2.6, ms=5.0 if is_base else 4.5, lw=1.3 if is_base else 1.1,
            )
            p_str = f"P = {r['p']:.1e}"
            x_txt = r["ci95_hi"] + (0.04 * (sub["ci95_hi"].max() - min(0, sub["ci95_lo"].min())))
            ax.text(x_txt, yi, p_str, va="center", ha="left", fontsize=6.8, color="#333333")
        lbls = [
            "Full sample" if r["n_excluded"] == 0 else f"Excl. {r['excluded_family']} (n={r['n_remaining']})"
            for _, r in sub.iterrows()
        ]
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=7.2)
        lo_x = min(0.0, sub["ci95_lo"].min()) - 0.5
        hi_x = sub["ci95_hi"].max() + 0.38 * (sub["ci95_hi"].max() - lo_x)
        ax.set_xlim(lo_x, hi_x)
        ax.set_xlabel(r"Allelic effect $\beta \pm 95\%$ CI")
        ax.set_title(title, fontsize=8.4, fontweight="bold", loc="left", pad=4)
        panel_letter(ax, chr(ord("a") + idx), x=-0.34, y=1.08)
    fig.savefig(OUT / "FigS6_leave_one_family_out.png", bbox_inches="tight")
    fig.savefig(OUT / "FigS6_leave_one_family_out.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved FigS6_leave_one_family_out.{png,pdf}")


def make_figs7():
    df = pd.read_csv(LOC / "bootstrap_effect_stability.tsv", sep="\t").set_index("trait")
    npz = np.load(LOC / "bootstrap_distributions.npz")
    panels = [
        ("ewe_CG", "ewe_CG (rs402620672, cm)", "#4A81B0"),
        ("ewe_CG_adj_BW", "ewe_CG adj. BW (rs402620672, cm)", "#C45B4D"),
        ("CG_3m", "CG_3m (SLCO3A1, cm)", "#4F9D69"),
        ("BW_3m", "BW_3m (LBP/BPI, kg)", "#7E5AA2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.8))
    plt.subplots_adjust(hspace=0.36, wspace=0.28)
    for idx, (tr, title, col) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        r = df.loc[tr]
        cl_b = npz[f"{tr}_cl_beta"]
        ind_b = npz[f"{tr}_ind_beta"]
        ax.hist(cl_b, bins=32, density=True, color=col, alpha=0.48, edgecolor="white", label=f"Family-cluster bootstrap (K={int(r['n_clusters'])})")
        ax.hist(ind_b, bins=32, density=True, histtype="step", color="#222222", lw=1.1, ls="--", label="Individual bootstrap")
        ax.axvline(r["lmm_beta"], color="#B22222", lw=1.6, label=f"Full LMM β = {r['lmm_beta']:.2f}")
        ax.axvline(0.0, color="#666666", ls=":", lw=0.9)
        ax.axvspan(r["cl_boot_beta_ci95_lo"], r["cl_boot_beta_ci95_hi"], color=col, alpha=0.14)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.25)
        ax.text(
            0.03, 0.95,
            f"Cluster 95% CI: [{r['cl_boot_beta_ci95_lo']:.2f}, {r['cl_boot_beta_ci95_hi']:.2f}]\n"
            f"PVE 95% CI: [{r['cl_boot_pve_ci95_lo']*100:.1f}%, {r['cl_boot_pve_ci95_hi']*100:.1f}%]\n"
            f"Same direction: {r['cl_boot_same_dir_frac']*100:.1f}%",
            transform=ax.transAxes, va="top", fontsize=7.1,
            bbox={"boxstyle": "round,pad=0.25", "fc": (1, 1, 1, 0.90), "ec": "#D5D8DC", "lw": 0.6},
        )
        ax.set_xlabel(r"Bootstrap allelic effect ($\beta$)")
        ax.set_ylabel("Density")
        ax.set_title(title, fontsize=8.4, fontweight="bold", loc="left", pad=4)
        ax.legend(loc="upper right", frameon=False, fontsize=6.7)
        panel_letter(ax, chr(ord("a") + idx), x=-0.13, y=1.06)
    fig.savefig(OUT / "FigS7_cluster_bootstrap.png", bbox_inches="tight")
    fig.savefig(OUT / "FigS7_cluster_bootstrap.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved FigS7_cluster_bootstrap.{png,pdf}")


def make_figs8():
    sxa = pd.read_csv(LOC / "longitudinal_snpxage_mixed_model.tsv", sep="\t")
    anc = pd.read_csv(LOC / "longitudinal_ancova_lmm.tsv", sep="\t")

    fig = plt.figure(figsize=(11.0, 6.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.1, 1.0], hspace=0.40, wspace=0.30)

    # Top row (a, b): Age-specific allelic slopes from Kronecker Repeated-Measures SNP x Age Mixed Model
    specs = [
        ("OAR18:14.29Mb (SLCO3A1, rs407051327)", "CG_0m_3m_6m", "SLCO3A1 (rs407051327) on lamb chest girth", "Allelic effect on CG (cm)", "#4F9D69"),
        ("OAR13:66.81Mb (LBP/BPI, rs401562393)", "BW_0m_3m_6m", "LBP/BPI (rs401562393) on lamb body weight", "Allelic effect on BW (kg)", "#7E5AA2"),
    ]
    for i, (loc_n, ser, title, ylab, col) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i])
        r = sxa[(sxa["locus"] == loc_n) & (sxa["trait_series"] == ser)].iloc[0]
        # Marginal slopes at 0m, 3m, 6m (approximate SEs using baseline + interaction)
        ages = [0, 3, 6]
        b0 = r["beta_0m"]
        b3 = b0 + r["beta_int_3m_vs_0m"]
        b6 = b0 + r["beta_int_6m_vs_0m"]
        se0 = r["se_0m"]
        se3 = r["se_int_3m"]
        se6 = r["se_int_6m"]
        ax.axhline(0, color="#888888", ls="--", lw=0.85)
        ax.errorbar(ages, [b0, b3, b6], yerr=[1.96 * se0, 1.96 * se3, 1.96 * se6],
                    fmt="o-", color=col, mfc=col, ms=6.2, lw=1.8, capsize=3.5)
        ax.set_xticks(ages)
        ax.set_xticklabels(["Birth (0m)", "Weaning (3m)", "Post-weaning (6m)"], fontsize=8.0)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=4)
        # Generous vertical breathing room so stats box never touches error bars
        vals_lo = min(b0 - 1.96 * se0, b3 - 1.96 * se3, b6 - 1.96 * se6, 0.0)
        vals_hi = max(b0 + 1.96 * se0, b3 + 1.96 * se3, b6 + 1.96 * se6, 0.0)
        span = vals_hi - vals_lo
        if i == 0:
            ax.set_ylim(vals_lo - 0.14 * span, vals_hi + 0.44 * span)
            box_x, box_y, va_b = 0.03, 0.96, "top"
        else:
            ax.set_ylim(vals_lo - 0.48 * span, vals_hi + 0.18 * span)
            box_x, box_y, va_b = 0.03, 0.05, "bottom"
        ax.text(
            box_x, box_y,
            f"Omnibus SNP×Age (2-df) P = {r['omnibus_snpxage_p']:.2e}\n"
            f"Δ(3m−0m) = {r['beta_int_3m_vs_0m']:+.2f} (P = {r['p_int_3m_vs_0m']:.2e})\n"
            f"Δ(6m−3m) = {r['beta_int_6m_vs_3m']:+.2f} (P = {r['p_int_6m_vs_3m']:.3g})",
            transform=ax.transAxes, va=va_b, fontsize=7.1,
            bbox={"boxstyle": "round,pad=0.24", "fc": (1, 1, 1, 0.94), "ec": "#D5D8DC", "lw": 0.65},
        )
        panel_letter(ax, chr(ord("a") + i), x=-0.14, y=1.08)

    # Bottom row (c): Baseline-adjusted ANCOVA LMM forest comparison across all 3 loci
    axC = fig.add_subplot(gs[1, :])
    anc_show = anc.iloc[[0, 1, 3, 4, 5, 6, 7]].reset_index(drop=True)
    y = np.arange(len(anc_show))[::-1]
    cols_map = {
        "OAR18:14.29Mb (SLCO3A1, rs407051327)": "#4F9D69",
        "OAR13:66.81Mb (LBP/BPI, rs401562393)": "#7E5AA2",
        "OAR18:11.40Mb (rs402620672)": "#4A81B0",
    }
    axC.axvline(0, color="#222222", ls="--", lw=0.85)
    for ri, r in anc_show.iterrows():
        c = cols_map[r["locus"]]
        axC.errorbar(r["ancova_beta"], y[ri], xerr=1.96 * r["ancova_se"],
                     fmt="s", color=c, ms=5.0, lw=1.25, capsize=2.8)
        axC.text(14.0, y[ri], f"β = {r['ancova_beta']:+.2f} ± {r['ancova_se']:.2f}, P = {r['ancova_p']:.2e}",
                 va="center", ha="right", fontsize=7.2, color="#222222")
    lbls_c = [f"{r['locus'].split(' (')[1].rstrip(')')}: {r['outcome']} | {r['baseline_cov']}" for _, r in anc_show.iterrows()]
    axC.set_yticks(y)
    axC.set_yticklabels(lbls_c, fontsize=7.5)
    axC.set_xlim(-4.6, 14.3)
    axC.set_xlabel(r"Baseline-adjusted ANCOVA LMM allelic effect ($\beta \pm 95\%$ CI; cm for CG, kg for BW)")
    axC.set_title("Baseline-adjusted ANCOVA sensitivity (n = 138–139 lambs; adult ewe locus rs402620672 shown as juvenile negative control)",
                  fontsize=8.3, fontweight="bold", loc="left", pad=4)
    panel_letter(axC, "c", x=-0.16, y=1.10)

    fig.savefig(OUT / "FigS8_longitudinal_snpxage.png", bbox_inches="tight")
    fig.savefig(OUT / "FigS8_longitudinal_snpxage.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved FigS8_longitudinal_snpxage.{png,pdf}")


def make_figs9():
    snp_path = REM / "susie_finemapping_snps.tsv"
    cs_path = REM / "susie_credible_sets_summary.tsv"
    cond_path = REM / "conditional_gwas_summary.tsv"
    if not snp_path.exists():
        print("Skipping FigS9 (SuSiE results not yet synced).")
        return
    snps = pd.read_csv(snp_path, sep="\t")
    cs = pd.read_csv(cs_path, sep="\t") if cs_path.exists() and cs_path.stat().st_size > 10 else pd.DataFrame()
    cond = pd.read_csv(cond_path, sep="\t").set_index("label")

    panels = [
        ("OAR18_11.65Mb_ewe_CG_adj_BW", "OAR18:11.65 Mb (ewe_CG adj. BW)", "OAR18 (Mb, ARS-UI_Ramb_v2.0)"),
        ("OAR18_14.51Mb_SLCO3A1_CG_3m", "OAR18:14.51 Mb (SLCO3A1, CG_3m)", "OAR18 (Mb, ARS-UI_Ramb_v2.0)"),
        ("OAR13_67.21Mb_LBP_BPI_BW_3m", "OAR13:67.21 Mb (LBP/BPI, BW_3m)", "OAR13 (Mb, ARS-UI_Ramb_v2.0)"),
    ]
    fig = plt.figure(figsize=(11.4, 7.6))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.1, 1.0, 0.9], hspace=0.14, wspace=0.28)

    for ci, (lbl, title, xlab) in enumerate(panels):
        sub = snps[snps["label"] == lbl].copy()
        sub["mb"] = sub["pos"] / 1e6
        sub["mlogp"] = -np.log10(np.clip(sub["p_marginal"].to_numpy(float), 1e-300, 1.0))
        sub["mlogp_cond"] = -np.log10(np.clip(sub["p_cond"].to_numpy(float), 1e-300, 1.0))
        c_row = cond.loc[lbl]
        cs_sub = cs[cs["label"] == lbl] if len(cs) else pd.DataFrame()

        # Row 0: Marginal -log10(P) colored by MONGOLIAN imputed LD r^2
        ax0 = fig.add_subplot(gs[0, ci])
        r2v = sub["r2_main_lead"].to_numpy(float)
        cols = np.where(r2v >= 0.8, "#C44536",
               np.where(r2v >= 0.6, "#DF9A57",
               np.where(r2v >= 0.4, "#57B482",
               np.where(r2v >= 0.2, "#4A81B0", "#C5CDD6"))))
        order = np.argsort(r2v)
        ax0.scatter(sub["mb"].to_numpy()[order], sub["mlogp"].to_numpy()[order], s=14, c=cols[order], alpha=0.9, edgecolors="none")
        ax0.axhline(-np.log10(5e-8), color="#222222", ls="--", lw=0.75)
        ax0.tick_params(labelbottom=False)
        ax0.set_ylim(0, max(sub["mlogp"].max() * 1.28, 8.5))
        if ci == 0:
            ax0.set_ylabel(r"Marginal $-\log_{10}(P)$", fontsize=7.8)
            patches = [
                Patch(color="#C44536", label=r"$r^2\geq 0.8$"),
                Patch(color="#DF9A57", label="0.6–0.8"),
                Patch(color="#57B482", label="0.4–0.6"),
                Patch(color="#4A81B0", label="0.2–0.4"),
            ]
            ax0.legend(handles=patches, title="Mongolian LD", loc="upper left", frameon=False, fontsize=6.3, title_fontsize=6.6)
        ax0.set_title(title, fontsize=8.2, fontweight="bold", loc="left", pad=4)
        panel_letter(ax0, chr(ord("a") + ci), x=-0.16, y=1.08)

        # Row 1: SuSiE PIP & 95% Credible Set highlight
        ax1 = fig.add_subplot(gs[1, ci], sharex=ax0)
        in_cs = sub["susie_cs"] > 0
        ax1.scatter(sub.loc[~in_cs, "mb"], sub.loc[~in_cs, "susie_pip"], s=10, c="#B8C2CC", alpha=0.7, edgecolors="none")
        if in_cs.any():
            ax1.scatter(sub.loc[in_cs, "mb"], sub.loc[in_cs, "susie_pip"], s=24, c="#C44536", edgecolors="#111111", lw=0.5, zorder=5)
        ax1.set_ylim(-0.04, max(0.35, sub["susie_pip"].max() * 1.35))
        ax1.tick_params(labelbottom=False)
        if ci == 0:
            ax1.set_ylabel("SuSiE PIP", fontsize=7.8)
        if len(cs_sub):
            r_cs = cs_sub.iloc[0]
            txt = f"95% CS: {int(r_cs['cs_size'])} SNPs ({r_cs['cs_span_kb']:.1f} kb)\nmin |r| = {r_cs['min_abs_r']:.2f}, top PIP = {r_cs['max_pip_in_cs']:.2f}"
        else:
            txt = f"No purity-passing 95% CS\n(top PIP = {sub['susie_pip'].max():.2f})"
        ax1.text(0.03, 0.93, txt, transform=ax1.transAxes, va="top", fontsize=6.7, fontweight="bold", color="#9B2C32",
                 bbox={"boxstyle": "round,pad=0.20", "fc": (1, 1, 1, 0.90), "ec": "none"})

        # Row 2: Conditional GWAS (conditioning on lead imputed SNP)
        ax2 = fig.add_subplot(gs[2, ci], sharex=ax0)
        ax2.scatter(sub["mb"], sub["mlogp_cond"], s=11, c="#4A81B0", alpha=0.75, edgecolors="none")
        ax2.axhline(4.0, color="#666666", ls=":", lw=0.8)
        ax2.set_ylim(0, max(5.2, sub["mlogp_cond"].max() * 1.25))
        ax2.set_xlabel(xlab, fontsize=7.8)
        if ci == 0:
            ax2.set_ylabel(r"Cond. $-\log_{10}(P)$", fontsize=7.8)
        ax2.text(0.03, 0.92, f"Cond. min P = {c_row['cond_min_p']:.2e}\n({int(c_row['n_independent_signals'])} signal)",
                 transform=ax2.transAxes, va="top", fontsize=6.7, color="#1F2933",
                 bbox={"boxstyle": "round,pad=0.18", "fc": (1, 1, 1, 0.90), "ec": "none"})

    fig.savefig(OUT / "FigS9_susie_finemapping.png", bbox_inches="tight")
    fig.savefig(OUT / "FigS9_susie_finemapping.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved FigS9_susie_finemapping.{png,pdf}")


if __name__ == "__main__":
    make_figs6()
    make_figs7()
    make_figs8()
    make_figs9()
