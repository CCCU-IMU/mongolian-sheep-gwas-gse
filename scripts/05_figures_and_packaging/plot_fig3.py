"""Redraw Figure 3 in NC 2026 Fig. 7 + NSR 2025 Fig. 5 compact magazine style:
a. NC Fig. 7a-style 6-panel genotype-phenotype jitter + white mean-SE box + thick black mean bar
b-d. Compact stacked LocusZoom panels with Hu300 WGS LD, RefSeq gene tracks, and nearby SV markers
     (Panel c includes stacked SheepGTEx SLCO3A1 Kidney cis-eQTL track)
e. NSR Fig. 5f-style GWAS vs eQTL -log10(P) scatter (PP.H2 = 0.881, PP.H4 = 0.063)
f. Compact NC-style Cross-Breed External Validation Forest Plot (Mongolian vs Hu 300 WGS vs Meta)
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
    apply_nc2026_rc, panel_letter, draw_nc_geno_box, GENO_COLS,
)

ROOT = Path("/Users/cccu/Documents/Mongolia Sheep GWAS")
BASE = ROOT / "15 GWAS_投稿增强"
ADIR = BASE / "hnaicc_results" / "jobA_hu300"
IDIR = BASE / "hnaicc_results" / "jobA_impute_coloc"
OUT = BASE / "06_nc2026_figures"
OUT.mkdir(parents=True, exist_ok=True)

apply_nc2026_rc()


def read_snp_dosages(prefix: Path, marker_ids: list):
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None,
                      names=["chr", "id", "cm", "pos", "a1", "a2"])
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str,
                      names=["fid", "iid", "pid", "mid", "sex", "ph"])
    bed = np.fromfile(prefix.with_suffix(".bed"), dtype=np.uint8)
    assert bed[:3].tolist() == [108, 27, 1]
    n_ind = len(fam)
    n_snp = len(bim)
    b_per_snp = (n_ind + 3) // 4
    packed = bed[3:].reshape(n_snp, b_per_snp)

    res = pd.DataFrame({"IID": fam["iid"]})
    meta = {}
    for mid in marker_ids:
        idx = int(bim.index[bim["id"] == mid][0])
        row_b = packed[idx]
        codes = ((row_b[:, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3).reshape(-1)[:n_ind]
        # PLINK bed: 0=hom A1 (2 A1), 1=missing, 2=het (1 A1), 3=hom A2 (0 A1)
        dos = np.array([2.0, np.nan, 1.0, 0.0])[codes]
        res[mid] = dos
        r = bim.iloc[idx]
        meta[mid] = (str(r["a1"]).upper(), str(r["a2"]).upper())
    return res, meta


def load_ld_map(ld_path: Path):
    if not ld_path.exists():
        return {}
    df = pd.read_csv(ld_path, sep=r"\s+")
    return dict(zip(df["BP_B"].astype(int), df["R2"].astype(float)))


def color_by_r2(r2_vals):
    cols = []
    for r in r2_vals:
        if r >= 0.8:
            cols.append("#C44536")
        elif r >= 0.6:
            cols.append("#DF9A57")
        elif r >= 0.4:
            cols.append("#57B482")
        elif r >= 0.2:
            cols.append("#4A81B0")
        else:
            cols.append("#C5CDD6")
    return cols


def draw_gene_sv_track(ax, lo_mb: float, hi_mb: float, genes: list, sv_sub: pd.DataFrame):
    ax.set_xlim(lo_mb, hi_mb)
    ax.set_ylim(-0.18, 1.38)
    # Draw RefSeq genes (arrows/bars with clean non-overlapping rows)
    for row_i, (gname, start_mb, end_mb, strand, is_focus) in enumerate(genes):
        y = 0.88 if row_i % 2 == 0 else 0.32
        col = "#C44536" if is_focus else "#4A81B0"
        w = max(end_mb - start_mb, 0.015)
        rect = Rectangle((start_mb, y - 0.10), w, 0.20, facecolor=col, edgecolor="#222222", lw=0.5, alpha=0.9)
        ax.add_patch(rect)
        arr = "→" if strand == "+" else "←"
        vis_start = max(start_mb, lo_mb)
        vis_end = min(end_mb, hi_mb)
        mid = (vis_start + vis_end) / 2.0
        if vis_end > vis_start and (lo_mb + 0.03 <= mid <= hi_mb - 0.03):
            ax.text(mid, y + 0.14, f"{gname} {arr}", ha="center", va="bottom",
                    fontsize=6.1, style="italic", fontweight="bold" if is_focus else "normal",
                    color="#1F2933")
    # Draw SV ticks along bottom y=0.0
    if not sv_sub.empty:
        ax.scatter(sv_sub["pos"] / 1e6, np.zeros(len(sv_sub)), marker="|", s=42, c="#222222", lw=0.95, zorder=5)
        close = sv_sub[sv_sub["dist_bp"] <= 5000]
        if not close.empty:
            ax.scatter(close["pos"] / 1e6, np.zeros(len(close)), marker="|", s=66, c="#C44536", lw=1.5, zorder=6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def draw_locus_top(ax, assoc_path: Path, chrom: int, peak_pos: int, win_mb: float,
                   ld_map: dict, chip_pos: int, lead_note: str, show_ld_leg: bool = False,
                   ld_title: str = "Mongolian LD"):
    df = pd.read_csv(assoc_path, sep="\t")
    lo = peak_pos - int(win_mb * 1e6)
    hi = peak_pos + int(win_mb * 1e6)
    sub = df[(df["chr"] == chrom) & (df["ps"].between(lo, hi))].copy()
    sub["mb"] = sub["ps"] / 1e6
    sub["mlogp"] = -np.log10(np.clip(sub["p_wald"].to_numpy(dtype=float), 1e-300, 1.0))
    sub["r2"] = sub["ps"].map(lambda p: 1.0 if p == chip_pos else ld_map.get(int(p), 0.0))
    sub = sub.sort_values("r2")
    bg = sub[sub["r2"] < 0.2]
    fg = sub[sub["r2"] >= 0.2]
    if len(bg):
        ax.scatter(bg["mb"], bg["mlogp"], s=7.0, facecolors="none", edgecolors="#B8C2CC",
                   linewidths=0.45, alpha=0.72, rasterized=True, zorder=2)
    if len(fg):
        ax.scatter(fg["mb"], fg["mlogp"], s=14.0, c=color_by_r2(fg["r2"].to_numpy()),
                   edgecolors="none", alpha=0.92, zorder=3)

    ch_row = sub[sub["ps"] == chip_pos]
    top_row = sub.loc[sub["p_wald"].idxmin()]
    same_top = (not ch_row.empty) and (abs(float(top_row["p_wald"]) - float(ch_row.iloc[0]["p_wald"])) <= 1e-15)
    lx = float(ch_row.iloc[0]["mb"]) if same_top else float(top_row["mb"])
    ly = float(ch_row.iloc[0]["mlogp"]) if same_top else float(top_row["mlogp"])
    ax.scatter([lx], [ly], marker="D", s=40, c="#7E4EA8", edgecolors="black", linewidths=0.7, zorder=6)
    if (not same_top) and (not ch_row.empty):
        cr = ch_row.iloc[0]
        ax.scatter([cr["mb"]], [cr["mlogp"]], marker="^", s=34, c="#DF9A57", edgecolors="black", linewidths=0.65, zorder=5)

    ax.axhline(-np.log10(5e-8), color="#222222", ls="--", lw=0.8)
    ax.set_xlim(lo / 1e6, hi / 1e6)
    ax.set_ylim(0, max(sub["mlogp"].max() * 1.48, 10.8))
    ax.set_xticks([])
    ax.set_ylabel(r"$-\log_{10}(P)$", fontsize=8.0)
    ax.text(0.02, 0.96, lead_note, transform=ax.transAxes, fontsize=6.7, fontweight="bold", va="top")

    if show_ld_leg:
        patches = [
            Patch(color="#C44536", label=r"$r^2\geq 0.8$"),
            Patch(color="#DF9A57", label="0.6–0.8"),
            Patch(color="#57B482", label="0.4–0.6"),
            Patch(color="#4A81B0", label="0.2–0.4"),
            Patch(color="#C5CDD6", label="<0.2"),
        ]
        ax.legend(handles=patches, loc="upper right", ncol=1, fontsize=6.3, handlelength=0.9,
                  handletextpad=0.4, labelspacing=0.22, title=ld_title, title_fontsize=6.6)
    return lo / 1e6, hi / 1e6


def main():
    # Load Mongolian individual genotypes + phenotypes for NC Fig. 7a row
    markers = ["Affx-281248846", "Affx-281082511", "Affx-281259262"]
    dos, gmeta = read_snp_dosages(ROOT / "8 整理数据/genotype/main_qc", markers)
    ph_ewe = pd.read_csv(ROOT / "8 整理数据/phenotype/pheno_ewe.tsv", sep="\t")
    der_ewe = pd.read_csv(BASE / "02_multitrait_pheno/derived_pheno_ewe.tsv", sep="\t")
    ph_lamb = pd.read_csv(ROOT / "8 整理数据/phenotype/pheno_lamb_growth.tsv", sep="\t")
    der_lamb = pd.read_csv(BASE / "02_multitrait_pheno/derived_pheno_lamb.tsv", sep="\t")

    ewe_m = dos.merge(ph_ewe, on="IID").merge(der_ewe[["IID", "ewe_CG_adj_BW"]], on="IID", how="left")
    lamb_m = dos.merge(ph_lamb, on="IID").merge(
        der_lamb[["IID", "CG_gain_0_3m", "CG_gain_3_6m", "BW_gain_0_3m"]], on="IID", how="left"
    )

    sv = pd.read_csv(ADIR / "hu300_nearby_svs.tsv", sep="\t")
    rep = pd.read_csv(ADIR / "hu300_replication_and_meta.tsv", sep="\t")
    eqtl_slco = pd.read_csv(IDIR / "SLCO3A1_Kidney_coloc_snps.tsv", sep="\t")
    sf = pd.read_csv(BASE / "hnaicc_results" / "gse_revision" / "susie_finemapping_snps.tsv", sep="\t")
    ldp = pd.read_csv(BASE / "hnaicc_results" / "gse_revision" / "crossbreed_ld_phase_corr.tsv", sep="\t")

    def susie_ld_map(lbl: str):
        sub = sf[sf["label"] == lbl]
        return dict(zip(sub["pos"].astype(int), sub["r2_main_lead"].astype(float)))

    ld_ewe = susie_ld_map("OAR18_11.65Mb_ewe_CG_adj_BW")
    ld_cg3 = susie_ld_map("OAR18_14.51Mb_SLCO3A1_CG_3m")
    ld_bw = susie_ld_map("OAR13_67.21Mb_LBP_BPI_BW_3m")

    fig = plt.figure(figsize=(11.6, 10.2))
    gs_outer = GridSpec(3, 1, figure=fig, height_ratios=[0.78, 1.38, 0.92], hspace=0.40)

    # ===== ROW 1 (Panel a): Exact NC 2026 Fig. 7a 6-panel Genotype-Phenotype Jitter + Mean Bar =====
    gs_a = gs_outer[0].subgridspec(1, 6, wspace=0.40)
    box_specs = [
        (ewe_m, "Affx-281248846", "ewe_CG", "18:11652243 (rs402620672)", "Ewe chest girth (cm)"),
        (ewe_m, "Affx-281248846", "ewe_CG_adj_BW", "18:11652243 (rs402620672)", "Ewe CG adj. BW (cm)"),
        (lamb_m, "Affx-281082511", "CG_3m", "18:14510411 (SLCO3A1)", "3m chest girth (cm)"),
        (lamb_m, "Affx-281082511", "CG_gain_0_3m", "18:14510411 (SLCO3A1)", "0-3m CG gain (cm)"),
        (lamb_m, "Affx-281259262", "BW_3m", "13:67216297 (LBP/BPI)", "3m body weight (kg)"),
        (lamb_m, "Affx-281259262", "BW_gain_0_3m", "13:67216297 (LBP/BPI)", "0-3m BW gain (kg)"),
    ]
    for i, (df_m, mid, col, coord_lbl, trait_lbl) in enumerate(box_specs):
        ax = fig.add_subplot(gs_a[0, i])
        a1, a2 = gmeta[mid]
        sub = df_m[[mid, col]].dropna()
        # Order genotypes 0, 1, 2 (hom A2 -> het -> hom A1)
        g_vals = [sub.loc[sub[mid] == g, col].to_numpy() for g in [0.0, 1.0, 2.0]]
        g_lbls = [f"{a2}/{a2}\n({len(g_vals[0])})", f"{a2}/{a1}\n({len(g_vals[1])})", f"{a1}/{a1}\n({len(g_vals[2])})"]
        draw_nc_geno_box(
            ax, g_vals, g_lbls,
            [GENO_COLS[0], GENO_COLS[1], GENO_COLS[2]],
            point_size=11.0, box_width=0.46, seed=10 + i,
        )
        ax.tick_params(axis="x", rotation=0, labelsize=6.6, pad=2)
        ax.tick_params(axis="y", labelsize=7.2)
        ax.set_title(trait_lbl, fontsize=7.5, pad=3)
        ax.text(0.5, 1.15, coord_lbl, transform=ax.transAxes, fontsize=6.4,
                rotation=0, ha="center", va="bottom", color="#222222", fontweight="bold")
        if i == 0:
            ax.set_ylabel("Phenotype value", fontsize=8.0)
            panel_letter(ax, "a", x=-0.42, y=1.18)
    # Shared centered Genotype legend right below Row 1 (exact NC Fig. 7a style)
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GENO_COLS[0], ms=5.5, label="0/0 (Ref/Ref)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GENO_COLS[1], ms=5.5, label="0/1 (Het)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GENO_COLS[2], ms=5.5, label="1/1 (Alt/Alt)"),
    ]
    fig.legend(handles=leg_handles, title="Genotype", loc="center",
               bbox_to_anchor=(0.5, 0.674), ncol=4, frameon=False, fontsize=7.6, title_fontsize=7.8)

    # ===== ROW 2 (Panels b, c, d): Three Compact Stacked LocusZoom + Gene & SV Tracks =====
    gs_mid = gs_outer[1].subgridspec(1, 3, wspace=0.26)

    # Panel b: OAR18:11.65 Mb (ewe_CG)
    gs_b = gs_mid[0].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.06)
    axB1 = fig.add_subplot(gs_b[0, 0])
    lo_b, hi_b = draw_locus_top(
        axB1, IDIR / "imp_ewe_CG.assoc.txt", 18, 11652243, 0.50,
        ld_ewe, 11652243,
        r"$\it{ewe\_CG}$ imputed (OAR18:11.65 Mb)" + "\n" + "SuSiE 95% CS: 5 SNPs (2.0 kb, adj. BW)",
        show_ld_leg=True, ld_title="Mongolian LD",
    )
    axB1.annotate(
        "52-bp DEL (389 bp)\nMongolian WGS r²=0.20–0.23",
        xy=(11.651854, 0.45), xytext=(11.16, 4.7),
        fontsize=6.1, color="#C44536", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#C44536", "lw": 0.75},
        bbox={"boxstyle": "round,pad=0.16", "fc": (1, 1, 1, 0.92), "ec": "none"},
    )
    panel_letter(axB1, "b", x=-0.18, y=1.05)
    axB2 = fig.add_subplot(gs_b[1, 0])
    draw_gene_sv_track(
        axB2, lo_b, hi_b,
        [("MCTP2", 12.003, 12.272, "-", True)],
        sv[(sv["chrom"] == 18) & (sv["pos"].between(lo_b * 1e6, hi_b * 1e6))],
    )
    axB2.set_xlabel("OAR18 (Mb, ARS-UI_Ramb_v2.0)", fontsize=8.0)

    # Panel c: OAR18:14.51 Mb (SLCO3A1) - TRUE 3-TRACK STACKED (GWAS + Kidney eQTL + Gene/SV)!
    gs_c = gs_mid[1].subgridspec(3, 1, height_ratios=[2.2, 1.45, 0.95], hspace=0.07)
    axC1 = fig.add_subplot(gs_c[0, 0])
    lo_c, hi_c = draw_locus_top(
        axC1, IDIR / "imp_CG_3m.assoc.txt", 18, 14510411, 0.50,
        ld_cg3, 14510411,
        r"$\it{CG\_3m}$ imputed ($\it{SLCO3A1}$)" + "\n" + "SuSiE 95% CS: 18 SNPs (1.3 kb)",
    )
    panel_letter(axC1, "c", x=-0.18, y=1.06)

    axC2 = fig.add_subplot(gs_c[1, 0])
    esub = eqtl_slco[eqtl_slco["pos"].between(lo_c * 1e6, hi_c * 1e6)].copy()
    esub["mlogp"] = -np.log10(np.clip(esub["p_eqtl"].to_numpy(dtype=float), 1e-300, 1.0))
    axC2.scatter(esub["pos"] / 1e6, esub["mlogp"], s=9.0, c="#4BB39A", alpha=0.82, edgecolors="none")
    axC2.axvline(14.510345, color="#7E4EA8", ls=":", lw=0.8)
    axC2.axvline(14.552751, color="#2A9D8F", ls=":", lw=0.8)
    axC2.set_xlim(lo_c, hi_c)
    axC2.set_ylim(0, max(12.8, esub["mlogp"].max() * 1.15))
    axC2.set_xticks([])
    axC2.set_ylabel(r"eQTL $-\log_{10}P$", fontsize=7.6)
    axC2.text(0.02, 0.90, r"Kidney cis-eQTL ($\it{PP.H_4}=0.063$)", transform=axC2.transAxes,
              fontsize=6.9, color="#1D7A67", fontweight="bold", va="top")

    axC3 = fig.add_subplot(gs_c[2, 0])
    draw_gene_sv_track(
        axC3, lo_c, hi_c,
        [("ST8SIA2", 13.907, 14.025, "-", False),
         ("SLCO3A1", 14.256, 14.552, "-", True)],
        sv[(sv["chrom"] == 18) & (sv["pos"].between(lo_c * 1e6, hi_c * 1e6))],
    )
    axC3.set_xlabel("OAR18 (Mb, ARS-UI_Ramb_v2.0)", fontsize=8.0)

    # Panel d: OAR13:67.21 Mb (LBP/BPI, BW_3m)
    gs_d = gs_mid[2].subgridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.06)
    axD1 = fig.add_subplot(gs_d[0, 0])
    lo_d, hi_d = draw_locus_top(
        axD1, IDIR / "imp_BW_3m.assoc.txt", 13, 67216297, 0.50,
        ld_bw, 67216297,
        r"$\it{BW\_3m}$ imputed ($\it{LBP/BPI}$)" + "\n" + r"SNP×Age $P=2.8\times 10^{-12}$; broad LD",
    )
    panel_letter(axD1, "d", x=-0.18, y=1.04)
    axD2 = fig.add_subplot(gs_d[1, 0])
    draw_gene_sv_track(
        axD2, lo_d, hi_d,
        [("TGM2", 66.995, 67.029, "-", False),
         ("BPI", 67.159, 67.191, "+", True),
         ("LBP", 67.203, 67.241, "+", True),
         ("RALGAPB", 67.373, 67.466, "+", False),
         ("SLC32A1", 67.550, 67.554, "+", False)],
        sv[(sv["chrom"] == 13) & (sv["pos"].between(lo_d * 1e6, hi_d * 1e6))],
    )
    axD2.set_xlabel("OAR13 (Mb, ARS-UI_Ramb_v2.0)", fontsize=8.0)

    # ===== ROW 3 (Panels e, f, g): Coloc Scatter + Matched Cross-Breed Effect + LD Phase Decay =====
    gs_bot = gs_outer[2].subgridspec(1, 3, width_ratios=[0.95, 1.35, 1.05], wspace=0.40)

    # Panel e: NSR Fig. 5f-style Colocalization Scatter
    axE = fig.add_subplot(gs_bot[0, 0])
    gx = -np.log10(np.clip(eqtl_slco["p_gwas"].to_numpy(dtype=float), 1e-300, 1.0))
    ey = -np.log10(np.clip(eqtl_slco["p_eqtl"].to_numpy(dtype=float), 1e-300, 1.0))
    axE.scatter(gx, ey, s=15.0, c="#4BB39A", alpha=0.72, edgecolors="none", zorder=2)
    top_e = eqtl_slco.loc[eqtl_slco["SNP.PP.H4"].idxmax()]
    axE.scatter([-np.log10(top_e["p_gwas"])], [-np.log10(top_e["p_eqtl"])],
                marker="^", s=44, c="#3B6E9C", edgecolors="black", lw=0.6, zorder=4)
    axE.text(
        0.30, 0.95,
        r"$\it{SLCO3A1}$ Kidney (533 SNPs)" + "\n"
        r"$PP.\mathrm{H}_2 = 0.881$" + "\n"
        r"$PP.\mathrm{H}_3 = 0.056$" + "\n"
        r"$PP.\mathrm{H}_4 = 0.063$" + "\n"
        "(no colocalization)",
        transform=axE.transAxes, fontsize=6.7, va="top", color="#1F2933",
        bbox={"boxstyle": "round,pad=0.20", "fc": (1, 1, 1, 0.90), "ec": "none"},
    )
    axE.set_xlabel(r"Imputed $\it{CG\_3m}$ GWAS $-\log_{10}(P)$", fontsize=7.8)
    axE.set_ylabel(r"SheepGTEx eQTL $-\log_{10}(P)$", fontsize=7.8)
    panel_letter(axE, "e", x=-0.22, y=1.05)

    # Panel f: Cross-Breed Comparison (NO invalid lamb-vs-adult fixed-effect Meta!)
    axF = fig.add_subplot(gs_bot[0, 1])
    r_ewe = rep[(rep["hu_model"] == "hu300_ewe_CG") & (rep["disc_trait"] == "ewe_CG") & (rep["locus"] == "OAR18:11.40Mb")].iloc[0]
    r_slco = rep[(rep["hu_model"] == "hu300_ewe_CG") & (rep["disc_trait"] == "CG_3m") & (rep["locus"] == "OAR18:14.29Mb (SLCO3A1)")].iloc[0]
    r_lbp = rep[(rep["hu_model"] == "hu300_ewe_BW") & (rep["disc_trait"] == "BW_3m") & (rep["locus"] == "OAR13:66.81Mb (LBP/BPI)")].iloc[0]

    # Top: Matched adult ewe_CG comparison (Mongolian vs Hu ewes, NO meta diamond)
    axF.errorbar(r_ewe["disc_beta"], 3.35, xerr=1.96 * r_ewe["disc_se"], fmt="s",
                 color="#4A81B0", capsize=2.6, ms=5.2, lw=1.35, label="Mongolian ewes (n=132)")
    axF.errorbar(r_ewe["hu_beta"], 2.70, xerr=1.96 * r_ewe["hu_se"], fmt="o",
                 color="#C45B4D", capsize=2.6, ms=5.2, lw=1.35, label="Hu ewes (n=278)")
    axF.text(8.9, 3.05, f"Matched adult trait\nHu P={r_ewe['hu_p_wald']:.2f}, $I^2$=97%",
             va="center", ha="right", fontsize=6.6, fontweight="bold", color="#222222")

    # Dashed divider separating exploratory adult-only Hu proxy checks for juvenile lamb loci
    axF.axhline(2.05, color="#AAAAAA", ls=":", lw=0.9)
    axF.text(8.9, 1.85, "Exploratory Hu adult proxy\n(no lamb pheno; no meta)",
             va="top", ha="right", fontsize=6.2, style="italic", color="#555555")

    axF.errorbar(r_slco["hu_beta"], 1.25, xerr=1.96 * r_slco["hu_se"], fmt="o",
                 color="#C45B4D", mfc="white", capsize=2.4, ms=5.0, lw=1.2)
    axF.text(8.9, 1.25, f"Hu adult CG: P={r_slco['hu_p_wald']:.2f}", va="center", ha="right", fontsize=6.5, color="#444444")

    axF.errorbar(r_lbp["hu_beta"], 0.45, xerr=1.96 * r_lbp["hu_se"], fmt="o",
                 color="#C45B4D", mfc="white", capsize=2.4, ms=5.0, lw=1.2)
    axF.text(8.9, 0.45, f"Hu adult BW: P={r_lbp['hu_p_wald']:.2f}", va="center", ha="right", fontsize=6.5, color="#444444")

    axF.axvline(0, color="#222222", ls="--", lw=0.85)
    axF.set_yticks([3.02, 1.25, 0.45])
    axF.set_yticklabels([
        r"$\it{ewe\_CG}$ (cm)" + "\nrs402620672",
        r"$\it{SLCO3A1}$" + "\nrs407051327",
        r"$\it{LBP/BPI}$" + "\nrs401562393",
    ], fontsize=7.0)
    axF.set_xlim(-2.4, 9.2)
    axF.set_ylim(-0.15, 3.95)
    axF.set_xlabel(r"Allelic effect ($\beta \pm 95\%$ CI)", fontsize=7.8)
    axF.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=6.7, handletextpad=0.35, columnspacing=0.8)
    panel_letter(axF, "f", x=-0.22, y=1.05)

    # Panel g: Cross-Breed LD Phase Persistence (Mongolian vs Hu 300 WGS)
    axG = fig.add_subplot(gs_bot[0, 2])
    bin_order = ["0-10kb", "10-25kb", "25-50kb", "50-100kb", "100-250kb", "250-500kb"]
    bin_lbls = ["0–10", "10–25", "25–50", "50–100", "100–250", "250–500"]
    x_pos = np.arange(len(bin_order))
    for ch_n, col_c, mk in [("OAR18", "#4A81B0", "o"), ("OAR13", "#C45B4D", "s")]:
        sub_c = ldp[ldp["chrom"] == ch_n].set_index("dist_bin").loc[bin_order]
        axG.plot(x_pos, sub_c["r_phase_corr"].to_numpy(float), marker=mk, color=col_c,
                 ms=4.8, lw=1.55, label=f"{ch_n} ($r_{{\\mathrm{{phase}}}}$)")
    axG.axhline(0.5, color="#888888", ls=":", lw=0.85)
    axG.set_xticks(x_pos)
    axG.set_xticklabels(bin_lbls, fontsize=6.5, rotation=28, ha="right")
    axG.set_ylim(0.0, 1.06)
    axG.set_xlabel("Inter-SNP distance (kb)", fontsize=7.8)
    axG.set_ylabel(r"Cross-breed LD phase ($r_{\mathrm{phase}}$)", fontsize=7.8)
    axG.legend(loc="upper right", frameon=False, fontsize=6.8)
    axG.text(0.04, 0.14, "Short-range conserved\n(<25 kb: r ≥ 0.90);\n>100 kb diverges (r ≤ 0.37)",
             transform=axG.transAxes, fontsize=6.3, color="#333333",
             bbox={"boxstyle": "round,pad=0.18", "fc": (1, 1, 1, 0.90), "ec": "#D5D8DC", "lw": 0.6})
    panel_letter(axG, "g", x=-0.22, y=1.05)

    fig.savefig(OUT / "Fig3_impute_coloc_hu300_geno.png", bbox_inches="tight")
    fig.savefig(OUT / "Fig3_impute_coloc_hu300_geno.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved Fig3_impute_coloc_hu300_geno.{png,pdf}")


if __name__ == "__main__":
    main()
