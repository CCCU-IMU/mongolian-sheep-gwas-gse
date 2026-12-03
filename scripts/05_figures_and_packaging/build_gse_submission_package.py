"""Build complete Genetics Selection Evolution (GSE) precision-revised submission assets:
1. Main Figures 1-6 (300-DPI LZW TIFF, Vector PDF, PNG)
2. Additional file 1: Multi-page A4 PDF compiling Figures S1-S9 with full GSE captions
3. Main Tables 1-4 (formatted Excel workbook + TSVs)
4. Additional file 2: Multi-sheet formatted Excel workbook (Contents + Tables S1-S17)
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = Path("/Users/cccu/Documents/Mongolia Sheep GWAS")
ENH = ROOT / "15 GWAS_投稿增强"
FIG_SRC = ENH / "06_nc2026_figures"
LOC_REV = ENH / "07_gse_revision_stats"
REM_REV = ENH / "hnaicc_results" / "gse_revision"
OUT = ROOT / "16 GSE_投稿材料"
FIG_OUT = OUT / "Figures"
TAB_OUT = OUT / "Tables"
ADD_OUT = OUT / "Additional_files"
TMP_OUT = OUT / "_tmp_composites"
for d in (FIG_OUT, TAB_OUT, ADD_OUT, TMP_OUT):
    d.mkdir(parents=True, exist_ok=True)


def package_main_figures():
    mapping = [
        ("Figure_1", "Fig1_popgen_structure_diversity"),
        ("Figure_2", "Fig2_genetic_arch_gwas_qq"),
        ("Figure_3", "Fig3_impute_coloc_hu300_geno"),
        ("Figure_4", "Fig4_pleiotropy_longitudinal"),
        ("Figure_5", "Fig5_selection_signatures"),
        ("Figure_6", "Fig6_sheepgtex_coexpression"),
    ]
    for gse_name, src_stem in mapping:
        src_pdf = FIG_SRC / f"{src_stem}.pdf"
        src_png = FIG_SRC / f"{src_stem}.png"
        shutil.copy2(src_pdf, FIG_OUT / f"{gse_name}.pdf")
        shutil.copy2(src_png, FIG_OUT / f"{gse_name}.png")
        with Image.open(src_png) as im:
            rgb = im.convert("RGB")
            rgb.save(FIG_OUT / f"{gse_name}.tif", format="TIFF", compression="tiff_lzw", dpi=(300, 300))
    print("Packaged Figures 1-6 (PDF + 300-DPI LZW TIFF + PNG).")


def make_2x2_composite(img_paths: list, panel_titles: list, out_png: Path, figsize=(12.0, 9.2)):
    fig, axes = plt.subplots(2, 2, figsize=figsize, gridspec_kw={"hspace": 0.14, "wspace": 0.06})
    letters = ["a", "b", "c", "d"]
    for ax, let, title, p in zip(axes.flat, letters, panel_titles, img_paths):
        im = plt.imread(str(p))
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(f"{let}   {title}", loc="left", fontsize=9.5, fontweight="bold", pad=4)
    fig.savefig(out_png, dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_additional_file_1():
    # Clean up legacy S1-S5 PDF if present
    old_pdf = ADD_OUT / "Additional_file_1_Figures_S1_to_S5.pdf"
    if old_pdf.exists():
        old_pdf.unlink()

    s3_png = TMP_OUT / "FigS3_chip_4tier_manhattan.png"
    make_2x2_composite(
        [
            ROOT / "12 GWAS_全规格/HNAICC结果/ewe_CG/Manhattan_QQ.png",
            ROOT / "12 GWAS_全规格/HNAICC结果/CG_3m/Manhattan_QQ.png",
            ROOT / "12 GWAS_全规格/HNAICC结果/BW_3m/Manhattan_QQ.png",
            ROOT / "12 GWAS_全规格/HNAICC结果/lamb1_litter_BW/Manhattan_QQ.png",
        ],
        ["Adult ewe chest girth (ewe_CG, n = 132)",
         "Lamb 3-month chest girth (CG_3m, n = 139)",
         "Lamb 3-month body weight (BW_3m, n = 139)",
         "First-parity litter birth weight (lamb1_litter_BW, n = 128; maternal)"],
        s3_png, figsize=(13.2, 10.2),
    )

    s4_png = TMP_OUT / "FigS4_4model_sensitivity_qq.png"
    make_2x2_composite(
        [
            ROOT / "12 GWAS_全规格/models/HNAICC结果/comparison/ewe_CG_model_QQ.png",
            ROOT / "12 GWAS_全规格/models/HNAICC结果/comparison/CG_3m_model_QQ.png",
            ROOT / "12 GWAS_全规格/models/HNAICC结果/comparison/BW_3m_model_QQ.png",
            ROOT / "12 GWAS_全规格/models/HNAICC结果/comparison/BW_6m_model_QQ.png",
        ],
        ["ewe_CG: Full GRM / LOCO / GRM+PC5 / LM+PC5",
         "CG_3m: Full GRM / LOCO / GRM+PC5 / LM+PC5",
         "BW_3m: Full GRM / LOCO / GRM+PC5 / LM+PC5",
         "BW_6m: Full GRM / LOCO / GRM+PC5 / LM+PC5"],
        s4_png, figsize=(11.8, 9.6),
    )

    s5_png = TMP_OUT / "FigS5_chip_regional_ld.png"
    make_2x2_composite(
        [
            ROOT / "13 GWAS_三候选区间/ewe_CG/regional_ld.png",
            ROOT / "13 GWAS_三候选区间/CG_3m/regional_ld.png",
            ROOT / "13 GWAS_三候选区间/BW_3m/regional_ld.png",
            ROOT / "13 GWAS_三候选区间/BW_6m/regional_ld.png",
        ],
        ["OAR18:11.40 Mb chip-level LD (ewe_CG)",
         "OAR18:14.29 Mb SLCO3A1 chip-level LD (CG_3m)",
         "OAR13:66.81 Mb LBP/BPI chip-level LD (BW_3m)",
         "OAR13:66.81 Mb LBP/BPI chip-level LD (BW_6m)"],
        s5_png, figsize=(12.2, 9.6),
    )

    pages = [
        ("Figure S1", FIG_SRC / "FigS1_plate_breed_qc.png",
         "Figure S1. Genotyping plate-batch quality control, leave-one-plate-out sensitivity, and four-breed allele frequencies. "
         "a Effect allele (A1) frequencies of the three lead SNPs across 96-well Axiom genotyping plates P1-P5 in QC-filtered Mongolia Sheep (n = 366), confirming absence of plate-batch artifacts (chi-square P = 0.964 for rs402620672; P = 0.482 for rs407051327). "
         "b Leave-one-plate-out and plate-fixed-effect sensitivity analysis for rs402620672 on adult ewe chest girth (ewe_CG; beta +/- 95% CI, cm). "
         "c Cross-breed A1 allele frequencies across Mongolia Sheep (MG, n = 366), Hu (HU, n = 29), Small-tailed Han (STH, n = 28), and East Friesian (EF, n = 47) sheep, including BMPR1B (FecB; Affx-280811112)."),
        ("Figure S2", FIG_SRC / "FigS2_pheno_corr_meff.png",
         "Figure S2. Covariate-adjusted phenotypic residual correlation matrices and Li & Ji effective number of independent tests (Meff). "
         "a Scaled-square residual Pearson correlation matrix for the 8 adult ewe body conformation traits (Meff = 7.0). "
         "b Scaled-square residual Pearson correlation matrix for the 15 core longitudinal lamb growth traits across birth (0m), weaning (3m), and post-weaning (6m); block-diagonal study-wide Meff across all 46 estimable traits equals 31.0. Tile size and color intensity jointly encode |r|."),
        ("Figure S3", s3_png,
         "Figure S3. Genome-wide four-tier (SNP, RefSeq gene, 100-kb window, and 4-SNP haplotype) discovery Manhattan and Q-Q plots on the 600K SNP array. "
         "Shown are four representative Stage 1 scans: a adult ewe chest girth (ewe_CG), b lamb 3-month chest girth (CG_3m), c lamb 3-month body weight (BW_3m), and d first-parity litter birth weight mapped to dam genotypes (lamb1_litter_BW; maternal genetic association). Dashed lines denote single-trait empirical 5% thresholds."),
        ("Figure S4", s4_png,
         "Figure S4. Multi-model sensitivity overlaid Q-Q plots across four linear mixed and fixed model specifications. "
         "Observed versus expected -log10(P) values comparing Full GRM, Leave-One-Chromosome-Out (LOCO) GRM, Full GRM + 5 PCs, and LM + 5 PCs for a ewe_CG, b CG_3m, c BW_3m, and d BW_6m. Genomic inflation remains tightly controlled and lead allelic effects vary by <1% across GRM specifications."),
        ("Figure S5", s5_png,
         "Figure S5. 600K SNP-array-level regional linkage disequilibrium (r^2) structure around the three prioritized QTL intervals in Mongolia Sheep (Oar_v3.1). "
         "a OAR18:11.40 Mb (ewe_CG; rs402620672), b OAR18:14.29 Mb (CG_3m; SLCO3A1; rs407051327), c OAR13:66.81 Mb (BW_3m; LBP/BPI; rs401562393), and d OAR13:66.81 Mb (BW_6m). Compare with Figure 3b-d and Figure S9 for sequence-imputed fine-mapping resolution."),
        ("Figure S6", FIG_SRC / "FigS6_leave_one_family_out.png",
         "Figure S6. Leave-one-family-out (LOFO) sensitivity of lead allelic effects across ewe kinship clusters and lamb sire families. "
         "Point estimates (beta +/- 95% CI) and exact REML LMM P-values after sequentially omitting each ewe kinship cluster (a ewe_CG, b ewe_CG adj. BW) or each lamb sire family (c CG_3m at SLCO3A1, d BW_3m at LBP/BPI). Vertical dashed lines indicate full-cohort estimates. No single family drives any association."),
        ("Figure S7", FIG_SRC / "FigS7_cluster_bootstrap.png",
         "Figure S7. Family-cluster bootstrap stability (1,000 replicates) of allelic effect sizes (beta) and proportion of phenotypic variance explained (PVE). "
         "Distributions from resampling independent kinship/sire clusters with replacement for a ewe_CG (K = 45 clusters), b ewe_CG adj. BW (K = 45), c CG_3m (SLCO3A1, K = 6 sire clusters), and d BW_3m (LBP/BPI, K = 6). Solid red lines denote full-cohort estimates; dashed lines show 95% percentile CIs and directional consistency (>=99.9%)."),
        ("Figure S8", FIG_SRC / "FigS8_longitudinal_snpxage.png",
         "Figure S8. Formal longitudinal SNP x Age repeated-measures mixed-model and baseline-adjusted ANCOVA LMM validation in lambs (n = 138 lambs x 3 ages = 414 observations). "
         "a, b Age-specific allelic slopes (+/- 95% CI) from Kronecker additive-genetic plus permanent-environmental repeated-measures mixed models for SLCO3A1 on CG (omnibus 2-df P = 1.06e-7) and LBP/BPI on BW (omnibus 2-df P = 2.80e-12). "
         "c Baseline-adjusted ANCOVA LMM effects (+/- 95% CI) confirming true post-weaning attenuation at SLCO3A1 (CG_6m | CG_3m: P = 0.0481), sustained pre-weaning weight divergence at LBP/BPI, and null juvenile effects at the adult ewe locus rs402620672."),
        ("Figure S9", FIG_SRC / "FigS9_susie_finemapping.png",
         "Figure S9. Target-cohort MG-LD SuSiE IBSS fine-mapping and conditional GWAS across the three prioritized sequence-imputed loci (ARS-UI_Ramb_v2.0). "
         "Top row: continuous-dosage marginal -log10(P) colored by MG imputed LD (r^2). Middle row: SuSiE posterior inclusion probabilities (PIP) with 95% credible set (CS) variants highlighted in red (a OAR18:11.65 Mb ewe_CG adj. BW: 5-SNP 2.0-kb CS, min |r| = 1.00, top PIP = 0.28; b SLCO3A1 CG_3m: 18-SNP 1.3-kb CS, min |r| = 0.93, top PIP = 0.10; c LBP/BPI BW_3m: no purity-passing CS, top PIP = 0.02). Bottom row: conditional GWAS after conditioning on the lead imputed variant, confirming a single underlying signal per locus."),
    ]

    doc = pymupdf.open()
    A4_W, A4_H = 595.28, 841.89
    margin_x, top_y, cap_h = 36, 48, 138
    box_w = A4_W - 2 * margin_x
    box_h = A4_H - top_y - cap_h - 32

    toc = []
    for p_idx, (short_title, img_path, caption) in enumerate(pages, start=1):
        page = doc.new_page(width=A4_W, height=A4_H)
        page.insert_text(
            (margin_x, 28),
            f"Additional file 1: Supplementary Figures (Mongolia Sheep 600K GWAS)   |   {short_title}",
            fontsize=8.5, fontname="helv", color=(0.35, 0.35, 0.35),
        )
        page.draw_line((margin_x, 34), (A4_W - margin_x, 34), color=(0.8, 0.8, 0.8), width=0.6)

        with Image.open(img_path) as im:
            iw, ih = im.size
        scale = min(box_w / iw, box_h / ih)
        dw, dh = iw * scale, ih * scale
        x0 = margin_x + (box_w - dw) / 2.0
        y0 = top_y + (box_h - dh) / 2.0
        rect = pymupdf.Rect(x0, y0, x0 + dw, y0 + dh)
        page.insert_image(rect, filename=str(img_path))

        cap_rect = pymupdf.Rect(margin_x, A4_H - cap_h - 14, A4_W - margin_x, A4_H - 22)
        page.insert_textbox(cap_rect, caption, fontsize=8.2, fontname="helv", color=(0.1, 0.1, 0.1), lineheight=1.22)
        page.insert_text((A4_W / 2 - 12, A4_H - 12), f"S{p_idx}", fontsize=8.0, fontname="helv", color=(0.4, 0.4, 0.4))
        toc.append([1, short_title, p_idx])

    doc.set_toc(toc)
    out_pdf = ADD_OUT / "Additional_file_1_Figures_S1_to_S9.pdf"
    doc.save(str(out_pdf), garbage=4, deflate=True)
    doc.close()
    print(f"Built {out_pdf.name} ({out_pdf.stat().st_size / 1e6:.2f} MB, 9 pages).")


def style_sheet(ws, df: pd.DataFrame, title_line: str = None):
    hdr_fill = PatternFill("solid", fgColor="2F4F73")
    alt_fill = PatternFill("solid", fgColor="F5F7FA")
    hdr_font = Font(name="Arial", size=9.5, bold=True, color="FFFFFF")
    body_font = Font(name="Arial", size=9.0, color="1F2933")
    title_font = Font(name="Arial", size=10.5, bold=True, color="1F2933")
    thin = Side(style="thin", color="D5DCE4")
    border = Border(bottom=thin, top=thin)

    start_row = 1
    if title_line:
        ws.cell(row=1, column=1, value=title_line).font = title_font
        ws.row_dimensions[1].height = 20
        start_row = 2

    cols = list(df.columns)
    for c_i, col in enumerate(cols, start=1):
        cell = ws.cell(row=start_row, column=c_i, value=str(col))
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[start_row].height = 24

    for r_i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for c_i, val in enumerate(row, start=1):
            if isinstance(val, (float, np.floating)):
                v_out = "" if not np.isfinite(val) else float(val)
            elif isinstance(val, (int, np.integer)):
                v_out = int(val)
            else:
                v_out = "" if pd.isna(val) else str(val)
            cell = ws.cell(row=r_i, column=c_i, value=v_out)
            cell.font = body_font
            cell.border = border
            if (r_i - start_row) % 2 == 0:
                cell.fill = alt_fill
            if isinstance(v_out, float):
                if abs(v_out) > 0 and (abs(v_out) < 1e-3 or abs(v_out) >= 1e5):
                    cell.number_format = "0.00E+00"
                else:
                    cell.number_format = "0.0000" if abs(v_out) < 1 else "0.00"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif isinstance(v_out, int):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    for c_i, col in enumerate(cols, start=1):
        max_len = len(str(col))
        for r_i in range(start_row + 1, min(ws.max_row + 1, start_row + 250)):
            v = ws.cell(row=r_i, column=c_i).value
            if v is not None:
                max_len = max(max_len, len(str(v)))
        ws.column_dimensions[get_column_letter(c_i)].width = min(max(max_len + 3, 10), 46)
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)


def build_tables():
    # Clean legacy workbook if present
    old_main_xlsx = TAB_OUT / "Main_Tables_1_to_3.xlsx"
    if old_main_xlsx.exists():
        old_main_xlsx.unlink()

    pe = pd.read_csv(ROOT / "8 整理数据/phenotype/pheno_ewe.tsv", sep="\t")
    pl = pd.read_csv(ROOT / "8 整理数据/phenotype/pheno_lamb_growth.tsv", sep="\t")
    pe = pe[pe["in_main_qc"] == 1]
    pl = pl[pl["in_main_qc"] == 1]
    h2p = pd.read_csv(LOC_REV / "greml_profile_ci_summary.tsv", sep="\t").set_index("trait")

    trait_meta = [
        ("Adult ewe", "ewe_CG", "Chest girth", "cm", pe),
        ("Adult ewe", "ewe_BW", "Body weight", "kg", pe),
        ("Adult ewe", "ewe_WH", "Wither height", "cm", pe),
        ("Adult ewe", "ewe_BL", "Body length", "cm", pe),
        ("Adult ewe", "ewe_CD", "Chest depth", "cm", pe),
        ("Adult ewe", "ewe_HH", "Hip height", "cm", pe),
        ("Adult ewe", "ewe_HW", "Hip width", "cm", pe),
        ("Adult ewe", "ewe_CC", "Cannon circumference", "cm", pe),
        ("Lamb birth (0m)", "BW_0m", "Birth body weight", "kg", pl),
        ("Lamb birth (0m)", "CG_0m", "Birth chest girth", "cm", pl),
        ("Lamb weaning (3m)", "BW_3m", "3-month body weight", "kg", pl),
        ("Lamb weaning (3m)", "CG_3m", "3-month chest girth", "cm", pl),
        ("Lamb weaning (3m)", "WH_3m", "3-month wither height", "cm", pl),
        ("Lamb weaning (3m)", "CC_3m", "3-month cannon circumference", "cm", pl),
        ("Lamb post-weaning (6m)", "BW_6m", "6-month body weight", "kg", pl),
        ("Lamb post-weaning (6m)", "CG_6m", "6-month chest girth", "cm", pl),
        ("Lamb post-weaning (6m)", "WH_6m", "6-month wither height", "cm", pl),
        ("Lamb post-weaning (6m)", "BL_6m", "6-month body length", "cm", pl),
    ]
    t1_rows = []
    for cohort, code, desc, unit, df_p in trait_meta:
        s = df_p[code].dropna()
        hr = h2p.loc[code]
        t1_rows.append({
            "Cohort": cohort,
            "Trait_code": code,
            "Trait_name": desc,
            "Unit": unit,
            "n": len(s),
            "Mean": round(float(s.mean()), 2),
            "SD": round(float(s.std()), 2),
            "h2_SNP": round(float(hr["gcta_h2"]), 4),
            "h2_SE": round(float(hr["gcta_se"]), 4),
            "Profile_95CI": f"[{hr['profile_ci95_lo']:.3f}, {hr['profile_ci95_hi']:.3f}]",
            "Boundary": hr["boundary_flag"],
            "GREML_LRT": round(float(hr["gcta_lrt"]), 3),
            "GREML_P": float(hr["gcta_p"]),
        })
    t1 = pd.DataFrame(t1_rows)

    # Table 2: Hierarchical 3-Stage Summary of Prioritized QTL Intervals
    t2 = pd.DataFrame([
        {
            "Evidence_Tier": "Primary conformation discovery (Stage 1 & 2 FWER)",
            "Locus": "OAR18:11.40 Mb (nearest MCTP2, ~350 kb)",
            "Lead_rsID_Pos": "rs402620672 (18:11,397,385 / 11,652,243)",
            "A1_A2_AF": "C/T (0.581)",
            "Stage1_Primary_Result": "ewe_CG (n=132): +4.39 ± 0.72 cm, P=9.41e-9",
            "Null10k_Stage1_Mod_All46": "Mod P=0.0277; 42-tr P=0.1244",
            "Stage2_Derived_mvLMM_Longitudinal": "ewe_CG_adj_BW: +4.84 cm, P=1.32e-11 (comb55 P=0.0034); mvLMM thorax P=2.22e-9",
            "Stage3_SuSiE_CondGWAS_MongWGS": "1 signal (cond P=8.64e-3); 95% CS: 5 SNPs (2.0 kb, min |r|=0.996); 5/5 verified in Mong WGS",
        },
        {
            "Evidence_Tier": "Stage-specific juvenile thoracic candidate (single-trait + SNP×Age)",
            "Locus": "OAR18:14.29 Mb (SLCO3A1 intron)",
            "Lead_rsID_Pos": "rs407051327 (18:14,289,132 / 14,510,411)",
            "A1_A2_AF": "C/T (0.848)",
            "Stage1_Primary_Result": "CG_3m (n=139): +6.64 ± 1.13 cm, P=3.38e-8",
            "Null10k_Stage1_Mod_All46": "Single P=0.0097; Mod P=0.2250",
            "Stage2_Derived_mvLMM_Longitudinal": "SNP×Age P=1.06e-7; ANCOVA 3m|0m P=2.09e-8, 6m|3m P=0.048; CG_gain_0_3m P=7.60e-8; mvLMM P=9.95e-8",
            "Stage3_SuSiE_CondGWAS_MongWGS": "1 signal (cond P=1.71e-3); 95% CS: 18 SNPs (1.3 kb, min |r|=0.930); imp lead r2=0.75 in Mong WGS",
        },
        {
            "Evidence_Tier": "Longitudinally persistent early-weight candidate (SNP×Age + imputed)",
            "Locus": "OAR13:66.81 Mb (LBP / BPI)",
            "Lead_rsID_Pos": "rs401562393 (13:66,811,533 / 67,216,297)",
            "A1_A2_AF": "G/T (0.863)",
            "Stage1_Primary_Result": "BW_3m/6m (n=139): -2.19/-2.68 kg, P=3.02e-5 / 5.54e-5",
            "Null10k_Stage1_Mod_All46": "Suggestive single-timepoint",
            "Stage2_Derived_mvLMM_Longitudinal": "SNP×Age P=2.80e-12; ANCOVA 3m|0m P=1.37e-5; BW_gain_0_3m #1 P=5.81e-7; imp BW_3m P=1.97e-7",
            "Stage3_SuSiE_CondGWAS_MongWGS": "1 broad LD block (87 SNPs r2>=0.8; cond P=8.11e-3); top non-chip SNPs r2=0.80-0.85 in Mong WGS",
        },
    ])

    # Table 3: Cross-breed Heterogeneity (Matched vs Adult Proxy), Direct Mongolian WGS SV/INDEL LD, & SheepGTEx
    rep = pd.read_csv(ENH / "hnaicc_results/jobA_hu300/hu300_replication_and_meta.tsv", sep="\t")
    hfwer = pd.read_csv(REM_REV / "hu300_regional_fwer_audit.tsv", sep="\t")
    r_ewe = rep[(rep["locus"] == "OAR18:11.40Mb") & (rep["disc_trait"] == "ewe_CG") & (rep["hu_model"] == "hu300_ewe_CG")].iloc[0]
    r_slco = rep[(rep["locus"] == "OAR18:14.29Mb (SLCO3A1)") & (rep["disc_trait"] == "CG_3m") & (rep["hu_model"] == "hu300_ewe_CG")].iloc[0]
    r_lbp3 = rep[(rep["locus"] == "OAR13:66.81Mb (LBP/BPI)") & (rep["disc_trait"] == "BW_3m") & (rep["hu_model"] == "hu300_ewe_BW")].iloc[0]

    t3 = pd.DataFrame([
        {
            "Locus_rsID": "OAR18:11.40 Mb (rs402620672-C)",
            "CrossBreed_Design": "Matched adult trait (ewe_CG)",
            "Mongolian_Beta_SE": f"{r_ewe['disc_beta']:+.2f} ± {r_ewe['disc_se']:.2f} cm",
            "Hu300_AF_Beta_P": f"AF=0.559; {r_ewe['hu_beta']:+.2f} ± {r_ewe['hu_se']:.2f} cm (P=0.161)",
            "Hu300_Reg2Mb_Check": "min P=2.70e-5 (1.41 Mb; below reg. FWER)",
            "CrossBreed_Het_LD": "P_het=2.7e-9 (I2=97%); OAR18 r_phase=0.95 (<10kb) -> 0.37 (100-250kb)",
            "SV300_and_MongWGS_INDEL_LD": "52-bp DEL (389 bp): confirmed in Mong WGS (AF=0.28-0.30, direct r2=0.20-0.23 with rs402620672)",
            "SheepGTEx_eQTL_Coloc": "MCTP2 Liver: 0 overlapping cis-SNPs (350 kb distal); strong muscle co-expression (LCORL r=0.62)",
        },
        {
            "Locus_rsID": "OAR18:14.29 Mb (SLCO3A1, rs407051327-C)",
            "CrossBreed_Design": "Adult-only Hu proxy (no lamb pheno; unpooled)",
            "Mongolian_Beta_SE": f"CG_3m: {r_slco['disc_beta']:+.2f} ± {r_slco['disc_se']:.2f} cm",
            "Hu300_AF_Beta_P": f"AF=0.727; adult CG {r_slco['hu_beta']:+.2f} ± {r_slco['hu_se']:.2f} (P=0.548)",
            "Hu300_Reg2Mb_Check": "min P=2.83e-4 (1.40 Mb; below reg. FWER)",
            "CrossBreed_Het_LD": "Developmental stage-specific (unpooled); OAR18 r_phase=0.95 -> 0.37",
            "SV300_and_MongWGS_INDEL_LD": "19-bp INS (189 bp inside CS): Mong WGS AF=0.53, direct r2=0.405; SV300 74-bp INS (334 bp, regional)",
            "SheepGTEx_eQTL_Coloc": "SLCO3A1 Kidney (533 SNPs): PP.H2=0.881, PP.H3=0.056, PP.H4=0.063 (no coloc support)",
        },
        {
            "Locus_rsID": "OAR13:66.81 Mb (LBP/BPI, rs401562393-G)",
            "CrossBreed_Design": "Adult-only Hu proxy (no lamb pheno; unpooled)",
            "Mongolian_Beta_SE": f"BW_3m: {r_lbp3['disc_beta']:+.2f} ± {r_lbp3['disc_se']:.2f} kg",
            "Hu300_AF_Beta_P": f"AF=0.835; adult BW {r_lbp3['hu_beta']:+.2f} ± {r_lbp3['hu_se']:.2f} (P=0.601)",
            "Hu300_Reg2Mb_Check": "min P=2.88e-4 (1.93 Mb; below reg. FWER)",
            "CrossBreed_Het_LD": "Developmental stage-specific (unpooled); OAR13 r_phase=0.95 -> 0.37",
            "SV300_and_MongWGS_INDEL_LD": "SV300 101-bp DUP (36.7 kb) & 281-bp/422-bp DELs (43-51 kb; regional annotation)",
            "SheepGTEx_eQTL_Coloc": "BPI ubiquitously expressed (51/51 tissues); LBP 0/51",
        },
    ])

    # Table 4: Compact Multi-Dimensional Evidence Synthesis Matrix (Balanced, Authoritative Framing)
    t4 = pd.DataFrame([
        {
            "Evidence_Dimension": "Stage 1 Raw GWAS (10k FWER)",
            "OAR18_11.40Mb_MCTP2": "ewe_CG P=9.41e-9; module FWER P=0.0277 (42-tr P=0.1244)",
            "OAR18_14.29Mb_SLCO3A1": "CG_3m P=3.38e-8; single-trait P=0.0097 (mod P=0.2250)",
            "OAR13_66.81Mb_LBP_BPI": "BW_3m/6m chip P=3.02e-5 / 5.54e-5; imp BW_3m P=1.97e-7",
        },
        {
            "Evidence_Dimension": "Stage 2 Derived & mvLMM (10k FWER)",
            "OAR18_11.40Mb_MCTP2": "ewe_CG_adj_BW P=1.32e-11 (comb55 P=0.0034); mvLMM P=2.22e-9",
            "OAR18_14.29Mb_SLCO3A1": "CG_gain_0_3m #1 (P=7.60e-8); mvLMM 3m #1 (P=9.95e-8)",
            "OAR13_66.81Mb_LBP_BPI": "BW_gain_0_3m #1 genome-wide (P=5.81e-7)",
        },
        {
            "Evidence_Dimension": "Direct vs. Maternal Joint LMM",
            "OAR18_11.40Mb_MCTP2": "Direct adult ewe effect (juvenile negative control P>=0.14)",
            "OAR18_14.29Mb_SLCO3A1": "Direct lamb effect (+7.25 cm, P=2.0e-6); maternal null (P=0.98)",
            "OAR13_66.81Mb_LBP_BPI": "Direct lamb effect (-2.11/-2.70 kg, P<=8.6e-5); maternal null (P>=0.43)",
        },
        {
            "Evidence_Dimension": "LOFO & 1,000x Cluster Bootstrap",
            "OAR18_11.40Mb_MCTP2": "100% same dir; adj_BW 95% CI [3.42, 7.19]; LOFO all P<=3.0e-10",
            "OAR18_14.29Mb_SLCO3A1": "100% same dir; CG_3m 95% CI [5.09, 9.07]; LOFO all P<=1.3e-4",
            "OAR13_66.81Mb_LBP_BPI": "99.9-100% same dir; BW_3m CI [-3.68, -0.93]; LOFO all P<=7.1e-5",
        },
        {
            "Evidence_Dimension": "Longitudinal SNP x Age & ANCOVA",
            "OAR18_11.40Mb_MCTP2": "Adult-specific (null in lambs: CG P=0.144, BW P=0.681)",
            "OAR18_14.29Mb_SLCO3A1": "Omnibus SNPxAge P=1.06e-7; ANCOVA 3m|0m P=2.09e-8, 6m|3m P=0.048",
            "OAR13_66.81Mb_LBP_BPI": "Omnibus SNPxAge P=2.80e-12; sustained 3m->6m (ANCOVA 6m|3m P=0.27)",
        },
        {
            "Evidence_Dimension": "MG-LD Cond. GWAS & SuSiE",
            "OAR18_11.40Mb_MCTP2": "1 signal; 95% CS: 5 SNPs (2.0 kb, min |r|=0.996, top PIP=0.279)",
            "OAR18_14.29Mb_SLCO3A1": "1 signal; 95% CS: 18 SNPs (1.3 kb, min |r|=0.930, top PIP=0.102)",
            "OAR13_66.81Mb_LBP_BPI": "1 broad LD block (87 SNPs r2>=0.8; diffuse PIP <= 0.037)",
        },
        {
            "Evidence_Dimension": "Independent Mongolian WGS Truth Validation",
            "OAR18_11.40Mb_MCTP2": "5/5 CS SNPs verified; non-chip DR2>=0.8 med r2=0.70 (89.6% conc); 52-bp DEL r2=0.20-0.23",
            "OAR18_14.29Mb_SLCO3A1": "Imputed lead 18:14510345 r2=0.75 (89.0% conc); 19-bp INS r2=0.405 inside CS",
            "OAR13_66.81Mb_LBP_BPI": "OAR13 non-chip DR2>=0.8 med r2=0.70 (89.7% conc); top SNPs r2=0.80-0.85",
        },
        {
            "Evidence_Dimension": "Cross-Breed LD & Hu 300 Evaluation",
            "OAR18_11.40Mb_MCTP2": "Cross-breed heterogeneity (Hu P=0.16, I2=97%); r_phase drops 0.95 -> 0.37 (>100 kb)",
            "OAR18_14.29Mb_SLCO3A1": "Juvenile-specific (no Hu lamb pheno; adult proxy P=0.55)",
            "OAR13_66.81Mb_LBP_BPI": "Juvenile-specific (no Hu lamb pheno; adult proxy P=0.60)",
        },
        {
            "Evidence_Dimension": "SheepGTEx Expression & Coloc",
            "OAR18_11.40Mb_MCTP2": "MCTP2 51/51 tissues; muscle co-expr LCORL r=+0.62, RUNX2 +0.52 (Liver cis-SNP gap)",
            "OAR18_14.29Mb_SLCO3A1": "SLCO3A1 51/51; kidney SOX9 r=+0.63; no coloc support (PP.H2=0.881, PP.H3=0.056, PP.H4=0.063)",
            "OAR13_66.81Mb_LBP_BPI": "BPI 51/51 tissues (LBP 0/51); conserved LPS innate-immune candidate",
        },
        {
            "Evidence_Dimension": "Equal-n (n=28) Selection Context",
            "OAR18_11.40Mb_MCTP2": "Standing variation (AF=0.58; 0/10 top 5% vs HU/STH)",
            "OAR18_14.29Mb_SLCO3A1": "Elevated top-5% differentiation vs EF (9/10 top 5%; Fst=0.455)",
            "OAR13_66.81Mb_LBP_BPI": "Moderate breed differentiation (4/10 top 5% vs EF/STH)",
        },
        {
            "Evidence_Dimension": "Evidence Synthesis Tier",
            "OAR18_11.40Mb_MCTP2": "Primary adult thoracic-conformation discovery",
            "OAR18_14.29Mb_SLCO3A1": "Stage-specific juvenile thoracic candidate",
            "OAR13_66.81Mb_LBP_BPI": "Longitudinally persistent early-weight candidate",
        },
    ])

    wb_main = Workbook()
    wb_main.remove(wb_main.active)
    for sname, df, title in [
        ("Table_1_Pheno_h2", t1, "Table 1. Summary statistics, GCTA GREML SNP heritabilities, and exact REML profile-likelihood 95% CIs for 18 core traits."),
        ("Table_2_Core_QTLs", t2, "Table 2. Prioritized QTL intervals across Stage 1 (10,000x null), Stage 2 (derived/mvLMM), and Stage 3 (MG-LD SuSiE fine-mapping)."),
        ("Table_3_CrossBreed_SV_Coloc", t3, "Table 3. Cross-breed evaluation in Hu 300 WGS (matched vs. exploratory adult proxy), regional SV300 annotation, and SheepGTEx colocalization."),
        ("Table_4_Evidence_Matrix", t4, "Table 4. Multi-dimensional evidence-tier synthesis across the three prioritized Mongolia Sheep QTL intervals."),
    ]:
        ws = wb_main.create_sheet(sname)
        style_sheet(ws, df, title)
        df.to_csv(TAB_OUT / f"{sname}.tsv", sep="\t", index=False)
    wb_main.save(TAB_OUT / "Main_Tables_1_to_4.xlsx")
    print("Built Main_Tables_1_to_4.xlsx and 4 TSVs.")

    # ===== Additional file 2: Supplementary Tables S1-S17 =====
    s1 = pd.read_csv(REM_REV / "stage1_46traits_10k_summary.tsv", sep="\t")
    s2 = pd.DataFrame([
        {"Trait": "ewe_CG", "Marker": "Affx-281248846", "Locus": "OAR18:11.40 Mb", "Full_GRM_beta": 4.39, "LOCO_beta": 4.36, "Full_GRM_P": 9.41e-9, "LOCO_P": 1.07e-8, "GRM_PC5_P": 3.65e-8, "LM_PC5_P": 1.58e-9},
        {"Trait": "CG_3m", "Marker": "Affx-281082511", "Locus": "SLCO3A1 (OAR18:14.29 Mb)", "Full_GRM_beta": 6.64, "LOCO_beta": 6.64, "Full_GRM_P": 3.38e-8, "LOCO_P": 3.41e-8, "GRM_PC5_P": 6.66e-8, "LM_PC5_P": 5.64e-8},
        {"Trait": "lamb1_litter_BW", "Marker": "Affx-281086400", "Locus": "LOC101110904 (OAR1:269.40 Mb; maternal)", "Full_GRM_beta": -0.448, "LOCO_beta": -0.447, "Full_GRM_P": 1.87e-8, "LOCO_P": 1.84e-8, "GRM_PC5_P": 5.71e-8, "LM_PC5_P": 5.96e-8},
        {"Trait": "BL_6m", "Marker": "Affx-280946029", "Locus": "LOC105604413 (OAR23:14.45 Mb)", "Full_GRM_beta": 2.87, "LOCO_beta": 2.86, "Full_GRM_P": 4.45e-6, "LOCO_P": 4.39e-6, "GRM_PC5_P": 3.72e-5, "LM_PC5_P": 4.54e-5},
        {"Trait": "CC_3m", "Marker": "Affx-281225043", "Locus": "MAP2K4 (OAR11:30.24 Mb)", "Full_GRM_beta": -0.289, "LOCO_beta": -0.287, "Full_GRM_P": 3.48e-5, "LOCO_P": 3.16e-5, "GRM_PC5_P": 5.28e-5, "LM_PC5_P": 5.93e-5},
    ])
    s3_plate = pd.read_csv(ENH / "01_probe_plate_breed_qc/leave_one_plate_out.tsv", sep="\t")
    s4_div = pd.read_csv(ENH / "05_stage2_plots/table_breed4_diversity_summary.tsv", sep="\t")
    s5_sel = pd.read_csv(ENH / "hnaicc_results/jobB_popgen/selection_gwas_overlap.tsv", sep="\t")
    s6_s2null = pd.read_csv(REM_REV / "stage2_13derived_10k_summary.tsv", sep="\t")
    s6_thr = pd.read_csv(REM_REV / "hierarchical_null_thresholds_10k.tsv", sep="\t")
    # Combine Stage 2 derived 10k summary + hierarchical threshold reference
    s6_comb = pd.concat([
        s6_s2null.assign(table_part="Stage2_13derived_10k"),
        s6_thr.assign(table_part="Hierarchical_FWER_Thresholds_10k"),
    ], ignore_index=True)

    imp_chunks = []
    for tr, ch, pk in [("ewe_CG", 18, 11652243), ("CG_3m", 18, 14510411), ("BW_3m", 13, 67216297), ("BW_6m", 13, 67216297)]:
        df_i = pd.read_csv(ENH / f"hnaicc_results/jobA_impute_coloc/imp_{tr}.assoc.txt", sep="\t")
        win = df_i[(df_i["chr"] == ch) & (df_i["ps"].between(pk - 1500000, pk + 1500000))]
        top = win[win["p_wald"] < 1e-5].nsmallest(50, "p_wald")[["chr", "rs", "ps", "allele1", "allele0", "af", "beta", "se", "p_wald"]].copy()
        top.insert(0, "trait", tr)
        imp_chunks.append(top)
    s7_imp = pd.concat(imp_chunks, ignore_index=True)

    # Table S8: Hu300 matched vs exploratory + regional FWER audit
    s8_hu = pd.concat([
        hfwer.assign(audit_section="Hu300_Regional_FWER_500kb_2Mb"),
        rep[rep["hu_model"].isin(["hu300_ewe_CG", "hu300_ewe_BW"])].assign(audit_section="Hu300_Lead_SNP_Exact_Check"),
    ], ignore_index=True)

    # Table S9: SV300 regional catalog with explicit unlinked-ID disclaimer
    s9_sv = pd.read_csv(ENH / "hnaicc_results/jobA_hu300/hu300_nearby_svs.tsv", sep="\t")
    s9_sv["evidence_tier"] = "Regional_annotation_only_unlinked_SV300_SNP300_IDs"
    sv_audit = pd.read_csv(REM_REV / "sv300_id_mapping_audit.tsv", sep="\t")

    co_all = pd.read_csv(ENH / "03_sheepgtex_expression/candidate_coexpression.tsv", sep="\t")
    s10_gtex = co_all[(co_all["fdr_bh"] < 0.05) & (co_all["pearson_r"].abs() >= 0.25)].sort_values("p").head(200)

    # New Revision Tables S11 - S17
    s11_map = pd.read_csv(LOC_REV / "phenotype_genotype_mapping.tsv", sep="\t")
    s11_dm = pd.read_csv(LOC_REV / "direct_vs_maternal_joint_lmm.tsv", sep="\t")
    s11 = pd.concat([
        s11_map.assign(section="Phenotype_Genotype_Mapping"),
        s11_dm.assign(section="Matched_Lamb_Dam_Joint_LMM"),
    ], ignore_index=True)

    s12_lead = pd.read_csv(LOC_REV / "lead_snp_complete_stats.tsv", sep="\t")
    s12_lofo = pd.read_csv(LOC_REV / "leave_one_family_out.tsv", sep="\t")
    s12_boot = pd.read_csv(LOC_REV / "bootstrap_effect_stability.tsv", sep="\t")
    s12 = pd.concat([
        s12_lead.assign(section="Lead_SNP_Genotype_Stats"),
        s12_boot.assign(section="Cluster_Bootstrap_1000x"),
        s12_lofo.assign(section="Leave_One_Family_Out"),
    ], ignore_index=True)

    s13_anc = pd.read_csv(LOC_REV / "longitudinal_ancova_lmm.tsv", sep="\t")
    s13_sxa = pd.read_csv(LOC_REV / "longitudinal_snpxage_mixed_model.tsv", sep="\t")
    s13 = pd.concat([
        s13_sxa.assign(section="Kronecker_RepeatedMeasures_SNPxAge"),
        s13_anc.assign(section="Baseline_Adjusted_ANCOVA_LMM"),
    ], ignore_index=True)

    s14_meff = pd.read_csv(REM_REV / "stage3_regional_meff_fwer.tsv", sep="\t")
    s14_cond = pd.read_csv(REM_REV / "conditional_gwas_summary.tsv", sep="\t")
    s14_cs = pd.read_csv(REM_REV / "susie_credible_sets_summary.tsv", sep="\t")
    s14_snps = pd.read_csv(REM_REV / "susie_finemapping_snps.tsv", sep="\t")
    s14_top = s14_snps[s14_snps["susie_pip"] >= 0.01].sort_values(["label", "susie_pip"], ascending=[True, False])
    s14 = pd.concat([
        s14_cs.assign(section="SuSiE_95pct_Credible_Sets"),
        s14_cond.assign(section="Conditional_GWAS_Summary"),
        s14_meff.assign(section="Stage3_Regional_Meff_FWER"),
        s14_top.assign(section="Top_PIP_Variants_ge_0.01"),
    ], ignore_index=True)

    s15_str = pd.read_csv(REM_REV / "imputation_masking_5seed_stratified.tsv", sep="\t")
    s15_gc = pd.read_csv(REM_REV / "imputation_masking_5seed_genoclass.tsv", sep="\t")
    s15 = pd.concat([
        s15_str.assign(section="MAF_and_LD_Quartile_5Seed"),
        s15_gc.assign(section="Genotype_Class_5Seed"),
    ], ignore_index=True)

    s16_ldp = pd.read_csv(REM_REV / "crossbreed_ld_phase_corr.tsv", sep="\t")
    s16_h2 = pd.read_csv(LOC_REV / "greml_profile_ci_summary.tsv", sep="\t")
    s16_biv = pd.read_csv(LOC_REV / "greml_bivariate_ci_summary.tsv", sep="\t")
    s16 = pd.concat([
        s16_ldp.assign(section="CrossBreed_LD_Phase_Correlation"),
        s16_h2.assign(section="GREML_Profile_Likelihood_95CI"),
        s16_biv.assign(section="GREML_Bivariate_rG_CI"),
    ], ignore_index=True)

    s17_sel = pd.read_csv(REM_REV / "selection_downsampling_stability.tsv", sep="\t")
    s17_anc = pd.read_csv(LOC_REV / "sheepgtex_anchor_genes_verified.tsv", sep="\t")
    s17_eqtl = pd.DataFrame([
        {"tissue": "Liver", "focal_gene": "MCTP2", "n_samples": 567, "covariate_rank": 32, "df_resid": 534,
         "cis_window": "TSS +-1 Mb", "n_cis_snps_in_gtex": 6, "n_gwas_overlap": 0,
         "coloc_status": "Unassessable (0 overlapping SNPs; peak 350 kb upstream)",
         "PP_H2": np.nan, "PP_H3": np.nan, "PP_H4": np.nan},
        {"tissue": "Kidney", "focal_gene": "SLCO3A1", "n_samples": 171, "covariate_rank": 20, "df_resid": 150,
         "cis_window": "TSS +-1 Mb", "n_cis_snps_in_gtex": 712, "n_gwas_overlap": 533,
         "coloc_status": "No colocalization support (eQTL-only PP.H2=0.881, PP.H3=0.056, PP.H4=0.063; 0/533 overlap in 14.50-14.52 Mb)",
         "PP_H2": 0.881, "PP_H3": 0.056, "PP_H4": 0.063},
    ])
    s17 = pd.concat([
        s17_sel.assign(section="Selection_EqualN28_10Rep_Stability"),
        s17_eqtl.assign(section="SheepGTEx_eQTL_Provenance_Coloc"),
        sv_audit.assign(section="SV300_SNP300_SampleID_Audit"),
        s17_anc.assign(section="SheepGTEx_24_Anchor_Genes_Audit"),
    ], ignore_index=True)

    # Table S18: Independent Public Mongolian WGS Truth Validation (Non-Chip Imputation + Direct INDEL LD)
    s18_gq20 = pd.read_csv(REM_REV / "mongolian_wgs_nonchip_gq20_summary.tsv", sep="\t")
    s18_all = pd.read_csv(REM_REV / "mongolian_wgs_nonchip_imputation_summary.tsv", sep="\t")
    s18_cs = pd.read_csv(REM_REV / "mongolian_wgs_susie_cs_recovery.tsv", sep="\t")
    s18_ind = pd.read_csv(REM_REV / "mongolian_wgs_indel_ld_audit.tsv", sep="\t")
    s18 = pd.concat([
        s18_gq20.assign(section="NonChip_WGS_Truth_GQ20_DP6"),
        s18_cs.assign(section="SuSiE_CS_Variant_by_Variant_Recovery"),
        s18_ind.assign(section="Direct_Mongolian_WGS_INDEL_LD"),
        s18_all.assign(section="NonChip_WGS_Unfiltered_AllCalls"),
    ], ignore_index=True)

    contents = pd.DataFrame([
        {"Sheet": "Table_S1_Stage1_Null10k", "Description": "Stage 1: 42 continuous raw traits minimum P-values and 10,000-replicate correlated joint null empirical P-values (single-trait, module, 46-trait, and combined 59-trait) with Monte Carlo SE and 95% CIs."},
        {"Sheet": "Table_S2_4ModelSens", "Description": "Four-model sensitivity comparison (Full GRM, LOCO, GRM+PC5, LM+PC5) for lead and suggestive GWAS loci."},
        {"Sheet": "Table_S3_PlateQC", "Description": "Leave-one-plate-out and plate-fixed-effect sensitivity results for lead chest girth SNPs."},
        {"Sheet": "Table_S4_Breed4Div", "Description": "Four-breed genetic diversity summary (H_obs, F_het, F_ROH, ROH segments, windowed pi) across 470 sheep."},
        {"Sheet": "Table_S5_SelOverlap", "Description": "Full-sample selection signature statistics (|iHS|, Fst, XP-EHH, ROH) within +-250 kb of GWAS loci and BMPR1B (FecB)."},
        {"Sheet": "Table_S6_Stage2_Null10k", "Description": "Stage 2: 13 derived traits 10,000-replicate correlated joint null summary and hierarchical 5% FWER thresholds across all testing families."},
        {"Sheet": "Table_S7_ImputedTop", "Description": "Top Beagle v5.5 sequence-imputed regional association hits (P < 1e-5, up to 50 per trait; ARS-UI_Ramb_v2.0)."},
        {"Sheet": "Table_S8_Hu300_Audit", "Description": "Hu 300 WGS exact lead-SNP checks and +-500 kb / +-2 Mb regional FWER audit (strictly separating matched adult ewe_CG from adult-only proxies)."},
        {"Sheet": "Table_S9_NearbySVs", "Description": "Regional annotation catalog of 83 PRJEB94328 SV300 variants within +-500 kb of prioritized QTL peaks."},
        {"Sheet": "Table_S10_SheepGTEx_Coexpr", "Description": "Top 200 significant SheepGTEx v0 co-expression pairs (|r| >= 0.25, BH-FDR < 0.05) across 13 focal tissues."},
        {"Sheet": "Table_S11_PhenoMap_DirMat", "Description": "Explicit phenotype-to-genotype genetic mapping (direct vs. maternal) and matched lamb-dam joint LMM (y_lamb ~ SNP_lamb + SNP_dam + GRM, n=126-127 pairs)."},
        {"Sheet": "Table_S12_LOFO_Bootstrap", "Description": "Complete lead-SNP genotype summaries, leave-one-family-out (LOFO) sensitivity, and 1,000-replicate family-cluster bootstrap 95% CIs for beta and PVE."},
        {"Sheet": "Table_S13_Longitudinal_Mix", "Description": "Kronecker repeated-measures SNP x Age mixed model (n=138 lambs x 3 ages) and baseline-adjusted ANCOVA LMM validation (including rs402620672 juvenile negative control)."},
        {"Sheet": "Table_S14_SuSiE_CondGWAS", "Description": "Stage 3 regional Meff FWER thresholds, MG-LD conditional GWAS, SuSiE IBSS 95% credible sets, and variants with PIP >= 0.01."},
        {"Sheet": "Table_S15_Masking_5Seed", "Description": "Five-seed sequence imputation masking accuracy (r^2, dosage concordance, hardcall accuracy, non-ref sensitivity) stratified by MAF, local LD quartile, and genotype class."},
        {"Sheet": "Table_S16_LDPhase_GREMLCI", "Description": "MG vs. Hu cross-breed LD phase correlation (r_phase) across distance bins, plus exact REML profile-likelihood 95% CIs for univariate h2 and bivariate r_g."},
        {"Sheet": "Table_S17_SelDown_Audits", "Description": "10-replicate equal-size (n=28) downsampling Fst stability, SheepGTEx eQTL/colocalization provenance, SV300 sample-ID audit, and 24-anchor gene list audit."},
        {"Sheet": "Table_S18_MongWGS_TruthVal", "Description": "Independent public Mongolian WGS (iSheep, n=23 Core / n=38 Extended) non-chip imputation truth validation (GQ>=20 DP>=6), SuSiE CS variant-by-variant recovery, and direct individual-level INDEL/52-bp DEL LD audit."},
    ])

    wb_sup = Workbook()
    wb_sup.remove(wb_sup.active)
    sheets = [
        ("Contents", contents, "Additional file 2. Supplementary Tables S1-S18 Index (Genetics Selection Evolution)."),
        ("Table_S1_Stage1_Null10k", s1, "Table S1. Stage 1 (42 continuous raw traits) 10,000-replicate correlated joint null calibration with Monte Carlo uncertainty."),
        ("Table_S2_4ModelSens", s2, "Table S2. Four-model sensitivity comparison (Full GRM, LOCO, GRM+PC5, LM+PC5)."),
        ("Table_S3_PlateQC", s3_plate, "Table S3. Leave-one-plate-out and plate-fixed-effect LMM sensitivity analysis."),
        ("Table_S4_Breed4Div", s4_div, "Table S4. Four-breed genomic diversity, heterozygosity, ROH inbreeding (F_ROH), and pi summary (n = 470)."),
        ("Table_S5_SelOverlap", s5_sel, "Table S5. Full-sample selection signature overlap (|iHS|, Fst, XP-EHH, ROH) at GWAS loci and BMPR1B (FecB)."),
        ("Table_S6_Stage2_Null10k", s6_comb, "Table S6. Stage 2 (13 derived traits) 10,000-replicate joint null calibration and hierarchical 5% FWER thresholds."),
        ("Table_S7_ImputedTop", s7_imp, "Table S7. Top Beagle v5.5 sequence-imputed regional association signals (DR2 >= 0.6, MAF >= 0.05, ARS-UI_Ramb_v2.0)."),
        ("Table_S8_Hu300_Audit", s8_hu, "Table S8. Hu 300 WGS cross-breed lead-SNP checks and +-500 kb / +-2 Mb regional FWER audit."),
        ("Table_S9_NearbySVs", s9_sv, "Table S9. Regional annotation catalog of 83 PRJEB94328 SV300 variants within +-500 kb."),
        ("Table_S10_SheepGTEx_Coexpr", s10_gtex, "Table S10. Top 200 SheepGTEx v0 co-expression pairs (|r| >= 0.25, BH-FDR < 0.05) across 13 focal tissues."),
        ("Table_S11_PhenoMap_DirMat", s11, "Table S11. Phenotype-to-genotype direct/maternal mapping and matched lamb-dam joint LMM (n = 126-127 pairs)."),
        ("Table_S12_LOFO_Bootstrap", s12, "Table S12. Lead SNP genotype statistics, LOFO sensitivity, and 1,000x family-cluster bootstrap 95% CIs."),
        ("Table_S13_Longitudinal_Mix", s13, "Table S13. Longitudinal Kronecker repeated-measures SNP x Age mixed model and baseline-adjusted ANCOVA LMM."),
        ("Table_S14_SuSiE_CondGWAS", s14, "Table S14. Stage 3 regional Meff, MG-LD conditional GWAS, SuSiE IBSS 95% credible sets, and PIP >= 0.01 SNPs."),
        ("Table_S15_Masking_5Seed", s15, "Table S15. Five-seed MAF-, LD-quartile-, and genotype-class-stratified sequence imputation masking validation."),
        ("Table_S16_LDPhase_GREMLCI", s16, "Table S16. Cross-breed LD phase correlation (r_phase, MG vs HU) and exact REML profile-likelihood 95% CIs."),
        ("Table_S17_SelDown_Audits", s17, "Table S17. Equal-size (n=28) downsampling Fst stability, SheepGTEx eQTL provenance, SV300 ID audit, and 24-anchor gene list."),
        ("Table_S18_MongWGS_TruthVal", s18, "Table S18. Independent public Mongolian WGS (iSheep, n=23/38) non-chip imputation validation, SuSiE CS recovery, and direct INDEL/52-bp DEL LD audit."),
    ]
    for sname, df, title in sheets:
        ws = wb_sup.create_sheet(sname)
        style_sheet(ws, df, title)
    out_sup = ADD_OUT / "Additional_file_2_Supplementary_Tables.xlsx"
    wb_sup.save(out_sup)
    print(f"Built {out_sup.name} ({out_sup.stat().st_size / 1e3:.1f} KB, {len(sheets)} sheets).")


if __name__ == "__main__":
    package_main_figures()
    build_additional_file_1()
    build_tables()
