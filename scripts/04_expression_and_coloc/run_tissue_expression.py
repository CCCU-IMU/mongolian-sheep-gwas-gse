"""Step 3: SheepGTEx 51-tissue expression detection & within-tissue co-expression analysis."""
from pathlib import Path
import gzip
import io
import tarfile
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
TAR_PATH = ROOT / "13 GWAS_三候选区间/public/input/SheepGTEx_v0.Gene.TMM.tar.gz"
OUT = Path(__file__).resolve().parent

CANDIDATES = [
    "MCTP2", "SLCO3A1", "LBP", "BPI", "EBF1", "MAP2K4",
    "PARD3B", "GPC5", "COQ5", "DYNLL1", "CAND2", "TMEM40",
    "LCORL", "NCAPG", "BMPR1B",
]

ANCHORS = [
    "IGF1", "IGF2", "GHR", "GH1", "MSTN", "MYOD1", "MYOG",
    "PPARG", "FABP4", "ADIPOQ", "COL1A1", "RUNX2", "BMP2", "BMP4",
    "SOX9", "FGFR3", "LCORL", "NCAPG", "BMPR1B", "ESR1",
]

FOCAL_CANDS = ["MCTP2", "SLCO3A1", "LBP", "BPI", "EBF1", "MAP2K4"]
COEXPR_TISSUES = {
    "Muscle", "Longissimus_muscle", "Adipose", "Intermuscular_adipose",
    "Subcutaneous_adipose", "Liver", "Kidney", "Heart", "Lung",
    "Ovary", "Uterus", "Duodenum", "Pituitary",
}

ALL_QUERY = set(CANDIDATES) | set(ANCHORS)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def main():
    presence_rows = []
    coexpr_rows = []

    with tarfile.open(TAR_PATH, "r:gz") as tf:
        members = sorted([m for m in tf.getmembers() if m.name.endswith(".expression.bed.gz")], key=lambda x: x.name)
        for m in members:
            tissue = m.name.replace(".expression.bed.gz", "")
            raw_bytes = tf.extractfile(m).read()
            gene_vecs = {}
            n_samples = 0
            n_total_genes = 0
            with gzip.open(io.BytesIO(raw_bytes), "rt") as gz:
                hdr = gz.readline().rstrip("\n").split("\t")
                n_samples = len(hdr) - 4
                for line in gz:
                    n_total_genes += 1
                    parts = line.rstrip("\n").split("\t", 4)
                    gene = parts[3]
                    if gene in ALL_QUERY:
                        vals = np.fromstring(parts[4], sep="\t", dtype=float)
                        gene_vecs[gene] = vals

            for g in CANDIDATES:
                if g in gene_vecs:
                    v = gene_vecs[g]
                    v_min = float(v.min())
                    frac_above_floor = float(np.mean(v > v_min + 1e-12))
                    frac_above_zero = float(np.mean(v > 0.0))
                    # Rank-tie fraction at minimum indicates zero-TPM ties before INT
                    n_at_min = int(np.sum(np.isclose(v, v_min, atol=1e-10)))
                    presence_rows.append({
                        "tissue": tissue,
                        "n_samples": n_samples,
                        "n_genes_in_tmm": n_total_genes,
                        "gene": g,
                        "detected_in_tmm": True,
                        "n_at_floor": n_at_min,
                        "frac_above_floor": frac_above_floor,
                        "frac_above_zero": frac_above_zero,
                        "iqr_int": float(np.percentile(v, 75) - np.percentile(v, 25)),
                    })
                else:
                    presence_rows.append({
                        "tissue": tissue,
                        "n_samples": n_samples,
                        "n_genes_in_tmm": n_total_genes,
                        "gene": g,
                        "detected_in_tmm": False,
                        "n_at_floor": n_samples,
                        "frac_above_floor": 0.0,
                        "frac_above_zero": 0.0,
                        "iqr_int": np.nan,
                    })

            if tissue in COEXPR_TISSUES:
                targets = sorted(set(ANCHORS) | set(FOCAL_CANDS))
                for fg in FOCAL_CANDS:
                    if fg not in gene_vecs:
                        continue
                    x = gene_vecs[fg]
                    for ag in targets:
                        if ag == fg or ag not in gene_vecs:
                            continue
                        y = gene_vecs[ag]
                        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
                            continue
                        r, p = pearsonr(x, y)
                        coexpr_rows.append({
                            "tissue": tissue,
                            "n_samples": n_samples,
                            "focal_gene": fg,
                            "anchor_gene": ag,
                            "pearson_r": float(r),
                            "p": float(p),
                        })

    pres_df = pd.DataFrame(presence_rows)
    pres_df.to_csv(OUT / "candidate_tissue_tmm.tsv", sep="\t", index=False)

    co_df = pd.DataFrame(coexpr_rows)
    co_df["fdr_bh"] = bh_fdr(co_df["p"].to_numpy())
    co_df.sort_values(["focal_gene", "p"]).to_csv(OUT / "candidate_coexpression.tsv", sep="\t", index=False)

    # Summary of tissue detection counts per candidate gene
    summary = pres_df.groupby("gene", as_index=False).agg(
        tissues_detected=("detected_in_tmm", "sum"),
        tissues_total=("detected_in_tmm", "count"),
        mean_frac_above_floor=("frac_above_floor", "mean"),
    ).sort_values("tissues_detected", ascending=False)
    summary.to_csv(OUT / "candidate_detection_summary.tsv", sep="\t", index=False)
    print(summary.to_string(index=False))

    # Print top co-expression hits for MCTP2, SLCO3A1, LBP, BPI, EBF1
    for fg in ["MCTP2", "SLCO3A1", "LBP", "BPI", "EBF1", "MAP2K4"]:
        sub = co_df[(co_df["focal_gene"] == fg) & (co_df["fdr_bh"] < 0.05)].sort_values("p")
        print(f"\nTop co-expressed anchors for {fg} (FDR < 0.05, total={len(sub)}):")
        print(sub.head(6)[["tissue", "n_samples", "anchor_gene", "pearson_r", "p", "fdr_bh"]].to_string(index=False))

    # Plot: Left = 51-tissue expression detection matrix (frac_above_floor), Right = Key tissue co-expression heatmap
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    piv = pres_df.pivot(index="tissue", columns="gene", values="frac_above_floor")[CANDIDATES]
    # Order tissues with focal physiological tissues at top
    prio = [
        "Muscle", "Longissimus_muscle", "Heart", "Artery",
        "Adipose", "Intermuscular_adipose", "Subcutaneous_adipose", "Tail_adipose", "Perirenal_adipose", "Caul_adipose",
        "Liver", "Kidney", "Lung", "Duodenum", "Jejunum", "Ileum", "Colon", "Rumen",
        "Ovary", "Ovarian_follicle", "Granulosa_cell", "Uterus", "Oviduct", "Pituitary", "Hypothalamus",
    ]
    rest = [t for t in piv.index if t not in prio]
    tissue_order = [t for t in prio if t in piv.index] + sorted(rest)
    piv = piv.loc[tissue_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 11), gridspec_kw={"width_ratios": [1.15, 1.0]})
    im1 = ax1.imshow(piv.to_numpy(), cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(len(CANDIDATES)))
    ax1.set_xticklabels(CANDIDATES, rotation=35, ha="right", fontsize=8.5)
    ax1.set_yticks(range(len(tissue_order)))
    ax1.set_yticklabels(tissue_order, fontsize=7.5)
    ax1.set_title("A. SheepGTEx 51-Tissue Detection & Active Fraction\n(0 = filtered out / unexpressed; 1 = expressed in 100% samples)", fontweight="bold", loc="left", fontsize=10)
    fig.colorbar(im1, ax=ax1, fraction=0.035, pad=0.02, label="Non-floor sample fraction")

    # Right panel: Co-expression of MCTP2 & SLCO3A1 with growth/adipose/bone/repro anchors across key tissues
    sel_tissues = ["Muscle", "Longissimus_muscle", "Adipose", "Intermuscular_adipose", "Liver", "Kidney", "Ovary", "Duodenum"]
    anchors_plot = ["IGF1", "IGF2", "GHR", "MSTN", "MYOD1", "PPARG", "FABP4", "ADIPOQ", "COL1A1", "RUNX2", "BMP2", "BMP4", "SOX9", "LCORL", "NCAPG", "BMPR1B"]
    pair_cols = []
    pair_labels = []
    for fg in ["MCTP2", "SLCO3A1", "EBF1", "MAP2K4"]:
        for t in ["Muscle", "Adipose", "Liver", "Kidney", "Ovary"]:
            if fg == "MCTP2" and t in ("Muscle", "Adipose", "Liver", "Ovary"):
                pair_cols.append((fg, t))
                pair_labels.append(f"MCTP2\n{t}")
            elif fg == "SLCO3A1" and t in ("Muscle", "Adipose", "Kidney", "Liver"):
                pair_cols.append((fg, t))
                pair_labels.append(f"SLCO3A1\n{t}")
            elif fg == "EBF1" and t in ("Ovary", "Adipose"):
                pair_cols.append((fg, t))
                pair_labels.append(f"EBF1\n{t}")
            elif fg == "MAP2K4" and t in ("Muscle", "Adipose"):
                pair_cols.append((fg, t))
                pair_labels.append(f"MAP2K4\n{t}")

    mat_r = np.full((len(anchors_plot), len(pair_cols)), np.nan)
    mat_fdr = np.full((len(anchors_plot), len(pair_cols)), 1.0)
    co_idx = co_df.set_index(["focal_gene", "tissue", "anchor_gene"])
    for j, (fg, t) in enumerate(pair_cols):
        for i, ag in enumerate(anchors_plot):
            if (fg, t, ag) in co_idx.index:
                rec = co_idx.loc[(fg, t, ag)]
                mat_r[i, j] = rec["pearson_r"]
                mat_fdr[i, j] = rec["fdr_bh"]

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#eeeeee")
    im2 = ax2.imshow(mat_r, cmap=cmap, vmin=-0.75, vmax=0.75, aspect="auto")
    ax2.set_xticks(range(len(pair_cols)))
    ax2.set_xticklabels(pair_labels, fontsize=8, rotation=30, ha="right")
    ax2.set_yticks(range(len(anchors_plot)))
    ax2.set_yticklabels(anchors_plot, fontsize=8.5)
    for i in range(len(anchors_plot)):
        for j in range(len(pair_cols)):
            if np.isfinite(mat_r[i, j]) and mat_fdr[i, j] < 0.01:
                ax2.text(j, i, "*" if mat_fdr[i, j] >= 1e-4 else "**", ha="center", va="center", fontsize=8, fontweight="bold")
    ax2.set_title("B. Within-Tissue Co-Expression (INT-TMM Pearson r)\nwith Skeletal / Adipose / Somatotropic Anchors (* FDR<0.01, ** FDR<1e-4)", fontweight="bold", loc="left", fontsize=10)
    fig.colorbar(im2, ax=ax2, fraction=0.035, pad=0.02, label="Pearson r")

    plt.tight_layout()
    fig.savefig(OUT / "fig_sheepgtex_expression.png", dpi=300)
    fig.savefig(OUT / "fig_sheepgtex_expression.pdf")
    plt.close(fig)
    print("Step 3 completed successfully.")


if __name__ == "__main__":
    main()
