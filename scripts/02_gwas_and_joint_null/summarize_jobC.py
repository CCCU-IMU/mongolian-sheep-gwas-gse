"""Compact aggregator for Job C (GCTA univariate/bivariate GREML, GEMMA mvLMM, derived traits, joint null)."""
import argparse
import gzip
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

FOCUS_LOCI = [
    ("ewe_CG_OAR18_11.40Mb", 18, 11397385, "Affx-281248846"),
    ("CG_3m_OAR18_14.29Mb_SLCO3A1", 18, 14289132, "Affx-281082511"),
    ("BW_3m6m_OAR13_66.81Mb_LBP_BPI", 13, 66811533, "Affx-281259262"),
]


def parse_univariate_hsq(out_dir: Path):
    rows = []
    for f in sorted(out_dir.glob("greml_*.hsq")):
        trait = f.stem.replace("greml_", "")
        rec = {"trait": trait}
        for ln in f.read_text().splitlines():
            p = ln.split("\t")
            if len(p) >= 3 and p[0] in ("V(G)", "V(e)", "Vp", "V(G)/Vp"):
                key = p[0].replace("(G)/Vp", "h2").replace("(G)", "Vg").replace("(e)", "Ve")
                rec[key] = float(p[1])
                rec[f"{key}_se"] = float(p[2])
            elif len(p) >= 2 and p[0] in ("LRT", "Pval", "n"):
                rec[p[0]] = float(p[1])
        rows.append(rec)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.rename(columns={"Vh2": "h2", "Vh2_se": "h2_se"})
        df.to_csv(out_dir / "jobC_greml_univariate.tsv", sep="\t", index=False)
    print(f"Parsed {len(df)} univariate GREML .hsq files.")


def parse_bivariate_hsq(out_dir: Path):
    rows = []
    for f in sorted(out_dir.glob("bivar_*.hsq")):
        pair = f.stem.replace("bivar_", "")
        rec = {"pair": pair}
        for ln in f.read_text().splitlines():
            p = ln.split("\t")
            if len(p) >= 3 and p[0] in ("V(G)/Vp_tr1", "V(G)/Vp_tr2", "rG"):
                rec[p[0]] = float(p[1])
                rec[f"{p[0]}_se"] = float(p[2])
            elif len(p) >= 2 and p[0] in ("LRT", "Pval", "n"):
                rec[p[0]] = float(p[1])
        rows.append(rec)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(out_dir / "jobC_greml_bivariate.tsv", sep="\t", index=False)
    print(f"Parsed {len(df)} bivariate GREML .hsq files.")


def summarize_assoc_files(out_dir: Path):
    sum_rows = []
    top_chunks = []
    focus_rows = []
    man_chunks = []

    files = sorted(list(out_dir.glob("mvlmm_*.assoc.txt")) + list(out_dir.glob("der_*.assoc.txt")))
    for f in files:
        model = f.name.replace(".assoc.txt", "")
        is_mv = model.startswith("mvlmm_")
        df = pd.read_csv(f, sep="\t")
        pcol = "p_wald" if "p_wald" in df.columns else ("p_lrt" if "p_lrt" in df.columns else df.columns[-1])
        pvals = pd.to_numeric(df[pcol], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(pvals) & (pvals > 0) & (pvals <= 1.0)
        df = df.loc[ok].copy()
        df["_p"] = pvals[ok]
        chisq = chi2.isf(np.clip(df["_p"].to_numpy(), 1e-300, 1.0), 1)
        lam = float(np.median(chisq) / 0.454936423119572)

        best = df.loc[df["_p"].idxmin()]
        sum_rows.append({
            "model": model,
            "kind": "mvLMM" if is_mv else "derived_LMM",
            "n_snps": len(df),
            "lambda_gc": round(lam, 4),
            "min_p": float(best["_p"]),
            "top_chr": int(best["chr"]),
            "top_pos": int(best["ps"]),
            "top_rs": str(best["rs"]),
            "n_lt_5e8": int((df["_p"] < 5e-8).sum()),
            "n_lt_1e6": int((df["_p"] < 1e-6).sum()),
            "n_lt_1e5": int((df["_p"] < 1e-5).sum()),
        })

        t50 = df.nsmallest(50, "_p")[["chr", "rs", "ps", "af", "_p"]].copy()
        t50.insert(0, "model", model)
        t50 = t50.rename(columns={"_p": "p_wald"})
        if "beta" in df.columns and "se" in df.columns:
            t50["beta"] = df.loc[t50.index, "beta"].to_numpy()
            t50["se"] = df.loc[t50.index, "se"].to_numpy()
        top_chunks.append(t50)

        for loc_name, ch, pos, lead_id in FOCUS_LOCI:
            exact = df[df["rs"] == lead_id]
            win = df[(df["chr"] == ch) & (df["ps"].between(pos - 250000, pos + 250000))]
            rec = {"model": model, "kind": "mvLMM" if is_mv else "derived_LMM", "locus": loc_name, "lead_id": lead_id}
            if not exact.empty:
                r = exact.iloc[0]
                rec["lead_p"] = float(r["_p"])
                rec["lead_af"] = float(r["af"])
                if "beta" in df.columns:
                    rec["lead_beta"] = float(r["beta"])
                    rec["lead_se"] = float(r["se"])
            else:
                rec["lead_p"] = np.nan
                rec["lead_af"] = np.nan
            if not win.empty:
                wb = win.loc[win["_p"].idxmin()]
                rec["win_min_p"] = float(wb["_p"])
                rec["win_best_rs"] = str(wb["rs"])
                rec["win_best_pos"] = int(wb["ps"])
            else:
                rec["win_min_p"] = np.nan
                rec["win_best_rs"] = ""
                rec["win_best_pos"] = np.nan
            focus_rows.append(rec)

        # Save thinned Manhattan table for mvLMMs + key derived traits
        if is_mv or model in ("der_ewe_CG_adj_BW", "der_CG_3m_adj_BW", "der_ewe_size_PC1", "der_lamb_3m_PC1"):
            keep_m = (df["_p"] < 1e-3) | ((np.arange(len(df)) % 20) == 0)
            msub = df.loc[keep_m, ["chr", "ps", "rs", "_p"]].copy()
            msub.insert(0, "model", model)
            msub = msub.rename(columns={"_p": "p_wald"})
            man_chunks.append(msub)

    pd.DataFrame(sum_rows).sort_values("min_p").to_csv(out_dir / "jobC_gwas_summary.tsv", sep="\t", index=False)
    if top_chunks:
        pd.concat(top_chunks, ignore_index=True).to_csv(out_dir / "jobC_gwas_top50.tsv", sep="\t", index=False)
    if focus_rows:
        pd.DataFrame(focus_rows).to_csv(out_dir / "jobC_focus_loci_all_models.tsv", sep="\t", index=False)
    if man_chunks:
        pd.concat(man_chunks, ignore_index=True).to_csv(
            out_dir / "jobC_manhattan_thin.tsv.gz", sep="\t", index=False, compression="gzip"
        )
    print(f"Summarized {len(files)} GEMMA assoc files.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    parse_univariate_hsq(out_dir)
    parse_bivariate_hsq(out_dir)
    summarize_assoc_files(out_dir)
    print("Job C aggregation complete.")


if __name__ == "__main__":
    main()
