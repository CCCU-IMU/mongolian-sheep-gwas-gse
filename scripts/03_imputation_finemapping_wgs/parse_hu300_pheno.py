"""Parse Hu sheep 558-animal Supplement-7 PDF and align with PRJEB94328 300-WGS VCF IDs."""
import argparse
from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd


def parse_pdf_rows(pdf_path: Path) -> pd.DataFrame:
    txt = subprocess.check_output(["pdftotext", "-layout", str(pdf_path), "-"], text=True)
    rows = []
    # Expected columns:
    # ID, sex, birth date, age_months, BW, BH, BL, CG, CBC, age_lambing, lambing_date, litter_size, teat_number
    pat = re.compile(
        r"^\s*([A-Z]\d{5,8})\s+(ewe|ram)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$"
    )
    for line in txt.splitlines():
        m = pat.match(line)
        if not m:
            continue
        vals = [None if v == "NA" else v for v in m.groups()]
        rows.append({
            "sample_id": vals[0],
            "sex": vals[1],
            "birth_date": vals[2],
            "age_months": float(vals[3]) if vals[3] is not None else np.nan,
            "BW": float(vals[4]) if vals[4] is not None else np.nan,
            "BH": float(vals[5]) if vals[5] is not None else np.nan,
            "BL": float(vals[6]) if vals[6] is not None else np.nan,
            "CG": float(vals[7]) if vals[7] is not None else np.nan,
            "CBC": float(vals[8]) if vals[8] is not None else np.nan,
            "age_lambing": float(vals[9]) if vals[9] is not None else np.nan,
            "lambing_date": vals[10],
            "litter_size": float(vals[11]) if vals[11] is not None else np.nan,
            "teat_number": float(vals[12]) if vals[12] is not None else np.nan,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No phenotype rows parsed from Supplement-7 PDF")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--vcf", required=True)
    ap.add_argument("--bcftools", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = parse_pdf_rows(Path(args.pdf))
    df.to_csv(outdir / "hu558_pheno_parsed.tsv", sep="\t", index=False)

    vcf_samples = subprocess.check_output(
        [args.bcftools, "query", "-l", args.vcf], text=True
    ).splitlines()
    vcf_map = {s.replace("0_", "", 1): s for s in vcf_samples}

    df["vcf_id"] = df["sample_id"].map(vcf_map)
    matched = df[df["vcf_id"].notna()].copy()
    matched = matched.drop_duplicates(subset=["vcf_id"]).reset_index(drop=True)
    matched["sex_num"] = matched["sex"].map({"ewe": 0.0, "ram": 1.0})
    matched.to_csv(outdir / "hu300_matched_pheno.tsv", sep="\t", index=False)

    # Write sample keep list for bcftools / plink2
    matched[["vcf_id"]].to_csv(outdir / "hu300_keep_vcf.txt", sep="\t", index=False, header=False)
    # PLINK2 keep (FID=0 IID=sample or vcf_id depending on --double-id)
    pd.DataFrame({"FID": matched["vcf_id"], "IID": matched["vcf_id"]}).to_csv(
        outdir / "hu300_keep_plink.txt", sep="\t", index=False, header=False
    )

    ewes = matched[matched["sex"] == "ewe"].copy()
    ewes.to_csv(outdir / "hu300_matched_ewes.tsv", sep="\t", index=False)

    print(f"Parsed Supplement-7 rows: {len(df)}")
    print(f"VCF samples: {len(vcf_samples)}, Matched unique: {len(matched)} (ewes={len(ewes)}, rams={(matched['sex']=='ram').sum()})")
    print("Matched CG non-missing:", matched["CG"].notna().sum(), "ewes CG non-missing:", ewes["CG"].notna().sum())


if __name__ == "__main__":
    main()
