"""Lift chip chr18 & chr13 (Oar_v3.1) to ARS-UI_Ramb_v2.0, harmonize with Hu 300 WGS VCF, and prepare Beagle input."""
import argparse
from bisect import bisect_left
import gzip
from pathlib import Path
import numpy as np
import pandas as pd


COMP = str.maketrans("ACGT", "TGCA")


def load_chain_sites(chain_path: Path, bim_df: pd.DataFrame):
    sites = {}
    for ch, grp in bim_df.groupby("chr"):
        sites[f"chr{ch}"] = sorted([(int(p) - 1, mid) for p, mid in zip(grp["pos"], grp["id"])])
    positions = {c: [x[0] for x in lst] for c, lst in sites.items()}
    mapped = {}
    with gzip.open(chain_path, "rt") as f:
        chrom = None
        start = target = target_size = 0
        qstrand = "+"
        acc = ""
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "chain":
                _, _, chrom, _, tstrand, tstart, _, acc, qsize, qstrand, qstart, _, _ = parts
                assert tstrand == "+"
                start, target, target_size = int(tstart), int(qstart), int(qsize)
                continue
            if chrom not in sites:
                continue
            size = int(parts[0])
            idx = bisect_left(positions[chrom], start)
            while idx < len(sites[chrom]) and positions[chrom][idx] < start + size:
                old, marker = sites[chrom][idx]
                pos = target + old - start
                if qstrand == "-":
                    pos = target_size - 1 - pos
                mapped.setdefault(marker, set()).add((acc, pos + 1, qstrand))
                idx += 1
            if len(parts) == 3:
                start += size + int(parts[1])
                target += size + int(parts[2])
    return mapped


def read_bed_subset(prefix: Path, marker_indices: np.ndarray, sample_indices: np.ndarray, total_snps: int, total_ind: int):
    bed = np.fromfile(prefix.with_suffix(".bed"), dtype=np.uint8)
    assert bed[:3].tolist() == [108, 27, 1]
    bytes_per_snp = (total_ind + 3) // 4
    packed = bed[3:].reshape(total_snps, bytes_per_snp)[marker_indices]
    codes = (packed[:, :, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
    calls = np.array([2, -1, 1, 0], dtype=np.int8)[codes.reshape(len(marker_indices), -1)[:, :total_ind]]
    return calls[:, sample_indices]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plink-prefix", required=True)
    ap.add_argument("--samples-tsv", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--ref-sites", required=True, help="Tab-separated CHROM POS REF ALT from Hu300 VCF (chr18 & chr13)")
    ap.add_argument("--chrom", type=int, required=True, choices=[13, 18])
    ap.add_argument("--ref-acc", required=True, help="NC_056071.1 for 18, NC_056066.1 for 13")
    ap.add_argument("--out-vcf", required=True)
    args = ap.parse_args()

    prefix = Path(args.plink_prefix)
    bim = pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None,
                      names=["chr", "id", "cm", "pos", "a1", "a2"])
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None, dtype=str,
                      names=["fid", "iid", "pid", "mid", "sex", "pheno"])
    samples = pd.read_csv(args.samples_tsv, sep="\t").set_index("IID")
    keep_mask = (
        samples.loc[fam["iid"], "in_main_qc"].eq(1)
        | (samples.loc[fam["iid"], "population"].eq("HU") & (samples.loc[fam["iid"], "call_rate"] >= 0.90) & samples.loc[fam["iid"], "duplicate_of"].isna())
    ).to_numpy()
    sample_idx = np.flatnonzero(keep_mask)
    keep_iids = fam.iloc[sample_idx]["iid"].tolist()

    # Filter chromosome SNPs with high call rate & non-ambiguous check against ref panel
    chr_mask = (bim["chr"] == args.chrom).to_numpy()
    chr_bim = bim.loc[chr_mask].copy()
    mapped = load_chain_sites(Path(args.chain), chr_bim)

    ref_df = pd.read_csv(args.ref_sites, sep="\t", header=None, names=["acc", "pos", "ref", "alt"])
    ref_df = ref_df[(ref_df["acc"] == args.ref_acc) & (ref_df["ref"].str.len() == 1) & (ref_df["alt"].str.len() == 1)]
    ref_lookup = {}
    for acc, pos, ref, alt in ref_df.itertuples(index=False):
        ref_lookup[(acc, int(pos))] = (ref.upper(), alt.upper())

    calls = read_bed_subset(prefix, np.flatnonzero(chr_mask), sample_idx, len(bim), len(fam))

    # Build harmonized VCF records
    records = []
    seen_pos = set()
    for i, row in enumerate(chr_bim.itertuples(index=False)):
        m = row.id
        hits = mapped.get(m, set())
        if len(hits) != 1:
            continue
        acc, pos, strand = next(iter(hits))
        if acc != args.ref_acc or pos in seen_pos:
            continue
        if (acc, pos) not in ref_lookup:
            continue
        g = calls[i]
        call_rate = float((g >= 0).mean())
        if call_rate < 0.95:
            continue
        a1 = row.a1.upper()
        a2 = row.a2.upper()
        if strand == "-":
            a1 = a1.translate(COMP)
            a2 = a2.translate(COMP)
        ref, alt = ref_lookup[(acc, pos)]
        # Skip A/T or C/G palindromic SNPs to avoid strand ambiguity during imputation
        if {a1, a2} in ({"A", "T"}, {"C", "G"}):
            continue
        # Match alleles: g encodes count of a1 (2=a1/a1, 1=a1/a2, 0=a2/a2)
        if a1 == alt and a2 == ref:
            flip = False
        elif a1 == ref and a2 == alt:
            flip = True
        else:
            continue
        seen_pos.add(pos)
        gt_strs = []
        for val in g:
            if val < 0:
                gt_strs.append("./.")
            elif not flip:
                gt_strs.append("1/1" if val == 2 else ("0/1" if val == 1 else "0/0"))
            else:
                gt_strs.append("0/0" if val == 2 else ("0/1" if val == 1 else "1/1"))
        records.append((pos, f"{acc}\t{pos}\t{m}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t" + "\t".join(gt_strs)))

    records.sort(key=lambda x: x[0])
    out_path = Path(args.out_vcf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt") as out:
        out.write("##fileformat=VCFv4.2\n")
        out.write(f"##contig=<ID={args.ref_acc}>\n")
        out.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(keep_iids) + "\n")
        for _, line in records:
            out.write(line + "\n")
    print(f"Chr{args.chrom} ({args.ref_acc}): wrote {len(records)} harmonized SNPs for {len(keep_iids)} samples to {out_path}")


if __name__ == "__main__":
    main()
