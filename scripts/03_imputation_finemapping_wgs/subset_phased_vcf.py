"""Split a Beagle-phased chromosome VCF into breed VCFs and selscan .map without bcftools header issues."""
import argparse
import gzip
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vcf", required=True)
    ap.add_argument("--chrom", required=True)
    ap.add_argument("--phased-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--breeds", nargs="+", default=["MAIN", "HU", "STH", "EF"])
    args = ap.parse_args()

    phased_dir = Path(args.phased_dir)
    work_dir = Path(args.work_dir)

    keep_sets = {}
    for b in args.breeds:
        ids = (work_dir / f"vcf_ids_{b}.txt").read_text().splitlines()
        keep_sets[b] = {x.strip() for x in ids if x.strip()}

    map_path = phased_dir / f"chr{args.chrom}.map"
    out_handles = {
        b: gzip.open(phased_dir / f"{b}_chr{args.chrom}.vcf.gz", "wt")
        for b in args.breeds
    }
    col_indices = {}
    saw_contig = False

    try:
        with gzip.open(args.vcf, "rt") as fin, open(map_path, "w") as fmap:
            for line in fin:
                if line.startswith("##"):
                    if line.startswith("##contig="):
                        saw_contig = True
                    for h in out_handles.values():
                        h.write(line)
                    continue
                if line.startswith("#CHROM"):
                    if not saw_contig:
                        contig_line = f"##contig=<ID={args.chrom},length=300000000>\n"
                        for h in out_handles.values():
                            h.write(contig_line)
                    cols = line.rstrip("\n").split("\t")
                    samples = cols[9:]
                    for b, kset in keep_sets.items():
                        col_indices[b] = [9 + i for i, s in enumerate(samples) if s in kset]
                        if not col_indices[b]:
                            raise RuntimeError(f"Zero matching samples for breed {b} in {args.vcf}")
                        hdr = cols[:9] + [cols[idx] for idx in col_indices[b]]
                        out_handles[b].write("\t".join(hdr) + "\n")
                    continue

                cols = line.rstrip("\n").split("\t")
                ch, pos_s, vid = cols[0], cols[1], cols[2]
                pos_i = int(pos_s)
                fmap.write(f"{ch}\t{vid}\t{pos_i / 1e6:.6f}\t{pos_s}\n")
                prefix = cols[:9]
                for b, idxs in col_indices.items():
                    out_handles[b].write("\t".join(prefix + [cols[idx] for idx in idxs]) + "\n")
    finally:
        for h in out_handles.values():
            h.close()


if __name__ == "__main__":
    main()
