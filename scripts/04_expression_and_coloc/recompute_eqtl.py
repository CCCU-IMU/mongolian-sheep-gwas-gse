"""Recompute public cis-eQTL statistics and compare chip coverage."""
from pathlib import Path
import gzip

import numpy as np
import pandas as pd
from scipy.stats import t

out = Path(__file__).resolve().parent
tissues = out / "input/tissues"
chrom = "chr18"
jobs = [
    ("Liver", "MCTP2", "ewe_CG", "18_12002484", "18_11652243"),
    ("Kidney", "SLCO3A1", "CG_3m", "18_14552751", "18_14510411"),
]
chip = pd.read_csv(out / "chip_to_SheepGTEx.tsv", sep="\t").dropna(subset=["new_id"])
for tissue, gene, trait, published, gwas_lead in jobs:
    prefix = tissues / "eQTL_eeQTL_isoQTL_enQTL_sQTL_stQTL" / tissue
    with gzip.open(tissues / f"{tissue}.expression.bed.gz", "rt") as f:
        header = next(f).rstrip().split("\t")
        record, = [line.rstrip().split("\t") for line in f if line.split("\t", 4)[3] == gene]
    assert record[0] == chrom
    anchor = int(record[2])
    expr = pd.Series(np.array(record[4:], dtype=float), index=header[4:])
    cov = pd.read_csv(tissues / f"eQTL/{tissue}.tsv", sep="\t", index_col=0).T
    fam = pd.read_csv(prefix.with_suffix(".fam"), sep=r"\s+", header=None)[1]
    assert expr.index.is_unique and fam.is_unique and cov.index.is_unique
    shared = fam[fam.isin(expr.index) & fam.isin(cov.index)]
    index = shared.index.to_numpy()
    y = expr.loc[shared].to_numpy()
    C = cov.loc[shared].to_numpy(dtype=float)
    assert np.isfinite(y).all() and np.isfinite(C).all()
    C = np.column_stack((np.ones(len(y)), C))
    U, D, _ = np.linalg.svd(C, full_matrices=False)
    rank = int((D > np.finfo(float).eps * max(C.shape) * D[0]).sum())
    Q = U[:, :rank]
    df = len(y) - rank - 1
    y = y - Q @ (Q.T @ y)
    rows = []
    for batch in pd.read_csv(prefix.with_suffix(".bim"), sep=r"\s+", header=None,
                             names=["chr","variant","cm","pos","a1","a2"], chunksize=200_000):
        rows.append(batch.loc[(batch.chr==chrom) & batch.pos.between(anchor-1_000_000,anchor+1_000_000)])
    bim = pd.concat(rows)
    assert bim.variant.is_unique
    stride = (len(fam)+3)//4
    with prefix.with_suffix(".bed").open("rb") as file:
        assert file.read(3) == bytes([108,27,1])
    bed = np.memmap(prefix.with_suffix(".bed"), offset=3, dtype="uint8").reshape(-1,stride)
    raw = np.array([2,np.nan,1,0])[(bed[bim.index.to_numpy()[:,None], index//4] >> (2*(index%4)))&3]
    freq = np.nanmean(raw, axis=1)/2
    n_called = np.isfinite(raw).sum(1)
    G = np.where(np.isfinite(raw), raw, 2*freq[:,None])
    G -= (G @ Q) @ Q.T
    norm = np.einsum("ij,ij->i",G,G)
    valid = (norm > 1e-8) & (np.minimum(freq,1-freq) >= .05)
    raw, G, norm, freq, n_called = raw[valid], G[valid], norm[valid], freq[valid], n_called[valid]
    result = bim.loc[valid].copy().reset_index(drop=True)
    xy = G @ y
    beta = xy/norm
    se = np.sqrt(((y @ y) - xy*beta)/df/norm)
    result = result.assign(n=len(y), n_called=n_called, df=df, a1freq=freq,
                           beta=beta, se=se, p=2*t.sf(abs(beta/se),df))
    for label, v in (("published",published),("gwas",gwas_lead)):
        idx = result.index[result.variant.eq(v)].to_list()
        result[f"panel_ld_{label}"] = (pd.DataFrame(raw.T).corrwith(pd.Series(raw[idx[0]]))**2
                                        if idx else np.nan)
    result.to_csv(out / f"{gene}_{tissue}_recomputed_cis.tsv.gz", sep="\t",index=False)
    local = pd.read_csv(out.parent / trait / "regional_snp.tsv.gz",sep="\t")
    mapped = chip.merge(local,left_on="marker",right_on="id")
    merged = mapped.merge(result,left_on="new_id",right_on="variant",suffixes=("_gwas","_eqtl"))
    same = (merged.new_A1==merged.a1_eqtl) & (merged.new_A2==merged.a2_eqtl)
    reverse = (merged.new_A1==merged.a2_eqtl) & (merged.new_A2==merged.a1_eqtl)
    compatible = merged.loc[same|reverse].copy()
    compatible["beta_eqtl_aligned"] = np.where(same.loc[compatible.index],compatible.beta_eqtl,-compatible.beta_eqtl)
    compatible.to_csv(out/f"{gene}_{tissue}_recomputed_chip_overlap.tsv",sep="\t",index=False)
    print(gene,tissue,len(y),rank,len(result),len(merged),len(compatible),flush=True)
    print(result[result.variant.isin([published,gwas_lead])].to_string(index=False),flush=True)
    print("minimum eQTL",result.loc[result.p.idxmin(),["variant","p"]].to_dict(),flush=True)
    if len(compatible):
        cols = ["variant","p_eqtl","p_gwas","ld_r2","panel_ld_published"]
        print("best chip",compatible.nsmallest(3,"p_eqtl")[cols].to_string(index=False),flush=True)
        print("max LD",compatible[["ld_r2","panel_ld_published"]].max().to_dict(),flush=True)
