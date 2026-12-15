#!/usr/bin/env python3
"""
Parse TCGA PanCanAtlas Open-Tier mc3.v0.2.8.PUBLIC.xena.gz (61.5 MB) to compute
exact per-tumor WES + 4-panel + DFCI in-silico CDS downsampled mutation counts
(nonsynonymous & synonymous separately!) across all ~10,200 TCGA WES tumors.
"""
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path
import pandas as pd

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
VAL_DIR = RAW_DIR / "validation"
PAN_DIR = RAW_DIR / "panels"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"

NONSYN_VC = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
}
SYN_VC = {"Silent"}

ALIAS_REV = {
    "KMT2A": "MLL", "KMT2D": "MLL2", "KMT2C": "MLL3", "KMT2B": "MLL4",
    "H3-3A": "H3F3A", "H3-3B": "H3F3B", "PRKN": "PARK2", "NSD2": "WHSC1",
    "NSD3": "WHSC1L1", "AMER1": "FAM123B", "EMSY": "C11orf30", "TENT5C": "FAM46C",
    "ADGRA2": "GPR124", "ELOC": "TCEB1", "COP1": "RFWD2", "PAK5": "PAK7",
    "MRE11": "MRE11A", "ABRAXAS1": "FAM175A", "SEPTIN9": "SEPT9",
}


def load_panels():
    df_uc = pd.read_csv(PAN_DIR / "ucladx_cancer_genes_review.txt", sep="\t")
    raw = {
        "f1cdx_324": set(df_uc.loc[df_uc["fmi_cdx_324"] == 1, "Gene"].dropna()),
        "tso500_523": set(df_uc.loc[df_uc["trusight_523"] == 1, "Gene"].dropna()),
        "dfci_447": set(df_uc.loc[df_uc["profile_447"] == 1, "Gene"].dropna()),
        "impact_505": set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_IMPACT505.json").read_text())["genes"]),
        "origimed_450": set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_pan_origimed_2020_panel.json").read_text())["genes"]),
    }
    out = {}
    for k, s in raw.items():
        es = set(s)
        for a, b in ALIAS_REV.items():
            if a in s:
                es.add(b)
            if b in s:
                es.add(a)
        out[k] = es
    out["shared_295"] = out["origimed_450"] & out["impact_505"]
    out["inter4_242"] = out["f1cdx_324"] & out["tso500_523"] & out["impact_505"] & out["origimed_450"]
    return out


def main():
    t0 = time.time()
    panels = load_panels()
    s_f1, s_imp, s_ori, s_tso, s_dfci, s_295, s_242 = (
        panels["f1cdx_324"], panels["impact_505"], panels["origimed_450"],
        panels["tso500_523"], panels["dfci_447"], panels["shared_295"], panels["inter4_242"]
    )
    counts = defaultdict(lambda: [0] * 14)
    # 0:wes_ns, 1:wes_sy, 2:f1_ns, 3:f1_sy, 4:imp_ns, 5:imp_sy, 6:ori_ns, 7:ori_sy, 8:tso_ns, 9:tso_sy, 10:dfci_ns, 11:dfci_sy, 12:s295_ns, 13:s242_ns
    n_rows = 0
    with gzip.open(VAL_DIR / "mc3.v0.2.8.PUBLIC.xena.gz", "rt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        isamp = hdr.index("sample")
        igene = hdr.index("gene")
        ieff = hdr.index("effect")
        for line in f:
            n_rows += 1
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) <= ieff:
                continue
            eff = cols[ieff]
            is_ns = eff in NONSYN_VC
            is_sy = eff in SYN_VC
            if not is_ns and not is_sy:
                continue
            sb = cols[isamp]
            g = cols[igene]
            arr = counts[sb]
            if is_ns:
                arr[0] += 1
                if g in s_f1: arr[2] += 1
                if g in s_imp: arr[4] += 1
                if g in s_ori: arr[6] += 1
                if g in s_tso: arr[8] += 1
                if g in s_dfci: arr[10] += 1
                if g in s_295: arr[12] += 1
                if g in s_242: arr[13] += 1
            else:
                arr[1] += 1
                if g in s_f1: arr[3] += 1
                if g in s_imp: arr[5] += 1
                if g in s_ori: arr[7] += 1
                if g in s_tso: arr[9] += 1
                if g in s_dfci: arr[11] += 1

    cols_out = [
        "sampleId", "patientId",
        "wes_nonsyn", "wes_syn",
        "f1cdx_324_nonsyn", "f1cdx_324_syn",
        "impact_505_nonsyn", "impact_505_syn",
        "origimed_450_nonsyn", "origimed_450_syn",
        "tso500_523_nonsyn", "tso500_523_syn",
        "dfci_447_nonsyn", "dfci_447_syn",
        "shared_295_nonsyn", "inter4_242_nonsyn",
    ]
    rows = [[sb, sb[:12]] + arr for sb, arr in counts.items()]
    df = pd.DataFrame(rows, columns=cols_out)
    out_p = RES_DIR / "tcga_mc3_4panel_counts.tsv"
    df.to_csv(out_p, sep="\t", index=False)
    print(f"DONE TCGA MC3 4-panel downsampling: {n_rows:,} variants -> {len(df):,} TCGA WES tumors in {time.time()-t0:.1f}s -> {out_p}", flush=True)
    print(df[["wes_nonsyn", "f1cdx_324_nonsyn", "impact_505_nonsyn", "origimed_450_nonsyn", "tso500_523_nonsyn"]].describe().round(2))


if __name__ == "__main__":
    main()
