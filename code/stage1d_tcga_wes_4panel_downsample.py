#!/usr/bin/env python3
"""
Stage 1D: Pull ALL 32 TCGA PanCanAtlas 2018 WES MAFs directly from cBioPortal DataHub
(exact TCGA MC3 public mutations) and perform deterministic in-silico 4-panel + DFCI
coding-exon downsampling (both nonsynonymous and total coding [nonsyn+syn]) per tumor!
Saves per-sample counts to _WORK/01_raw_data/validation/tcga_pancan_32studies_wes_panel_counts.tsv.
"""
import concurrent.futures
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
import pandas as pd

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
VAL_DIR = RAW_DIR / "validation"
PAN_DIR = RAW_DIR / "panels"
OUT_TSV = VAL_DIR / "tcga_pancan_32studies_wes_panel_counts.tsv"

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ResearchPipeline/1.0"}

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


def load_panel_sets():
    df_uc = pd.read_csv(PAN_DIR / "ucladx_cancer_genes_review.txt", sep="\t")
    panels = {
        "f1cdx_324": set(df_uc.loc[df_uc["fmi_cdx_324"] == 1, "Gene"].dropna()),
        "tso500_523": set(df_uc.loc[df_uc["trusight_523"] == 1, "Gene"].dropna()),
        "dfci_447": set(df_uc.loc[df_uc["profile_447"] == 1, "Gene"].dropna()),
        "impact_505": set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_IMPACT505.json").read_text())["genes"]),
        "origimed_450": set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_pan_origimed_2020_panel.json").read_text())["genes"]),
    }
    # Add aliases to each panel so hg19 TCGA MC3 Hugo symbols match 100%
    expanded = {}
    for k, s in panels.items():
        es = set(s)
        for new_g, old_g in ALIAS_REV.items():
            if new_g in s:
                es.add(old_g)
            if old_g in s:
                es.add(new_g)
        expanded[k] = es
    expanded["inter4_core"] = expanded["f1cdx_324"] & expanded["impact_505"] & expanded["origimed_450"] & expanded["tso500_523"]
    return expanded


def process_tcga_study(study_id: str, panel_sets: dict):
    url = f"https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/{study_id}/data_mutations.txt"
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers=UA)
            counts = defaultdict(lambda: {
                "wes_nonsyn": 0, "wes_syn": 0,
                "f1cdx_324_nonsyn": 0, "f1cdx_324_syn": 0,
                "impact_505_nonsyn": 0, "impact_505_syn": 0,
                "origimed_450_nonsyn": 0, "origimed_450_syn": 0,
                "tso500_523_nonsyn": 0, "tso500_523_syn": 0,
                "dfci_447_nonsyn": 0, "dfci_447_syn": 0,
                "inter4_core_nonsyn": 0,
                "tp53_mut": 0, "kras_mut": 0, "egfr_mut": 0, "braf_v600e": 0, "pik3ca_hot": 0, "kras_g12c": 0,
            })
            with urllib.request.urlopen(req, timeout=180) as r:
                header = None
                idx_hugo = idx_vc = idx_sb = idx_hgvsp = -1
                for raw_line in r:
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line or line.startswith("#"):
                        continue
                    cols = line.split("\t")
                    if header is None:
                        header = cols
                        idx_hugo = header.index("Hugo_Symbol")
                        idx_vc = header.index("Variant_Classification")
                        idx_sb = header.index("Tumor_Sample_Barcode")
                        idx_hgvsp = header.index("HGVSp_Short") if "HGVSp_Short" in header else -1
                        continue
                    if len(cols) <= max(idx_hugo, idx_vc, idx_sb):
                        continue
                    vc = cols[idx_vc]
                    is_ns = vc in NONSYN_VC
                    is_sy = vc in SYN_VC
                    if not is_ns and not is_sy:
                        continue
                    sb = cols[idx_sb]
                    hugo = cols[idx_hugo]
                    rec = counts[sb]
                    if is_ns:
                        rec["wes_nonsyn"] += 1
                        for pk in ("f1cdx_324", "impact_505", "origimed_450", "tso500_523", "dfci_447", "inter4_core"):
                            if hugo in panel_sets[pk]:
                                rec[f"{pk}_nonsyn"] += 1
                        if hugo == "TP53":
                            rec["tp53_mut"] = 1
                        elif hugo == "KRAS":
                            rec["kras_mut"] = 1
                            if idx_hgvsp >= 0 and len(cols) > idx_hgvsp and "G12C" in cols[idx_hgvsp]:
                                rec["kras_g12c"] = 1
                        elif hugo == "EGFR":
                            rec["egfr_mut"] = 1
                        elif hugo == "BRAF" and idx_hgvsp >= 0 and len(cols) > idx_hgvsp and "V600E" in cols[idx_hgvsp]:
                            rec["braf_v600e"] = 1
                        elif hugo == "PIK3CA" and idx_hgvsp >= 0 and len(cols) > idx_hgvsp and any(h in cols[idx_hgvsp] for h in ("H1047", "E545", "E542")):
                            rec["pik3ca_hot"] = 1
                    else:
                        rec["wes_syn"] += 1
                        for pk in ("f1cdx_324", "impact_505", "origimed_450", "tso500_523", "dfci_447"):
                            if hugo in panel_sets[pk]:
                                rec[f"{pk}_syn"] += 1
            rows = [{"studyId": study_id, "sampleId": sb, **d} for sb, d in counts.items()]
            print(f"  [OK] {study_id}: {len(rows)} WES samples downsampled", flush=True)
            return rows
        except Exception as e:
            print(f"  [retry {attempt}] {study_id}: {e}", flush=True)
            time.sleep(2 * attempt)
    return []


def main():
    t0 = time.time()
    studies = [s["studyId"] for s in json.loads((VAL_DIR / "tcga_pancan_32studies_metadata.json").read_text())]
    panel_sets = load_panel_sets()
    all_rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process_tcga_study, sid, panel_sets) for sid in studies]
        for fut in concurrent.futures.as_completed(futs):
            all_rows.extend(fut.result())
    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_TSV, sep="\t", index=False)
    print(f"DONE Stage 1D: {len(df)} TCGA WES samples across {df['studyId'].nunique()} studies in {time.time()-t0:.1f}s -> {OUT_TSV}", flush=True)


if __name__ == "__main__":
    main()
