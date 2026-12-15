#!/usr/bin/env python3
"""
Stage 2B: Complete Cross-Cohort MAF + Fusion + CNA Harmonization,
initial OrigiMed 30-Mb Bug Verification, 4-Layer TMB Decomposition (China OrigiMed vs
7 East Asian WES/WGS vs US-EAS vs US-EUR/AFR/SAS), and Harmonized OncoKB Tier-1 Actionability Audit.
"""
import json
import re
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
PAN_DIR = RAW_DIR / "panels"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
RES_DIR.mkdir(parents=True, exist_ok=True)

NONSYN_VC = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
}
TRUNC_VC = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site"}

ALIAS_REV = {
    "KMT2A": "MLL", "KMT2D": "MLL2", "KMT2C": "MLL3", "KMT2B": "MLL4",
    "H3-3A": "H3F3A", "H3-3B": "H3F3B", "PRKN": "PARK2", "NSD2": "WHSC1",
    "NSD3": "WHSC1L1", "AMER1": "FAM123B", "EMSY": "C11orf30", "TENT5C": "FAM46C",
    "ADGRA2": "GPR124", "ELOC": "TCEB1", "COP1": "RFWD2", "PAK5": "PAK7",
    "MRE11": "MRE11A", "ABRAXAS1": "FAM175A", "SEPTIN9": "SEPT9",
}


def safe_float(x, nd=4):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return None
    return round(float(x), nd)


def load_panel_sets():
    df_uc = pd.read_csv(PAN_DIR / "ucladx_cancer_genes_review.txt", sep="\t")
    s_f1 = set(df_uc.loc[df_uc["fmi_cdx_324"] == 1, "Gene"].dropna())
    s_tso = set(df_uc.loc[df_uc["trusight_523"] == 1, "Gene"].dropna())
    s_imp = set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_IMPACT505.json").read_text())["genes"])
    s_ori = set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_pan_origimed_2020_panel.json").read_text())["genes"])

    def expand(s):
        es = set(s)
        for a, b in ALIAS_REV.items():
            if a in s:
                es.add(b)
            if b in s:
                es.add(a)
        return es

    e_f1, e_tso, e_imp, e_ori = expand(s_f1), expand(s_tso), expand(s_imp), expand(s_ori)
    return {
        "origimed_450": e_ori,
        "impact_505": e_imp,
        "shared_ori_imp_295": e_ori & e_imp,
        "inter4_242": e_f1 & e_tso & e_imp & e_ori,
    }


def classify_actionable_mut(hugo: str, vc: str, hgvsp: str):
    """
    Harmonized deterministic OncoKB Tier-1 / FDA actionable somatic alteration rules
    applied identically across OrigiMed, 7 EAS WES/WGS, and MSK-50K MAFs.
    Returns list of matched clinical biomarker tags.
    """
    p = str(hgvsp or "").upper()
    tags = []
    if hugo == "EGFR":
        if any(k in p for k in ("L858R", "G719", "S768I", "L861Q", "T790M", "E746_", "L747_", "S752_", "T751_")) or (
            vc in ("In_Frame_Del", "In_Frame_Ins") and any(str(pos) in p for pos in range(745, 776))
        ):
            tags.append("EGFR_sensitizing_or_ex20")
    elif hugo == "KRAS":
        if "G12C" in p:
            tags.append("KRAS_G12C")
    elif hugo == "BRAF":
        # Tissue-agnostic dabrafenib plus trametinib is authorized for BRAF V600E.
        # V600K is an approved melanoma allele and is not counted as V600E.
        if "V600E" in p:
            tags.append("BRAF_V600E")
        elif "V600K" in p:
            tags.append("BRAF_V600K")
    elif hugo == "ERBB2":
        if vc in ("In_Frame_Ins", "Missense_Mutation") and any(
            k in p for k in ("Y772", "A775", "G776", "G778", "S310", "L755", "V777", "V842", "R678", "D769")
        ):
            tags.append("ERBB2_oncogenic_mut")
    elif hugo == "PIK3CA":
        if any(k in p for k in ("E542", "E545", "H1047", "C420R", "N345K", "Q546", "G1049")):
            tags.append("PIK3CA_hotspot")
    elif hugo in ("BRCA1", "BRCA2") and vc in TRUNC_VC:
        tags.append("BRCA1_2_trunc")
    elif hugo == "IDH1" and "R132" in p:
        tags.append("IDH1_R132")
    elif hugo == "IDH2" and ("R140" in p or "R172" in p):
        tags.append("IDH2_hot")
    elif hugo == "MET" and (vc == "Splice_Site" or any(k in p for k in ("D1010", "X1010", "Y1003"))):
        tags.append("MET_ex14")
    elif hugo == "FGFR3" and any(k in p for k in ("S249C", "R248C", "G370C", "Y373C")):
        tags.append("FGFR3_hotspot")
    elif hugo == "AKT1" and "E17K" in p:
        tags.append("AKT1_E17K")
    elif hugo == "ESR1" and any(k in p for k in ("Y537", "D538", "E380Q", "L536", "S463P")):
        tags.append("ESR1_LBD")
    elif hugo == "POLE" and any(k in p for k in ("P286R", "V411L", "S297F", "A456P", "S459F")):
        tags.append("POLE_exo")
    elif hugo == "KIT" and (vc in ("In_Frame_Del", "In_Frame_Ins", "Missense_Mutation") and any(str(pos) in p for pos in range(550, 580)) or "D816" in p or "K642" in p or "V559" in p or "V560" in p):
        tags.append("KIT_activating")
    return tags


def map_cancer_harmonized(ct: str) -> str:
    s = str(ct or "").strip().lower()
    if "non small cell lung" in s or "non-small cell lung" in s or "lung adeno" in s or "lung squamous" in s:
        return "NSCLC"
    if "small cell lung" in s:
        return "SCLC"
    # Small bowel, appendix, and ampulla are not colorectal carcinoma.
    if any(k in s for k in ("small bowel", "small intestine", "duodenal", "duodenum", "appendiceal", "appendix", "ampulla")):
        return "Small Bowel"
    if "colorectal" in s or "colon" in s or "rectal" in s:
        return "Colorectal"
    if "cholangio" in s or "gallbladder" in s or "bile duct" in s:
        return "Biliary/CCA"
    if "hepatocellular" in s or s == "hcc" or "liver hepatocellular" in s:
        return "HCC"
    if "hepatobiliary" in s:
        return "Hepatobiliary, unspecified"
    if "biliary" in s:
        return "Biliary/CCA"
    if "gastric" in s or "stomach" in s:
        return "Gastric"
    if "esophag" in s:
        return "Esophageal"
    if "breast" in s:
        return "Breast"
    if "pancrea" in s:
        return "Pancreatic"
    if "soft tissue" in s or "bone sarcoma" in s or "sarcoma" in s:
        return "Sarcoma"
    if "renal" in s or "kidney" in s:
        return "Renal Cell"
    if "ovarian" in s:
        return "Ovarian"
    if "prostate" in s:
        return "Prostate"
    if "bladder" in s or "urothelial" in s:
        return "Bladder/Urothelial"
    if "melanoma" in s:
        return "Melanoma"
    if "endometr" in s or "uterine" in s:
        return "Endometrial"
    if "head and neck" in s:
        return "Head & Neck"
    if "glioma" in s or "brain" in s or "cns" in s:
        return "CNS/Glioma"
    if "thyroid" in s:
        return "Thyroid"
    if "cervic" in s:
        return "Cervical"
    return "Other"


def parse_origimed(panel_sets: dict):
    print("=== 1. Parsing China OrigiMed (10,194 tumors: MAF + SV + CNA) ===", flush=True)
    ori_s = pd.read_csv(PRI_DIR / "pan_origimed_2020_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    ori_p = pd.read_csv(PRI_DIR / "pan_origimed_2020_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    ori = ori_s.merge(ori_p, on="PATIENT_ID", how="left")
    ori["CANCER_HARM"] = ori["CANCER_TYPE"].map(map_cancer_harmonized)
    ori["TMB_CBIO_RAW30"] = pd.to_numeric(ori["TMB_NONSYNONYMOUS"], errors="coerce")
    ori["PURITY_NUM"] = pd.to_numeric(ori["TUMOR_PURTITY"], errors="coerce")

    # Stream OrigiMed MAF
    counts = defaultdict(lambda: {
        "maf_nonsyn_all": 0, "maf_nonsyn_ori450": 0, "maf_nonsyn_295": 0, "maf_nonsyn_242": 0,
        "tp53_mut": 0, "kras_mut": 0, "tier1_tags": set(),
    })
    with open(PRI_DIR / "pan_origimed_2020_data_mutations.txt", encoding="utf-8", errors="replace") as f:
        hdr = None
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.rstrip("\r\n").split("\t")
            if hdr is None:
                hdr = cols
                ih = hdr.index("Hugo_Symbol")
                ivc = hdr.index("Variant_Classification")
                isb = hdr.index("Tumor_Sample_Barcode")
                ip = hdr.index("HGVSp_Short") if "HGVSp_Short" in hdr else -1
                continue
            if len(cols) <= max(ih, ivc, isb):
                continue
            vc = cols[ivc]
            if vc not in NONSYN_VC:
                continue
            sb = cols[isb]
            hugo = cols[ih]
            hgvsp = cols[ip] if (ip >= 0 and len(cols) > ip) else ""
            rec = counts[sb]
            rec["maf_nonsyn_all"] += 1
            if hugo in panel_sets["origimed_450"]:
                rec["maf_nonsyn_ori450"] += 1
            if hugo in panel_sets["shared_ori_imp_295"]:
                rec["maf_nonsyn_295"] += 1
            if hugo in panel_sets["inter4_242"]:
                rec["maf_nonsyn_242"] += 1
            if hugo == "TP53":
                rec["tp53_mut"] = 1
            if hugo == "KRAS":
                rec["kras_mut"] = 1
            for tg in classify_actionable_mut(hugo, vc, hgvsp):
                rec["tier1_tags"].add(tg)

    # Parse OrigiMed SVs (ALK, ROS1, RET, NTRK1/2/3, FGFR2/3 fusions)
    sv = pd.read_csv(PRI_DIR / "pan_origimed_2020_data_sv.txt", sep="\t", comment="#", low_memory=False)
    fusion_genes = {"ALK", "ROS1", "RET", "NTRK1", "NTRK2", "NTRK3", "FGFR2", "FGFR3"}
    for _, r in sv.iterrows():
        sb = str(r["Sample_Id"])
        g1 = str(r.get("Site1_Hugo_Symbol") or "")
        g2 = str(r.get("Site2_Hugo_Symbol") or "")
        if g1 == g2:
            continue  # intragenic
        for fg in (g1, g2):
            if fg in fusion_genes:
                if fg in ("NTRK1", "NTRK2", "NTRK3"):
                    counts[sb]["tier1_tags"].add("NTRK_fusion")
                elif fg in ("ALK", "ROS1", "RET"):
                    counts[sb]["tier1_tags"].add(f"{fg}_fusion")
                elif fg in ("FGFR2", "FGFR3"):
                    counts[sb]["tier1_tags"].add("FGFR2_3_fusion")

    # Parse OrigiMed CNA for ERBB2 & MET high-level amplification (value == 2)
    cna = pd.read_csv(PRI_DIR / "pan_origimed_2020_data_cna.txt", sep="\t", comment="#", low_memory=False)
    for target_g, tag in [("ERBB2", "ERBB2_amp"), ("MET", "MET_amp")]:
        sub_c = cna[cna["Hugo_Symbol"] == target_g]
        if len(sub_c) > 0:
            row_vals = sub_c.iloc[0].drop(labels=["Hugo_Symbol", "Entrez_Gene_Id"], errors="ignore")
            amp_samples = row_vals[pd.to_numeric(row_vals, errors="coerce") >= 2].index
            for sb in amp_samples:
                counts[str(sb)]["tier1_tags"].add(tag)

    # Attach to origimed sample frame
    rows = []
    for _, r in ori.iterrows():
        sb = str(r["SAMPLE_ID"])
        d = counts[sb]
        tags = d["tier1_tags"]
        # FDA tissue-agnostic non-TMB/non-MSI targets: BRAF_V600E, RET_fusion, NTRK_fusion, ERBB2_amp/mut
        fda_agnostic_driver = int(bool(tags & {"BRAF_V600E", "RET_fusion", "NTRK_fusion", "ERBB2_amp", "ERBB2_oncogenic_mut"}))
        any_tier1_driver = int(len(tags) > 0)
        rows.append({
            "SAMPLE_ID": sb,
            "PATIENT_ID": r["PATIENT_ID"],
            "CANCER_TYPE": r["CANCER_TYPE"],
            "CANCER_HARM": r["CANCER_HARM"],
            "SAMPLE_TYPE": r.get("SAMPLE_TYPE"),
            "STAGE": r.get("AJCC_PATHOLOGIC_TUMOR_STAGE"),
            "PURITY_NUM": r["PURITY_NUM"],
            "SMOKE_STATUS": r.get("SMOKE STATUS"),
            "TMB_CBIO_RAW30": r["TMB_CBIO_RAW30"],
            "MAF_NONSYN_ALL": d["maf_nonsyn_all"],
            "MAF_NONSYN_ORI450": d["maf_nonsyn_ori450"],
            "MAF_NONSYN_295": d["maf_nonsyn_295"],
            "MAF_NONSYN_242": d["maf_nonsyn_242"],
            "TP53_MUT": d["tp53_mut"],
            "KRAS_MUT": d["kras_mut"],
            "EGFR_ACT": int("EGFR_sensitizing_or_ex20" in tags),
            "KRAS_G12C": int("KRAS_G12C" in tags),
            "BRAF_V600E": int("BRAF_V600E" in tags),
            "ERBB2_ACT": int(bool(tags & {"ERBB2_amp", "ERBB2_oncogenic_mut"})),
            "PIK3CA_ACT": int("PIK3CA_hotspot" in tags),
            "BRCA12_ACT": int("BRCA1_2_trunc" in tags),
            "FUSION_ALK_ROS1_RET_NTRK": int(bool(tags & {"ALK_fusion", "ROS1_fusion", "RET_fusion", "NTRK_fusion"})),
            "FDA_AGNOSTIC_DRIVER": fda_agnostic_driver,
            "ANY_TIER1_DRIVER": any_tier1_driver,
            "TIER1_TAGS": ";".join(sorted(tags)),
        })
    df_ori = pd.DataFrame(rows)
    df_ori.to_csv(RES_DIR / "origimed_sample_tmb_oncokb.tsv", sep="\t", index=False)

    # Exact verification of initial 30 Mb default-divisor bug
    valid = df_ori.dropna(subset=["TMB_CBIO_RAW30"])
    r_pearson, _ = stats.pearsonr(valid["TMB_CBIO_RAW30"] * 30.0, valid["MAF_NONSYN_ALL"])
    r_spearman, _ = stats.spearmanr(valid["TMB_CBIO_RAW30"] * 30.0, valid["MAF_NONSYN_ALL"])
    implied_ratio = (valid["MAF_NONSYN_ALL"] / valid["TMB_CBIO_RAW30"].replace(0, np.nan)).dropna()
    print(f"  OrigiMed 30-Mb Bug Proof: corr(TMB_cbio*30, MAF_nonsyn) Pearson r={r_pearson:.5f}, Spearman rho={r_spearman:.5f}, median divisor={implied_ratio.median():.2f} Mb!", flush=True)
    return df_ori, {
        "n_samples": int(len(df_ori)),
        "cbioportal_tmb_median": safe_float(valid["TMB_CBIO_RAW30"].median(), 3),
        "cbioportal_tmb_ge10_pct": safe_float(100.0 * (valid["TMB_CBIO_RAW30"] >= 10).mean(), 2),
        "maf_nonsyn_median": safe_float(valid["MAF_NONSYN_ALL"].median(), 1),
        "maf_nonsyn_iqr": [safe_float(valid["MAF_NONSYN_ALL"].quantile(0.25), 1), safe_float(valid["MAF_NONSYN_ALL"].quantile(0.75), 1)],
        "implied_cbioportal_divisor_mb_median": safe_float(implied_ratio.median(), 2),
        "pearson_r_raw30_vs_maf": safe_float(r_pearson, 5),
        "spearman_rho_raw30_vs_maf": safe_float(r_spearman, 5),
    }


def parse_eas7(panel_sets: dict):
    print("=== 2. Parsing 7 Independent East Asian WES/WGS MAFs (1,598 tumors) ===", flush=True)
    clin = pd.read_csv(PRI_DIR / "eas7_independent_wes_wgs_clinical.tsv", sep="\t", low_memory=False)
    study_to_cancer = {
        "luad_oncosg_2020": "NSCLC",
        "stad_oncosg_2018": "Gastric",
        "coadread_cass_2020": "Colorectal",
        "brca_smc_2018": "Breast",
        "lihc_amc_prv": "HCC",
        "hcc_clca_2024": "HCC",
        "escc_icgc": "Esophageal",
    }
    counts = defaultdict(lambda: {
        "wes_nonsyn": 0, "maf_nonsyn_ori450": 0, "maf_nonsyn_imp505": 0,
        "maf_nonsyn_295": 0, "maf_nonsyn_242": 0, "tp53_mut": 0, "kras_mut": 0, "tier1_tags": set(),
    })
    for maf_path in sorted((PRI_DIR / "eas7_mafs").glob("*_data_mutations.txt")):
        with open(maf_path, encoding="utf-8", errors="replace") as f:
            hdr = None
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if hdr is None:
                    hdr = cols
                    ih = hdr.index("Hugo_Symbol")
                    ivc = hdr.index("Variant_Classification")
                    isb = hdr.index("Tumor_Sample_Barcode")
                    ip = hdr.index("HGVSp_Short") if "HGVSp_Short" in hdr else (hdr.index("Protein_Change") if "Protein_Change" in hdr else -1)
                    continue
                if len(cols) <= max(ih, ivc, isb):
                    continue
                vc = cols[ivc]
                if vc not in NONSYN_VC:
                    continue
                sb = cols[isb]
                hugo = cols[ih]
                hgvsp = cols[ip] if (ip >= 0 and len(cols) > ip) else ""
                rec = counts[sb]
                rec["wes_nonsyn"] += 1
                if hugo in panel_sets["origimed_450"]:
                    rec["maf_nonsyn_ori450"] += 1
                if hugo in panel_sets["impact_505"]:
                    rec["maf_nonsyn_imp505"] += 1
                if hugo in panel_sets["shared_ori_imp_295"]:
                    rec["maf_nonsyn_295"] += 1
                if hugo in panel_sets["inter4_242"]:
                    rec["maf_nonsyn_242"] += 1
                if hugo == "TP53":
                    rec["tp53_mut"] = 1
                if hugo == "KRAS":
                    rec["kras_mut"] = 1
                for tg in classify_actionable_mut(hugo, vc, hgvsp):
                    rec["tier1_tags"].add(tg)

    rows = []
    for _, r in clin.iterrows():
        sb = str(r["sampleId"])
        sid = str(r["studyId"])
        d = counts[sb]
        tags = d["tier1_tags"]
        tmb_pub = pd.to_numeric(r.get("TMB_NONSYNONYMOUS"), errors="coerce")
        rows.append({
            "SAMPLE_ID": sb,
            "STUDY_ID": sid,
            "CANCER_HARM": study_to_cancer.get(sid, "Other"),
            "TMB_PUBLISHED_WES": tmb_pub,
            "WES_NONSYN": d["wes_nonsyn"],
            "MAF_NONSYN_ORI450": d["maf_nonsyn_ori450"],
            "MAF_NONSYN_IMP505": d["maf_nonsyn_imp505"],
            "MAF_NONSYN_295": d["maf_nonsyn_295"],
            "MAF_NONSYN_242": d["maf_nonsyn_242"],
            "TP53_MUT": d["tp53_mut"],
            "KRAS_MUT": d["kras_mut"],
            "EGFR_ACT": int("EGFR_sensitizing_or_ex20" in tags),
            "KRAS_G12C": int("KRAS_G12C" in tags),
            "BRAF_V600E": int("BRAF_V600E" in tags),
            "ERBB2_ACT": int("ERBB2_oncogenic_mut" in tags),
            "PIK3CA_ACT": int("PIK3CA_hotspot" in tags),
            "BRCA12_ACT": int("BRCA1_2_trunc" in tags),
            "ANY_TIER1_DRIVER": int(len(tags) > 0),
        })
    df_eas7 = pd.DataFrame(rows)
    df_eas7.to_csv(RES_DIR / "eas7_sample_tmb_oncokb.tsv", sep="\t", index=False)
    print(f"  EAS7 parsed: {len(df_eas7)} tumors across {df_eas7['STUDY_ID'].nunique()} studies, median WES TMB={df_eas7['TMB_PUBLISHED_WES'].median():.2f}", flush=True)
    return df_eas7


def parse_msk50k(panel_sets: dict):
    print("=== 3. Streaming MSK-IMPACT 50K (54,331 tumors: 620 MB MAF + Fusions + CNA) ===", flush=True)
    t0 = time.time()
    m50s = pd.read_csv(PRI_DIR / "msk50k_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    m50p = pd.read_csv(PRI_DIR / "msk50k_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    m50 = m50s.merge(m50p[["PATIENT_ID", "ANCESTRY", "AGE_DX_YEARS", "SEX"]], on="PATIENT_ID", how="left")
    m50["CANCER_HARM"] = m50["CANCER_TYPE"].map(map_cancer_harmonized)
    m50["TMB_NUM"] = pd.to_numeric(m50["TMB"], errors="coerce")
    m50["PURITY_NUM"] = pd.to_numeric(m50["purity"], errors="coerce")

    counts = defaultdict(lambda: {
        "maf_nonsyn_all": 0, "maf_nonsyn_295": 0, "maf_nonsyn_242": 0,
        "tp53_mut": 0, "kras_mut": 0,
        "oncokb_l1_native": 0, "oncokb_l12_native": 0,
        "tier1_tags": set(),
    })

    s295 = panel_sets["shared_ori_imp_295"]
    s242 = panel_sets["inter4_242"]

    with open(PRI_DIR / "msk50k_data_mutations_ccf.maf.txt", encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
        ih = hdr.index("Hugo_Symbol")
        ivc = hdr.index("Variant_Classification")
        isb = hdr.index("Tumor_Sample_Barcode")
        ip = hdr.index("HGVSp_Short")
        iokb = hdr.index("ONCOKB_HIGHEST_LEVEL")
        n_lines = 0
        for line in f:
            n_lines += 1
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) <= max(ih, ivc, isb, ip, iokb):
                continue
            vc = cols[ivc]
            if vc not in NONSYN_VC:
                continue
            sb = cols[isb]
            hugo = cols[ih]
            hgvsp = cols[ip]
            okb = cols[iokb]
            rec = counts[sb]
            rec["maf_nonsyn_all"] += 1
            if hugo in s295:
                rec["maf_nonsyn_295"] += 1
            if hugo in s242:
                rec["maf_nonsyn_242"] += 1
            if hugo == "TP53":
                rec["tp53_mut"] = 1
            if hugo == "KRAS":
                rec["kras_mut"] = 1
            if okb == "LEVEL_1":
                rec["oncokb_l1_native"] = 1
                rec["oncokb_l12_native"] = 1
            elif okb == "LEVEL_2":
                rec["oncokb_l12_native"] = 1
            for tg in classify_actionable_mut(hugo, vc, hgvsp):
                rec["tier1_tags"].add(tg)

    print(f"  Streamed {n_lines:,} MSK-50K MAF rows in {time.time()-t0:.1f}s", flush=True)

    # Fusions
    fus = pd.read_csv(PRI_DIR / "msk50k_data_fusions.txt", sep="\t", low_memory=False)
    for _, r in fus.iterrows():
        sb = str(r["Tumor_Sample"])
        hugo = str(r.get("Hugo_Symbol") or "")
        okb = str(r.get("ONCOKB_HIGHEST_LEVEL") or "")
        if okb == "LEVEL_1":
            counts[sb]["oncokb_l1_native"] = 1
            counts[sb]["oncokb_l12_native"] = 1
        elif okb == "LEVEL_2":
            counts[sb]["oncokb_l12_native"] = 1
        if str(r.get("ONCOGENIC") or "") in ("Oncogenic", "Likely Oncogenic"):
            if hugo in ("NTRK1", "NTRK2", "NTRK3"):
                counts[sb]["tier1_tags"].add("NTRK_fusion")
            elif hugo in ("ALK", "ROS1", "RET"):
                counts[sb]["tier1_tags"].add(f"{hugo}_fusion")
            elif hugo in ("FGFR2", "FGFR3"):
                counts[sb]["tier1_tags"].add("FGFR2_3_fusion")

    # CNAs
    cna = pd.read_csv(PRI_DIR / "msk50k_data_cna.txt", sep="\t", low_memory=False)
    for _, r in cna.iterrows():
        sb = str(r["SAMPLE_ID"])
        hugo = str(r.get("HUGO_SYMBOL") or "")
        alt = str(r.get("ALTERATION") or "")
        okb = str(r.get("ONCOKB_HIGHEST_LEVEL") or "")
        if okb == "LEVEL_1":
            counts[sb]["oncokb_l1_native"] = 1
            counts[sb]["oncokb_l12_native"] = 1
        elif okb == "LEVEL_2":
            counts[sb]["oncokb_l12_native"] = 1
        if alt == "Amplification" and hugo in ("ERBB2", "MET"):
            counts[sb]["tier1_tags"].add(f"{hugo}_amp")

    rows = []
    for _, r in m50.iterrows():
        sb = str(r["SAMPLE_ID"])
        d = counts[sb]
        tags = d["tier1_tags"]
        fda_agnostic_driver = int(bool(tags & {"BRAF_V600E", "RET_fusion", "NTRK_fusion", "ERBB2_amp", "ERBB2_oncogenic_mut"}))
        rows.append({
            "SAMPLE_ID": sb,
            "PATIENT_ID": r["PATIENT_ID"],
            "ANCESTRY": r["ANCESTRY"],
            "CANCER_TYPE": r["CANCER_TYPE"],
            "CANCER_HARM": r["CANCER_HARM"],
            "GENE_PANEL": r["GENE_PANEL"],
            "DISEASE_STATUS": r.get("DISEASE_STATUS"),
            "TMB_NUM": r["TMB_NUM"],
            "MSI_TYPE": r.get("MSI_TYPE"),
            "PURITY_NUM": r["PURITY_NUM"],
            "MAF_NONSYN_ALL": d["maf_nonsyn_all"],
            "MAF_NONSYN_295": d["maf_nonsyn_295"],
            "MAF_NONSYN_242": d["maf_nonsyn_242"],
            "TP53_MUT": d["tp53_mut"],
            "KRAS_MUT": d["kras_mut"],
            "ONCOKB_L1_NATIVE": d["oncokb_l1_native"],
            "ONCOKB_L12_NATIVE": d["oncokb_l12_native"],
            "EGFR_ACT": int("EGFR_sensitizing_or_ex20" in tags),
            "KRAS_G12C": int("KRAS_G12C" in tags),
            "BRAF_V600E": int("BRAF_V600E" in tags),
            "ERBB2_ACT": int(bool(tags & {"ERBB2_amp", "ERBB2_oncogenic_mut"})),
            "PIK3CA_ACT": int("PIK3CA_hotspot" in tags),
            "BRCA12_ACT": int("BRCA1_2_trunc" in tags),
            "FUSION_ALK_ROS1_RET_NTRK": int(bool(tags & {"ALK_fusion", "ROS1_fusion", "RET_fusion", "NTRK_fusion"})),
            "FDA_AGNOSTIC_DRIVER": fda_agnostic_driver,
            "ANY_TIER1_DRIVER": int(len(tags) > 0),
        })
    df_m50 = pd.DataFrame(rows)
    df_m50.to_csv(RES_DIR / "msk50k_sample_tmb_oncokb.tsv", sep="\t", index=False)
    print(f"  Saved MSK-50K harmonized sample table: {len(df_m50)} tumors", flush=True)
    return df_m50


def summarize_four_layer_and_actionability(df_ori, df_eas7, df_m50, bug_proof):
    print("=== 4. Computing 4-Layer Etiological Decomposition & Actionability-vs-TMB Scissors Gap ===", flush=True)
    # Build unified comparison groups
    groups = {
        "China_EAS_OrigiMed": df_ori,
        "PanEAS_7Cohorts_WES_WGS": df_eas7,
        "US_EAS_MSK50K": df_m50[df_m50["ANCESTRY"] == "EAS"],
        "US_EUR_nonASJ_MSK50K": df_m50[df_m50["ANCESTRY"] == "nonASJ-EUR"],
        "US_EUR_ASJ_MSK50K": df_m50[df_m50["ANCESTRY"] == "ASJ-EUR"],
        "US_AFR_MSK50K": df_m50[df_m50["ANCESTRY"] == "AFR"],
        "US_SAS_MSK50K": df_m50[df_m50["ANCESTRY"] == "SAS"],
        "US_ADMIX_MSK50K": df_m50[df_m50["ANCESTRY"] == "ADMIX_OTHER"],
    }

    # Layer 1 & 2 & 3 comparison across shared cancer types using exact 295-gene shared mutation burden
    # (exact CDS Mb for 295 genes will be plugged in Stage 2C; here we also report raw 295-gene counts & TMB!)
    shared_cancers = ["NSCLC", "Colorectal", "HCC", "Gastric", "Esophageal", "Breast", "Pancreatic", "Biliary/CCA", "Ovarian", "Renal Cell", "Sarcoma", "Bladder/Urothelial", "Melanoma", "Prostate", "Endometrial", "Head & Neck", "CNS/Glioma", "SCLC"]

    by_cancer = {}
    for ct in shared_cancers:
        by_cancer[ct] = {}
        for gname, gdf in groups.items():
            sub = gdf[gdf["CANCER_HARM"] == ct]
            if len(sub) < 15:
                continue
            tmb_col = "TMB_NUM" if "TMB_NUM" in sub.columns else ("TMB_PUBLISHED_WES" if "TMB_PUBLISHED_WES" in sub.columns else None)
            rec = {
                "n": int(len(sub)),
                "mut295_mean": safe_float(sub["MAF_NONSYN_295"].mean(), 3),
                "mut295_median": safe_float(sub["MAF_NONSYN_295"].median(), 1),
                "mut242_mean": safe_float(sub["MAF_NONSYN_242"].mean(), 3),
                "tp53_pct": safe_float(100.0 * sub["TP53_MUT"].mean(), 1),
                "kras_pct": safe_float(100.0 * sub["KRAS_MUT"].mean(), 1),
                "egfr_act_pct": safe_float(100.0 * sub["EGFR_ACT"].mean(), 2),
                "kras_g12c_pct": safe_float(100.0 * sub["KRAS_G12C"].mean(), 2),
                "braf_v600e_pct": safe_float(100.0 * sub["BRAF_V600E"].mean(), 2),
                "erbb2_act_pct": safe_float(100.0 * sub["ERBB2_ACT"].mean(), 2),
                "pik3ca_act_pct": safe_float(100.0 * sub["PIK3CA_ACT"].mean(), 2),
                "brca12_act_pct": safe_float(100.0 * sub["BRCA12_ACT"].mean(), 2),
                "any_tier1_driver_pct": safe_float(100.0 * sub["ANY_TIER1_DRIVER"].mean(), 2),
            }
            if "FUSION_ALK_ROS1_RET_NTRK" in sub.columns:
                rec["fusion_alk_ros1_ret_ntrk_pct"] = safe_float(100.0 * sub["FUSION_ALK_ROS1_RET_NTRK"].mean(), 2)
            if "ONCOKB_L1_NATIVE" in sub.columns:
                rec["oncokb_l1_native_pct"] = safe_float(100.0 * sub["ONCOKB_L1_NATIVE"].mean(), 2)
            if tmb_col:
                ts = sub[tmb_col].dropna()
                rec["tmb_median"] = safe_float(ts.median(), 2)
                rec["tmb_ge10_pct"] = safe_float(100.0 * (ts >= 10).mean(), 2)
            by_cancer[ct][gname] = rec

    # Pan-cancer overall actionability summary across ancestry/geography groups
    pan_summary = {}
    for gname, gdf in groups.items():
        rec = {
            "n_tumors": int(len(gdf)),
            "mut295_mean": safe_float(gdf["MAF_NONSYN_295"].mean(), 3),
            "mut295_median": safe_float(gdf["MAF_NONSYN_295"].median(), 1),
            "tp53_pct": safe_float(100.0 * gdf["TP53_MUT"].mean(), 2),
            "kras_pct": safe_float(100.0 * gdf["KRAS_MUT"].mean(), 2),
            "egfr_act_pct": safe_float(100.0 * gdf["EGFR_ACT"].mean(), 2),
            "kras_g12c_pct": safe_float(100.0 * gdf["KRAS_G12C"].mean(), 2),
            "braf_v600e_pct": safe_float(100.0 * gdf["BRAF_V600E"].mean(), 2),
            "erbb2_act_pct": safe_float(100.0 * gdf["ERBB2_ACT"].mean(), 2),
            "pik3ca_act_pct": safe_float(100.0 * gdf["PIK3CA_ACT"].mean(), 2),
            "brca12_act_pct": safe_float(100.0 * gdf["BRCA12_ACT"].mean(), 2),
            "any_tier1_driver_pct": safe_float(100.0 * gdf["ANY_TIER1_DRIVER"].mean(), 2),
        }
        if "FDA_AGNOSTIC_DRIVER" in gdf.columns:
            rec["fda_agnostic_driver_pct"] = safe_float(100.0 * gdf["FDA_AGNOSTIC_DRIVER"].mean(), 2)
        if "FUSION_ALK_ROS1_RET_NTRK" in gdf.columns:
            rec["fusion_alk_ros1_ret_ntrk_pct"] = safe_float(100.0 * gdf["FUSION_ALK_ROS1_RET_NTRK"].mean(), 2)
        if "ONCOKB_L1_NATIVE" in gdf.columns:
            rec["oncokb_l1_native_pct"] = safe_float(100.0 * gdf["ONCOKB_L1_NATIVE"].mean(), 2)
            rec["oncokb_l12_native_pct"] = safe_float(100.0 * gdf["ONCOKB_L12_NATIVE"].mean(), 2)
        if "TMB_NUM" in gdf.columns:
            ts = gdf["TMB_NUM"].dropna()
            rec["tmb_median"] = safe_float(ts.median(), 2)
            rec["tmb_ge10_pct"] = safe_float(100.0 * (ts >= 10).mean(), 2)
        elif "TMB_PUBLISHED_WES" in gdf.columns:
            ts = gdf["TMB_PUBLISHED_WES"].dropna()
            rec["tmb_median"] = safe_float(ts.median(), 2)
            rec["tmb_ge10_pct"] = safe_float(100.0 * (ts >= 10).mean(), 2)
        pan_summary[gname] = rec

    # Direct statistical benchmark: China OrigiMed vs 7 East Asian WES/WGS on 6 overlapping cancers (295-gene shared burden & TP53/KRAS)
    ori_vs_eas7 = {}
    for ct in ["NSCLC", "Colorectal", "HCC", "Gastric", "Esophageal", "Breast"]:
        so = df_ori[df_ori["CANCER_HARM"] == ct]
        se = df_eas7[df_eas7["CANCER_HARM"] == ct]
        sm_eas = df_m50[(df_m50["CANCER_HARM"] == ct) & (df_m50["ANCESTRY"] == "EAS")]
        sm_eur = df_m50[(df_m50["CANCER_HARM"] == ct) & (df_m50["ANCESTRY"] == "nonASJ-EUR")]
        sm_afr = df_m50[(df_m50["CANCER_HARM"] == ct) & (df_m50["ANCESTRY"] == "AFR")]
        _, p_oe = stats.mannwhitneyu(so["MAF_NONSYN_295"], se["MAF_NONSYN_295"], alternative="two-sided") if len(so) > 5 and len(se) > 5 else (np.nan, np.nan)
        _, p_ou = stats.mannwhitneyu(so["MAF_NONSYN_295"], sm_eas["MAF_NONSYN_295"], alternative="two-sided") if len(so) > 5 and len(sm_eas) > 5 else (np.nan, np.nan)
        _, p_ea_eu = stats.mannwhitneyu(sm_eas["TMB_NUM"].dropna(), sm_eur["TMB_NUM"].dropna(), alternative="two-sided") if len(sm_eas) > 5 and len(sm_eur) > 5 else (np.nan, np.nan)
        ori_vs_eas7[ct] = {
            "n_origimed": int(len(so)), "n_eas7_wes": int(len(se)),
            "n_us_eas": int(len(sm_eas)), "n_us_eur": int(len(sm_eur)), "n_us_afr": int(len(sm_afr)),
            "mut295_mean_origimed": safe_float(so["MAF_NONSYN_295"].mean(), 2),
            "mut295_mean_eas7_wes": safe_float(se["MAF_NONSYN_295"].mean(), 2),
            "mut295_mean_us_eas": safe_float(sm_eas["MAF_NONSYN_295"].mean(), 2),
            "mut295_mean_us_eur": safe_float(sm_eur["MAF_NONSYN_295"].mean(), 2),
            "mut295_mean_us_afr": safe_float(sm_afr["MAF_NONSYN_295"].mean(), 2),
            "tp53_pct_origimed": safe_float(100.0 * so["TP53_MUT"].mean(), 1),
            "tp53_pct_eas7_wes": safe_float(100.0 * se["TP53_MUT"].mean(), 1),
            "tp53_pct_us_eas": safe_float(100.0 * sm_eas["TP53_MUT"].mean(), 1),
            "egfr_pct_origimed": safe_float(100.0 * so["EGFR_ACT"].mean(), 1),
            "egfr_pct_eas7_wes": safe_float(100.0 * se["EGFR_ACT"].mean(), 1),
            "egfr_pct_us_eas": safe_float(100.0 * sm_eas["EGFR_ACT"].mean(), 1),
            "egfr_pct_us_eur": safe_float(100.0 * sm_eur["EGFR_ACT"].mean(), 1),
            "p_origimed_vs_eas7_mut295": safe_float(p_oe, 5),
            "p_origimed_vs_useas_mut295": safe_float(p_ou, 5),
            "p_useas_vs_useur_tmb": safe_float(p_ea_eu, 6),
        }

    # Sensitivity: Primary vs Metastatic & Purity >= 20% in OrigiMed vs US-EAS vs US-EUR (NSCLC & CRC)
    prim_met_sens = {}
    for ct in ["NSCLC", "Colorectal"]:
        o_prim = df_ori[(df_ori["CANCER_HARM"] == ct) & (df_ori["SAMPLE_TYPE"] == "Primary") & (df_ori["PURITY_NUM"] >= 20)]
        o_met = df_ori[(df_ori["CANCER_HARM"] == ct) & (df_ori["SAMPLE_TYPE"] == "Metastasis") & (df_ori["PURITY_NUM"] >= 20)]
        m_eas_p = df_m50[(df_m50["CANCER_HARM"] == ct) & (df_m50["ANCESTRY"] == "EAS") & (df_m50["DISEASE_STATUS"] == "Primary") & (df_m50["PURITY_NUM"] >= 0.20)]
        m_eas_m = df_m50[(df_m50["CANCER_HARM"] == ct) & (df_m50["ANCESTRY"] == "EAS") & (df_m50["DISEASE_STATUS"] == "Metastasis") & (df_m50["PURITY_NUM"] >= 0.20)]
        m_eur_p = df_m50[(df_m50["CANCER_HARM"] == ct) & (df_m50["ANCESTRY"] == "nonASJ-EUR") & (df_m50["DISEASE_STATUS"] == "Primary") & (df_m50["PURITY_NUM"] >= 0.20)]
        m_eur_m = df_m50[(df_m50["CANCER_HARM"] == ct) & (df_m50["ANCESTRY"] == "nonASJ-EUR") & (df_m50["DISEASE_STATUS"] == "Metastasis") & (df_m50["PURITY_NUM"] >= 0.20)]
        prim_met_sens[ct] = {
            "china_eas_primary_mut295_mean": safe_float(o_prim["MAF_NONSYN_295"].mean(), 2), "china_eas_primary_n": int(len(o_prim)),
            "china_eas_met_mut295_mean": safe_float(o_met["MAF_NONSYN_295"].mean(), 2), "china_eas_met_n": int(len(o_met)),
            "us_eas_primary_mut295_mean": safe_float(m_eas_p["MAF_NONSYN_295"].mean(), 2), "us_eas_primary_n": int(len(m_eas_p)),
            "us_eas_met_mut295_mean": safe_float(m_eas_m["MAF_NONSYN_295"].mean(), 2), "us_eas_met_n": int(len(m_eas_m)),
            "us_eur_primary_mut295_mean": safe_float(m_eur_p["MAF_NONSYN_295"].mean(), 2), "us_eur_primary_n": int(len(m_eur_p)),
            "us_eur_met_mut295_mean": safe_float(m_eur_m["MAF_NONSYN_295"].mean(), 2), "us_eur_met_n": int(len(m_eur_m)),
        }

    out = {
        "origimed_30mb_bug_proof": bug_proof,
        "pan_cancer_summary": pan_summary,
        "four_layer_6shared_cancers": ori_vs_eas7,
        "by_cancer_all18": by_cancer,
        "primary_metastatic_purity20_sensitivity": prim_met_sens,
    }
    dest = RES_DIR / "stage2b_origimed_eas7_oncokb_results.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Stage 2B results to {dest}", flush=True)
    print("\n=== NSCLC 4-Layer & Actionability Snapshot ===")
    print(json.dumps(by_cancer["NSCLC"], indent=2))
    print("\n=== Pan-Cancer Summary Snapshot ===")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n_tumors", "tmb_ge10_pct", "any_tier1_driver_pct", "oncokb_l1_native_pct", "egfr_act_pct", "kras_g12c_pct", "braf_v600e_pct")} for k, v in pan_summary.items()}, indent=2))


def main():
    panel_sets = load_panel_sets()
    df_ori, bug_proof = parse_origimed(panel_sets)
    df_eas7 = parse_eas7(panel_sets)
    df_m50 = parse_msk50k(panel_sets)
    summarize_four_layer_and_actionability(df_ori, df_eas7, df_m50, bug_proof)


if __name__ == "__main__":
    main()
