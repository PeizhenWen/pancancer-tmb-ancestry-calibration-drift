#!/usr/bin/env python3
"""
Stage 1A: Download all 100% Instant-Open core clinical, mutation, fusion, CNA,
timeline, TCGA PanCanAtlas clinical/MSI/ancestry, and 4 official clinical panel gene lists.
"""
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
PAN_DIR = RAW_DIR / "panels"

for d in (PRI_DIR, VAL_DIR, PAN_DIR):
    d.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ResearchPipeline/1.0"}


def fetch_json(url: str, timeout: int = 90):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def download_file(url: str, dest: Path, timeout: int = 300, force: bool = False, retries: int = 3):
    if not force and dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return True
    for attempt in range(1, retries + 1):
        print(f"  [downloading try {attempt}/{retries}] {dest.name} <- {url}", flush=True)
        req = urllib.request.Request(url, headers=UA)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as out:
                while True:
                    chunk = r.read(1024 * 512)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dest)
            print(f"  [done] {dest.name} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
            return True
        except Exception as e:
            print(f"  [warn try {attempt}] {dest.name}: {e}", flush=True)
            if tmp.exists():
                tmp.unlink()
            time.sleep(3 * attempt)
    print(f"  [FAILED] {dest.name}", flush=True)
    return False


def main():
    t0 = time.time()

    # 1. OrigiMed somatic MAF, SV, CNA
    ori_base = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/pan_origimed_2020"
    download_file(f"{ori_base}/data_mutations.txt", PRI_DIR / "pan_origimed_2020_data_mutations.txt")
    download_file(f"{ori_base}/data_sv.txt", PRI_DIR / "pan_origimed_2020_data_sv.txt")
    download_file(f"{ori_base}/data_cna.txt", PRI_DIR / "pan_origimed_2020_data_cna.txt")

    # 2. MSK-CHORD clinical sample & timelines (treatment, specimen, diagnosis, progression, pdl1, mmr)
    chord_base = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/msk_chord_2024"
    for fn in [
        "data_clinical_sample.txt",
        "data_timeline_treatment.txt",
        "data_timeline_specimen.txt",
        "data_timeline_diagnosis.txt",
        "data_timeline_progression.txt",
        "data_timeline_pdl1.txt",
        "data_timeline_mmr.txt",
    ]:
        download_file(f"{chord_base}/{fn}", PRI_DIR / f"msk_chord_{fn}")

    # 3. MSK-50K fusions & CNA from Zenodo 18445440
    zen = "https://zenodo.org/api/records/18445440/files"
    download_file(f"{zen}/data_fusions.txt/content", PRI_DIR / "msk50k_data_fusions.txt")
    download_file(f"{zen}/data_cna.txt/content", PRI_DIR / "msk50k_data_cna.txt")

    # 4. TCGA Carrot-Zhang 2020 genetic ancestry + TCGA-CDR clinical survival
    download_file("https://api.gdc.cancer.gov/data/fdfa536a-c3c8-405d-99d9-bc9375b5084c", VAL_DIR / "tcga_ucsf_ancestry_calls.csv")
    download_file("https://api.gdc.cancer.gov/data/549b67ce-991d-4356-82fa-d09f9d9a23c8", VAL_DIR / "tcga_washu_ancestry_calls.tsv")
    download_file("https://api.gdc.cancer.gov/data/1300fae0-278d-4c73-8218-c140eee4f7fc", VAL_DIR / "tcga_admixture_by_sample.txt")
    download_file("https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81", VAL_DIR / "TCGA-CDR-SupplementalTableS1.xlsx")

    # 5. TCGA PanCanAtlas 32-study clinical sample data (MSI_MANTIS_SCORE, MSI_SENSOR_SCORE, TMB_NONSYNONYMOUS, etc.)
    p_tcga_clin = VAL_DIR / "tcga_pancan_32studies_clinical.tsv"
    if not p_tcga_clin.exists() or p_tcga_clin.stat().st_size == 0:
        studies = json.loads((VAL_DIR / "tcga_pancan_32studies_metadata.json").read_text())
        rows_all = []
        for s in studies:
            sid = s["studyId"]
            try:
                cs = fetch_json(f"https://www.cbioportal.org/api/studies/{sid}/clinical-data?clinicalDataType=SAMPLE&pageSize=200000")
                by_s = {}
                for r in cs:
                    aid = r["clinicalAttributeId"]
                    if aid in ("CANCER_TYPE", "CANCER_TYPE_DETAILED", "ONCOTREE_CODE", "SAMPLE_TYPE",
                               "TMB_NONSYNONYMOUS", "MUTATION_COUNT", "MSI_MANTIS_SCORE", "MSI_SENSOR_SCORE",
                               "ANEUPLOIDY_SCORE", "FRACTION_GENOME_ALTERED", "TUMOR_BREAK_LOAD"):
                        rec = by_s.setdefault(r["sampleId"], {"studyId": sid, "patientId": r["patientId"], "sampleId": r["sampleId"]})
                        rec[aid] = r["value"]
                rows_all.extend(by_s.values())
                time.sleep(0.05)
            except Exception as e:
                print(f"  [warn] TCGA {sid}: {e}")
        df_tcga_c = pd.DataFrame(rows_all)
        df_tcga_c.to_csv(p_tcga_clin, sep="\t", index=False)
        print(f"  [done] {p_tcga_clin.name}: {len(df_tcga_c)} samples across {df_tcga_c['studyId'].nunique()} studies")

    # 6. Official 4 Clinical Gene Panels
    # 6a. cBioPortal exact panel definitions: IMPACT505, IMPACT468, IMPACT410, IMPACT341, pan_origimed_2020_panel, FMI-T5a
    for pid in ["IMPACT505", "IMPACT468", "IMPACT410", "IMPACT341", "pan_origimed_2020_panel", "FMI-T5a"]:
        dest = PAN_DIR / f"cbio_panel_{pid}.json"
        if not dest.exists():
            data = fetch_json(f"https://www.cbioportal.org/api/gene-panels/{pid}")
            dest.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"  [panel] {pid}: {len(data.get('genes', []))} genes")
            time.sleep(0.1)

    # 6b. Official TSO500 523-gene DNA list from Zenodo 13757994
    zen_tso = fetch_json("https://zenodo.org/api/records/13757994")
    for f in zen_tso.get("files", []):
        if f["key"].endswith(".csv") or f["key"].endswith(".txt"):
            download_file(f["links"]["self"], PAN_DIR / f"zenodo_13757994_{f['key']}")

    # 6c. Official FoundationOne CDx 324-gene list from ucladx/pancan-panel-design (and check files)
    try:
        items = fetch_json("https://api.github.com/repos/ucladx/pancan-panel-design/contents")
        print("  [ucladx repo files]:", [i["name"] for i in items])
    except Exception as e:
        print("  [ucladx err]:", e)

    print(f"Stage 1A complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
