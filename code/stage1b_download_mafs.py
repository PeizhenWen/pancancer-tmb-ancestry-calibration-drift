#!/usr/bin/env python3
"""
Stage 1B: Download TCGA PanCanAtlas MC3 public MAF (GDC Open-Tier),
MSK-IMPACT 50K somatic MAF (Zenodo 18445440), and 7 independent East Asian WES/WGS MAFs.
"""
import time
import urllib.request
from pathlib import Path

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
EAS7_MAF_DIR = PRI_DIR / "eas7_mafs"
EAS7_MAF_DIR.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ResearchPipeline/1.0"}


def download_file(url: str, dest: Path, timeout: int = 600):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)
        return True
    print(f"  [downloading] {dest.name} <- {url}", flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers=UA)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as out:
            n = 0
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                n += len(chunk)
        tmp.replace(dest)
        print(f"  [done] {dest.name} ({dest.stat().st_size/1e6:.2f} MB in {time.time()-t0:.1f}s)", flush=True)
        return True
    except Exception as e:
        print(f"  [ERR] {dest.name}: {e}", flush=True)
        if tmp.exists():
            tmp.unlink()
        return False


def main():
    t0 = time.time()
    # 1. 7 independent East Asian WES/WGS MAFs from cBioPortal DataHub
    eas7_ids = [
        "luad_oncosg_2020",
        "stad_oncosg_2018",
        "coadread_cass_2020",
        "brca_smc_2018",
        "lihc_amc_prv",
        "hcc_clca_2024",
        "escc_icgc",
    ]
    for sid in eas7_ids:
        url = f"https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/{sid}/data_mutations.txt"
        download_file(url, EAS7_MAF_DIR / f"{sid}_data_mutations.txt")

    # 2. TCGA PanCanAtlas Open-Tier MC3 MAF (753 MB gz)
    download_file(
        "https://api.gdc.cancer.gov/data/1c8cfe5f-e52d-41ba-94da-f15ea1337efc",
        VAL_DIR / "mc3.v0.2.8.PUBLIC.maf.gz",
        timeout=900,
    )

    # 3. MSK-IMPACT 50K somatic MAF (620 MB) from Zenodo 18445440
    download_file(
        "https://zenodo.org/api/records/18445440/files/data_mutations_ccf.maf.txt/content",
        PRI_DIR / "msk50k_data_mutations_ccf.maf.txt",
        timeout=900,
    )

    print(f"Stage 1B complete in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
