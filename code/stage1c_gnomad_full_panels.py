#!/usr/bin/env python3
"""
Stage 1C: Full-Panel Live gnomAD v4.1 (807,162) vs gnomAD v2.1 (141,456)
Cross-Ancestry Tumor-Only Germline-Leakage & Canonical CDS Extraction Engine.

Covers ALL 825 unique genes across 5 clinical panels:
  1. FoundationOne CDx (324 genes)
  2. MSK-IMPACT 505 (505 genes)
  3. OrigiMed 450 (450 genes)
  4. Illumina TruSight Oncology 500 / TSO500 (523 genes)
  5. DFCI OncoPanel (447 genes — external benchmark vs Nassar Cancer Cell 2022)
"""
import concurrent.futures
import json
import threading
import time
import urllib.request
from pathlib import Path
import pandas as pd

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PAN_DIR = RAW_DIR / "panels"
VAL_DIR = RAW_DIR / "validation"
CACHE_FILE = VAL_DIR / "gnomad_full_825genes_v41_v21_cache.jsonl"

URL = "https://gnomad.broadinstitute.org/api"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ResearchPipeline/1.0", "Content-Type": "application/json"}

POPS = ("nfe", "eas", "afr", "sas", "amr", "asj", "fin")
CUTOFFS = (0.01, 0.005, 0.001, 0.0001)
CUTOFF_KEYS = {0.01: "1pct", 0.005: "0.5pct", 0.001: "0.1pct", 0.0001: "0.01pct"}

NONSYN_CSQ = {
    "missense_variant", "stop_gained", "frameshift_variant",
    "inframe_deletion", "inframe_insertion", "splice_acceptor_variant",
    "splice_donor_variant", "start_lost", "stop_lost",
}
SYN_CSQ = {"synonymous_variant", "stop_retained_variant"}

# Common legacy HGNC aliases used in older clinical panels
ALIAS_MAP = {
    "MLL": "KMT2A", "MLL2": "KMT2D", "MLL3": "KMT2C", "MLL4": "KMT2B",
    "H3F3A": "H3-3A", "H3F3B": "H3-3B", "H3F3C": "H3-5",
    "HIST1H3B": "H3C2", "HIST1H3C": "H3C3", "HIST1H3D": "H3C4",
    "HIST1H3E": "H3C6", "HIST1H3F": "H3C7", "HIST1H3G": "H3C8",
    "HIST1H3H": "H3C10", "HIST1H3I": "H3C11", "HIST1H3J": "H3C12",
    "HIST2H3C": "H3C14", "HIST2H3D": "H3C13", "HIST3H3": "H3-4",
    "HIST1H1C": "H1-2", "HIST1H2BD": "H2BC5",
    "PARK2": "PRKN", "WHSC1": "NSD2", "WHSC1L1": "NSD3",
    "FAM123B": "AMER1", "MYCL1": "MYCL", "C11orf30": "EMSY",
    "FAM46C": "TENT5C", "GPR124": "ADGRA2", "TCEB1": "ELOC",
    "RFWD2": "COP1", "PAK7": "PAK5", "BRE": "BABAM2", "WISP3": "CCN6",
    "MRE11A": "MRE11", "MUTYH": "MUTYH", "FAM175A": "ABRAXAS1",
    "FAAP24": "FAAP24", "BAP1": "BAP1", "C17orf70": "FAAP100",
    "C19orf40": "FAAP24", "C1orf86": "FAAP20", "SEPT9": "SEPTIN9",
    "SEP9": "SEPTIN9", "SETD8": "KMT5A", "SUV420H1": "KMT5B",
    "GNB2L1": "RACK1", "LPHN3": "ADGRL3", "BAI3": "ADGRB3",
    "EIF4E": "EIF4E", "PVT1": "PVT1", "TERC": "TERC",
    "GNA11": "GNA11", "PDCD1LG2": "PDCD1LG2", "CD274": "CD274",
    "AZGP1": "AZGP1", "SLX4": "SLX4", "PRSS8": "PRSS8",
    "HNF1A": "HNF1A", "KIAA1549": "KIAA1549", "ZNF217": "ZNF217",
    "RPS6KB2": "RPS6KB2", "PREX2": "PREX2", "RYBP": "RYBP",
    "FAM58A": "CCNQ", "CXorf40A": "EOLA1", "MLLT4": "AFDN",
    "H2AFX": "H2AX", "H3F3A": "H3-3A", "KIF5B": "KIF5B",
}

LOCK = threading.Lock()


def gql_query(query: str, retries: int = 5):
    payload = json.dumps({"query": query}).encode("utf-8")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(URL, data=payload, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            if "errors" in data and not data.get("data", {}).get("gene"):
                # Gene not found is not a transient error
                msg = str(data["errors"])
                if "Gene not found" in msg:
                    return None
                raise RuntimeError(msg)
            return data.get("data", {}).get("gene")
        except Exception as e:
            if attempt == retries:
                return None
            time.sleep(1.5 * attempt)
    return None


def fetch_gene_dataset(symbol: str, ensembl_id: str, dataset: str, ref_genome: str, need_exons: bool = True):
    tx_part = "transcripts { transcript_id exons { feature_type start stop } } " if need_exons else ""
    fields = (
        "gene_id symbol canonical_transcript_id " + tx_part +
        f"variants(dataset: {dataset}) {{ hgvsc hgvsp consequence "
        "exome { ac an populations { id ac an } } "
        "genome { ac an populations { id ac an } } }"
    )
    candidates = []
    if ensembl_id and str(ensembl_id).startswith("ENSG"):
        candidates.append(f'gene(gene_id: "{ensembl_id}", reference_genome: {ref_genome})')
    mapped = ALIAS_MAP.get(symbol, symbol)
    candidates.append(f'gene(gene_symbol: "{mapped}", reference_genome: {ref_genome})')
    if mapped != symbol:
        candidates.append(f'gene(gene_symbol: "{symbol}", reference_genome: {ref_genome})')

    for sel in candidates:
        g = gql_query(f"{{ {sel} {{ {fields} }} }}")
        if g and g.get("variants") is not None:
            return g
    return None


def parse_afs(variant: dict):
    ex = variant.get("exome") or {}
    ge = variant.get("genome") or {}
    tot_ac = (ex.get("ac") or 0) + (ge.get("ac") or 0)
    tot_an = (ex.get("an") or 0) + (ge.get("an") or 0)
    af_global = (tot_ac / tot_an) if tot_an > 0 else 0.0

    pop_ac = {p: 0 for p in POPS}
    pop_an = {p: 0 for p in POPS}
    for src in (ex, ge):
        for pop in src.get("populations") or []:
            pid = pop["id"]
            if pid in pop_ac:
                pop_ac[pid] += pop.get("ac") or 0
                pop_an[pid] += pop.get("an") or 0

    af_pop = {}
    grpmax_vals = []
    for p in POPS:
        an = pop_an[p]
        ac = pop_ac[p]
        af = (ac / an) if an > 0 else 0.0
        af_pop[p] = af
        if an >= 100:  # stable population denominator for grpmax
            grpmax_vals.append(af)
    af_grpmax = max(grpmax_vals) if grpmax_vals else af_global
    return af_global, af_grpmax, af_pop, tot_an


def get_cds_bp(g: dict) -> int:
    if not g:
        return 0
    ct = g.get("canonical_transcript_id")
    for t in g.get("transcripts") or []:
        if t.get("transcript_id") == ct:
            bp = sum(e["stop"] - e["start"] + 1 for e in (t.get("exons") or []) if e.get("feature_type") == "CDS")
            if bp > 0:
                return bp
    # fallback: max CDS across transcripts
    best = 0
    for t in g.get("transcripts") or []:
        bp = sum(e["stop"] - e["start"] + 1 for e in (t.get("exons") or []) if e.get("feature_type") == "CDS")
        if bp > best:
            best = bp
    return best


def process_gene(symbol: str, ensembl_id: str) -> dict:
    g4 = fetch_gene_dataset(symbol, ensembl_id, "gnomad_r4", "GRCh38", need_exons=True)
    if not g4:
        return {"query_symbol": symbol, "status": "not_found_r4"}
    ensg = g4.get("gene_id") or ensembl_id
    g2 = fetch_gene_dataset(g4.get("symbol") or symbol, ensg, "gnomad_r2_1", "GRCh37", need_exons=False)

    cds_bp_r4 = get_cds_bp(g4)
    cds_bp_r2 = 0
    tx_r4 = g4.get("canonical_transcript_id") or ""
    tx_r2 = (g2.get("canonical_transcript_id") or "") if g2 else ""
    same_tx = bool(tx_r4 and tx_r2 and tx_r4.split(".")[0] == tx_r2.split(".")[0])

    # Build lookup index for gnomAD v2.1 coding variants by hgvsc and hgvsp
    v2_by_c = {}
    v2_by_p = {}
    if g2:
        for v in g2.get("variants") or []:
            csq = str(v.get("consequence") or "")
            if csq not in NONSYN_CSQ and csq not in SYN_CSQ:
                continue
            af_g, af_m, _, _ = parse_afs(v)
            hc = v.get("hgvsc")
            hp = v.get("hgvsp")
            if hc:
                prev = v2_by_c.get(hc)
                if prev is None or af_m > prev[1]:
                    v2_by_c[hc] = (af_g, af_m)
            if hp and csq in NONSYN_CSQ:
                prev = v2_by_p.get(hp)
                if prev is None or af_m > prev[1]:
                    v2_by_p[hp] = (af_g, af_m)

    # Accumulators: strata[variant_class][strategy][cutoff_key] -> {mean: {pop: val}, var: {pop: val}}
    strategies = ("v41_grpmax", "v41_global", "v21_grpmax", "v21_global")
    acc = {}
    for vcls in ("nonsyn", "syn"):
        acc[vcls] = {}
        for strat in strategies:
            acc[vcls][strat] = {}
            for ck in CUTOFF_KEYS.values():
                acc[vcls][strat][ck] = {
                    "mean": {p: 0.0 for p in POPS},
                    "var": {p: 0.0 for p in POPS},
                }

    n_nonsyn_r4 = 0
    n_syn_r4 = 0
    n_matched_v21 = 0
    for v in g4.get("variants") or []:
        csq = str(v.get("consequence") or "")
        if csq in NONSYN_CSQ:
            vcls = "nonsyn"
            n_nonsyn_r4 += 1
        elif csq in SYN_CSQ:
            vcls = "syn"
            n_syn_r4 += 1
        else:
            continue

        af_g4, af_m4, af_pop4, tot_an4 = parse_afs(v)
        if tot_an4 == 0:
            continue

        # Match in gnomAD v2.1
        hc = v.get("hgvsc")
        hp = v.get("hgvsp")
        m2 = None
        if hc and hc in v2_by_c:
            m2 = v2_by_c[hc]
        elif vcls == "nonsyn" and hp and hp in v2_by_p:
            m2 = v2_by_p[hp]
        if m2 is not None:
            af_g2, af_m2 = m2
            n_matched_v21 += 1
        else:
            af_g2, af_m2 = 0.0, 0.0

        # True carrier probability in each ancestry from gnomAD v4.1 (807,162)
        carr = {p: (2.0 * af_pop4[p] * (1.0 - af_pop4[p]) + af_pop4[p] * af_pop4[p]) for p in POPS}
        var_ = {p: carr[p] * (1.0 - carr[p]) for p in POPS}

        strat_af = {
            "v41_grpmax": af_m4,
            "v41_global": af_g4,
            "v21_grpmax": af_m2,
            "v21_global": af_g2,
        }
        for strat, filt_af in strat_af.items():
            for c_val, ck in CUTOFF_KEYS.items():
                if filt_af < c_val:
                    d_m = acc[vcls][strat][ck]["mean"]
                    d_v = acc[vcls][strat][ck]["var"]
                    for p in POPS:
                        d_m[p] += carr[p]
                        d_v[p] += var_[p]

    # Round cleanly to 6 decimals to keep cache compact
    for vcls in ("nonsyn", "syn"):
        for strat in strategies:
            for ck in CUTOFF_KEYS.values():
                acc[vcls][strat][ck]["mean"] = {p: round(v, 6) for p, v in acc[vcls][strat][ck]["mean"].items()}
                acc[vcls][strat][ck]["var"] = {p: round(v, 6) for p, v in acc[vcls][strat][ck]["var"].items()}

    return {
        "query_symbol": symbol,
        "resolved_symbol": g4.get("symbol"),
        "gene_id": ensg,
        "status": "ok",
        "cds_bp_r4": cds_bp_r4,
        "cds_bp_r2": cds_bp_r2,
        "same_canonical_tx": same_tx,
        "has_v21": g2 is not None,
        "n_nonsyn_r4": n_nonsyn_r4,
        "n_syn_r4": n_syn_r4,
        "n_matched_v21": n_matched_v21,
        "leakage": acc,
    }


def main():
    t0 = time.time()
    df_uc = pd.read_csv(PAN_DIR / "ucladx_cancer_genes_review.txt", sep="\t")
    ensg_map = dict(zip(df_uc["Gene"].dropna(), df_uc["Gene_ID"].dropna()))

    s_f1 = set(df_uc.loc[df_uc["fmi_cdx_324"] == 1, "Gene"].dropna())
    s_tso = set(df_uc.loc[df_uc["trusight_523"] == 1, "Gene"].dropna())
    s_dfci = set(df_uc.loc[df_uc["profile_447"] == 1, "Gene"].dropna())
    s_imp = set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_IMPACT505.json").read_text())["genes"])
    s_ori = set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_pan_origimed_2020_panel.json").read_text())["genes"])

    all_genes = sorted(s_f1 | s_tso | s_dfci | s_imp | s_ori)
    print(f"Total union genes across 5 clinical panels: {len(all_genes)}", flush=True)

    done = {}
    if CACHE_FILE.exists():
        for line in CACHE_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["query_symbol"]] = rec
    todo = [g for g in all_genes if g not in done]
    print(f"Already cached: {len(done)}, remaining to fetch: {len(todo)}", flush=True)

    if todo:
        completed = 0
        with open(CACHE_FILE, "a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                futs = {ex.submit(process_gene, g, ensg_map.get(g, "")): g for g in todo}
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    with LOCK:
                        fout.write(json.dumps(rec) + "\n")
                        fout.flush()
                        done[rec["query_symbol"]] = rec
                        completed += 1
                        if completed % 50 == 0 or completed == len(todo):
                            ok_n = sum(1 for r in done.values() if r.get("status") == "ok")
                            print(f"  progress: {len(done)}/{len(all_genes)} (ok={ok_n}, elapsed={time.time()-t0:.1f}s)", flush=True)

    ok_records = [r for r in done.values() if r.get("status") == "ok"]
    miss = [g for g, r in done.items() if r.get("status") != "ok"]
    print(f"DONE Stage 1C: {len(ok_records)}/{len(all_genes)} genes resolved (missing={len(miss)}: {miss[:20]}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
