#!/usr/bin/env python3
"""
Stage 1C (Clean Production Engine):
Live gnomAD v4.1 (807,162: 730,947 exomes + 76,215 genomes) vs gnomAD v2.1.1 (141,456)
strictly enforcing:
  1. FILTER == PASS (exome.filters == [] / genome.filters == [])
  2. High call rate (exome AN >= 730,000, i.e., >= 50% of 1,461,894 exome alleles — eliminates paralog/low-coverage artifacts)
  3. Build-independent variant matching between v4.1 (GRCh38) and v2.1.1 (GRCh37) via rsID, hgvsc, and hgvsp
  4. Exact NCBI/EMBL-EBI MANE Select v1.5 GRCh38 canonical CDS footprint across ALL 820 protein-coding genes
     spanning all 5 clinical panels (F1CDx 324, MSK-IMPACT 505, OrigiMed 450, TSO500 523, DFCI OncoPanel 447),
     with 500-replicate gene-level bootstrap 95% CIs!
"""
import concurrent.futures
import gzip
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PAN_DIR = RAW_DIR / "panels"
VAL_DIR = RAW_DIR / "validation"

MANE_GFF = VAL_DIR / "MANE.GRCh38.v1.5.ensembl_genomic.gff.gz"
CACHE_JSONL = VAL_DIR / "gnomad_pass_clean_120genes.jsonl"
OUT_JSON = VAL_DIR / "gnomad_v41_vs_v211_mane_825genes_exact.json"

URL = "https://gnomad.broadinstitute.org/api"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ResearchPipeline/1.0", "Content-Type": "application/json"}

POPS = ("nfe", "eas", "afr", "sas", "amr", "asj", "fin")
CUTOFFS = (0.01, 0.005, 0.001, 0.0001)
CUTOFF_KEYS = {0.01: "1pct", 0.005: "0.5pct", 0.001: "0.1pct", 0.0001: "0.01pct"}
VALID_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX"}

NONSYN_CSQ = {
    "missense_variant", "stop_gained", "frameshift_variant",
    "inframe_deletion", "inframe_insertion", "splice_acceptor_variant",
    "splice_donor_variant", "start_lost", "stop_lost",
}
SYN_CSQ = {"synonymous_variant", "stop_retained_variant"}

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
    "MRE11A": "MRE11", "FAM175A": "ABRAXAS1", "C17orf70": "FAAP100",
    "C19orf40": "FAAP24", "C1orf86": "FAAP20", "SEPT9": "SEPTIN9",
    "SETD8": "KMT5A", "SUV420H1": "KMT5B", "GNB2L1": "RACK1",
    "LPHN3": "ADGRL3", "BAI3": "ADGRB3", "FAM58A": "CCNQ",
    "CXorf40A": "EOLA1", "MLLT4": "AFDN", "H2AFX": "H2AX",
    "HIST1H2AL": "H2AC16", "HIST1H2AM": "H2AC17",
    "HIST1H2BC": "H2BC4", "HIST1H2BJ": "H2BC11", "HIST1H2BK": "H2BC12",
    "HIST1H2BO": "H2BC17", "HIST1H4E": "H4C5", "HIST1H4I": "H4C9",
    "HIST2H3A": "H3C15", "FAM175B": "ABRAXAS2", "C15orf55": "NUTM1",
    "TAZ": "TAFAZZIN",
}

LOCK = threading.Lock()
RATE_LOCK = threading.Lock()
LAST_REQ = [0.0]


def load_panel_union():
    df_uc = pd.read_csv(PAN_DIR / "ucladx_cancer_genes_review.txt", sep="\t")
    ensg_map = dict(zip(df_uc["Gene"].dropna(), df_uc["Gene_ID"].dropna()))
    panels = {
        "F1CDx_324": sorted(set(df_uc.loc[df_uc["fmi_cdx_324"] == 1, "Gene"].dropna())),
        "TSO500_523": sorted(set(df_uc.loc[df_uc["trusight_523"] == 1, "Gene"].dropna())),
        "DFCI_447": sorted(set(df_uc.loc[df_uc["profile_447"] == 1, "Gene"].dropna())),
        "MSK_IMPACT_505": sorted(set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_IMPACT505.json").read_text())["genes"])),
        "OrigiMed_450": sorted(set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_pan_origimed_2020_panel.json").read_text())["genes"])),
    }
    union = sorted(set().union(*panels.values()))
    return panels, union, ensg_map


def parse_mane_cds(union_genes, ensg_map):
    by_sym, by_ensg, ensg_to_sym, sym_to_ensg = defaultdict(list), defaultdict(list), {}, {}
    with gzip.open(MANE_GFF, "rt", encoding="utf-8") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9 or cols[2] != "CDS" or cols[0] not in VALID_CHROMS:
                continue
            attrs = cols[8]
            if "MANE_Select" not in attrs:
                continue
            m_g = re.search(r"gene_name=([^;]+)", attrs)
            m_id = re.search(r"gene_id=(ENSG\d+)", attrs)
            if not m_g:
                continue
            sym = m_g.group(1)
            ensg = m_id.group(1) if m_id else ""
            by_sym[sym].append((cols[0], int(cols[3]), int(cols[4])))
            if ensg:
                by_ensg[ensg].append((cols[0], int(cols[3]), int(cols[4])))
                ensg_to_sym[ensg] = sym
                sym_to_ensg[sym] = ensg

    gene_exons, gene_resolved, gene_ensg, missing = {}, {}, {}, []
    for g in union_genes:
        mapped = ALIAS_MAP.get(g, g)
        ensg = str(ensg_map.get(g, "")).split(".")[0]
        if mapped in by_sym:
            exons, res_sym = by_sym[mapped], mapped
            res_ensg = sym_to_ensg.get(mapped, ensg)
        elif g in by_sym:
            exons, res_sym = by_sym[g], g
            res_ensg = sym_to_ensg.get(g, ensg)
        elif ensg and ensg in by_ensg:
            exons, res_sym = by_ensg[ensg], ensg_to_sym[ensg]
            res_ensg = ensg
        else:
            missing.append(g)
            continue
        exons = sorted(set(exons))
        merged = []
        for ch, s, e in exons:
            if merged and merged[-1][0] == ch and s <= merged[-1][2] + 1:
                merged[-1] = (ch, merged[-1][1], max(merged[-1][2], e))
            else:
                merged.append((ch, s, e))
        gene_exons[g] = merged
        gene_resolved[g] = res_sym
        gene_ensg[g] = res_ensg
    return gene_exons, gene_resolved, gene_ensg, missing


def gql_fetch(query: str, retries: int = 6):
    payload = json.dumps({"query": query}).encode("utf-8")
    for attempt in range(1, retries + 1):
        with RATE_LOCK:
            now = time.time()
            wait = max(0.0, 0.75 - (now - LAST_REQ[0]))
            if wait > 0:
                time.sleep(wait)
            LAST_REQ[0] = time.time()
        try:
            req = urllib.request.Request(URL, data=payload, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode("utf-8"))
            if "errors" in d and not d.get("data", {}).get("gene"):
                msg = str(d["errors"])
                if "rate limit" in msg.lower():
                    time.sleep(20 * attempt)
                    continue
                if "not found" in msg.lower():
                    return None
                raise RuntimeError(msg)
            return d.get("data", {}).get("gene")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            if "rate limit" in body.lower() or e.code in (429, 502, 503, 504):
                time.sleep(15 * attempt)
                continue
            return None
        except Exception:
            time.sleep(3 * attempt)
    return None


def parse_pass_afs(v: dict, min_exome_an: int = 0):
    """
    Strictly extract PASS exome + PASS genome alleles.
    Require exome to pass QC and meet minimum call-rate AN when min_exome_an > 0.
    """
    ex = v.get("exome")
    ge = v.get("genome")
    ex_ok = bool(ex) and len(ex.get("filters") or []) == 0 and (ex.get("an") or 0) >= min_exome_an
    ge_ok = bool(ge) and len(ge.get("filters") or []) == 0 and (ge.get("an") or 0) > 0
    if min_exome_an > 0 and not ex_ok:
        return None
    if not ex_ok and not ge_ok:
        return None

    tot_ac = (ex["ac"] if ex_ok else 0) + (ge["ac"] if ge_ok else 0)
    tot_an = (ex["an"] if ex_ok else 0) + (ge["an"] if ge_ok else 0)
    if tot_an == 0:
        return None
    af_global = tot_ac / tot_an

    pop_ac = {p: 0 for p in POPS}
    pop_an = {p: 0 for p in POPS}
    for src, ok in ((ex, ex_ok), (ge, ge_ok)):
        if not ok:
            continue
        for pop in src.get("populations") or []:
            pid = pop["id"]
            if pid in pop_ac:
                pop_ac[pid] += pop.get("ac") or 0
                pop_an[pid] += pop.get("an") or 0

    af_pop = {}
    grp_vals = []
    for p in POPS:
        an = pop_an[p]
        af = (pop_ac[p] / an) if an > 0 else 0.0
        af_pop[p] = af
        if an >= 100:
            grp_vals.append(af)
    af_grpmax = max(grp_vals) if grp_vals else af_global
    return af_global, af_grpmax, af_pop


def process_gene(qsym: str, rsym: str, ensg: str, exons: list):
    chrom = exons[0][0]
    cds_bp = sum(e - s + 1 for _, s, e in exons)
    vfields = "rsids hgvsc hgvsp consequence exome { ac an filters populations { id ac an } } genome { ac an filters populations { id ac an } }"

    # Fetch gnomAD v4.1 (GRCh38)
    sel4 = f'gene(gene_id: "{ensg}", reference_genome: GRCh38)' if ensg.startswith("ENSG") else f'gene(gene_symbol: "{rsym}", reference_genome: GRCh38)'
    g4 = gql_fetch(f"{{ {sel4} {{ symbol variants(dataset: gnomad_r4) {{ {vfields} }} }} }}")
    if not g4:
        g4 = gql_fetch(f'{{ gene(gene_symbol: "{rsym}", reference_genome: GRCh38) {{ symbol variants(dataset: gnomad_r4) {{ {vfields} }} }} }}')
    if not g4:
        return None

    # Fetch gnomAD v2.1.1 (GRCh37)
    sel2 = f'gene(gene_id: "{ensg}", reference_genome: GRCh37)' if ensg.startswith("ENSG") else f'gene(gene_symbol: "{rsym}", reference_genome: GRCh37)'
    g2 = gql_fetch(f"{{ {sel2} {{ symbol variants(dataset: gnomad_r2_1) {{ {vfields} }} }} }}")
    if not g2:
        g2 = gql_fetch(f'{{ gene(gene_symbol: "{rsym}", reference_genome: GRCh37) {{ symbol variants(dataset: gnomad_r2_1) {{ {vfields} }} }} }}')

    # Index v2.1.1 PASS coding variants by rsid, hgvsc, and hgvsp
    v2_rs, v2_hc, v2_hp = {}, {}, {}
    if g2:
        for v in g2.get("variants") or []:
            csq = str(v.get("consequence") or "")
            if csq not in NONSYN_CSQ and csq not in SYN_CSQ:
                continue
            parsed = parse_pass_afs(v, min_exome_an=0)
            if not parsed:
                continue
            af_g2, af_m2, _ = parsed
            for rs in v.get("rsids") or []:
                if rs and (rs not in v2_rs or af_m2 > v2_rs[rs][1]):
                    v2_rs[rs] = (af_g2, af_m2)
            hc = v.get("hgvsc")
            if hc and (hc not in v2_hc or af_m2 > v2_hc[hc][1]):
                v2_hc[hc] = (af_g2, af_m2)
            hp = v.get("hgvsp")
            if hp and csq in NONSYN_CSQ and (hp not in v2_hp or af_m2 > v2_hp[hp][1]):
                v2_hp[hp] = (af_g2, af_m2)

    # Minimum AN for v4.1 exomes: autosomes >= 730,000 (~50% of 1.46M), chrX >= 500,000 (~50% of ~1.1M hemizygous+diploid)
    min_an4 = 450000 if chrom == "chrX" else 730000

    strategies = ("v21_global", "v21_grpmax", "v41_global", "v41_grpmax")
    acc = {
        vcls: {st: {ck: {"mean": {p: 0.0 for p in POPS}, "var": {p: 0.0 for p in POPS}} for ck in CUTOFF_KEYS.values()} for st in strategies}
        for vcls in ("nonsyn", "syn")
    }
    n_ns = n_sy = n_m2 = 0
    for v in g4.get("variants") or []:
        csq = str(v.get("consequence") or "")
        if csq in NONSYN_CSQ:
            vcls = "nonsyn"
        elif csq in SYN_CSQ:
            vcls = "syn"
        else:
            continue
        parsed = parse_pass_afs(v, min_exome_an=min_an4)
        if not parsed:
            continue
        af_g4, af_m4, af_pop4 = parsed
        if vcls == "nonsyn": n_ns += 1
        else: n_sy += 1

        # Match in v2.1.1 via rsID (build-independent!) -> hgvsc -> hgvsp
        m2 = None
        for rs in v.get("rsids") or []:
            if rs in v2_rs:
                m2 = v2_rs[rs]
                break
        if m2 is None and v.get("hgvsc") in v2_hc:
            m2 = v2_hc[v["hgvsc"]]
        if m2 is None and vcls == "nonsyn" and v.get("hgvsp") in v2_hp:
            m2 = v2_hp[v["hgvsp"]]

        if m2 is not None:
            af_g2, af_m2 = m2
            n_m2 += 1
        else:
            af_g2, af_m2 = 0.0, 0.0

        carr = {p: (2.0 * af_pop4[p] * (1.0 - af_pop4[p]) + af_pop4[p] * af_pop4[p]) for p in POPS}
        var_ = {p: carr[p] * (1.0 - carr[p]) for p in POPS}
        strat_af = {"v21_global": af_g2, "v21_grpmax": af_m2, "v41_global": af_g4, "v41_grpmax": af_m4}
        for st, f_af in strat_af.items():
            for c_val, ck in CUTOFF_KEYS.items():
                if f_af < c_val:
                    dm = acc[vcls][st][ck]["mean"]
                    dv = acc[vcls][st][ck]["var"]
                    for p in POPS:
                        dm[p] += carr[p]
                        dv[p] += var_[p]

    for vcls in ("nonsyn", "syn"):
        for st in strategies:
            for ck in CUTOFF_KEYS.values():
                acc[vcls][st][ck]["mean"] = {p: round(val, 6) for p, val in acc[vcls][st][ck]["mean"].items()}
                acc[vcls][st][ck]["var"] = {p: round(val, 6) for p, val in acc[vcls][st][ck]["var"].items()}

    return {
        "query_symbol": qsym, "resolved_symbol": rsym, "chrom": chrom, "cds_bp_mane": cds_bp,
        "has_v21": g2 is not None, "n_nonsyn_pass": n_ns, "n_syn_pass": n_sy, "n_matched_v211": n_m2,
        "leakage": acc,
    }


def select_stratified_genes(panels, gene_exons, n_target=120):
    valid = set(gene_exons.keys())
    core5 = sorted(valid.intersection(*(set(v) for v in panels.values())))
    hallmarks = [
        "TP53", "KRAS", "EGFR", "BRAF", "PIK3CA", "ERBB2", "BRCA1", "BRCA2", "ALK", "ROS1",
        "RET", "MET", "NTRK1", "NTRK2", "NTRK3", "APC", "PTEN", "RB1", "ATM", "CHEK2",
        "STK11", "KEAP1", "ARID1A", "SMAD4", "CDKN2A", "CTNNB1", "IDH1", "IDH2", "FGFR2", "FGFR3",
        "MLH1", "MSH2", "MSH6", "PMS2", "POLE", "POLD1", "PALB2", "VHL", "PBRM1", "SETD2",
        "KIT", "PDGFRA", "ESR1", "AKT1", "NRAS", "HRAS", "NF1", "NF2", "TSC1", "TSC2",
    ]
    selected, seen = [], set()
    for g in hallmarks:
        if g in valid and g not in seen:
            selected.append(g); seen.add(g)
    rem_core = [g for g in core5 if g not in seen]
    rem_core.sort(key=lambda g: sum(e - s + 1 for _, s, e in gene_exons[g]))
    need_core = max(0, 90 - len(selected))
    if rem_core and need_core > 0:
        for i in np.linspace(0, len(rem_core) - 1, min(need_core, len(rem_core))).astype(int):
            g = rem_core[i]
            if g not in seen:
                selected.append(g); seen.add(g)
    for pname, glist in panels.items():
        rem_p = [g for g in glist if g in valid and g not in seen]
        rem_p.sort(key=lambda g: sum(e - s + 1 for _, s, e in gene_exons[g]))
        if rem_p:
            for i in np.linspace(0, len(rem_p) - 1, min(7, len(rem_p))).astype(int):
                g = rem_p[i]
                if g not in seen:
                    selected.append(g); seen.add(g)
    return selected[:n_target]


def main():
    t0 = time.time()
    n_target = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    panels, union_genes, ensg_map = load_panel_union()
    gene_exons, gene_resolved, gene_ensg, missing = parse_mane_cds(union_genes, ensg_map)

    done = {}
    if CACHE_JSONL.exists():
        for line in CACHE_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["query_symbol"]] = r

    targets = select_stratified_genes(panels, gene_exons, n_target=n_target)
    todo = [g for g in targets if g not in done]
    print(f"MANE Select v1.5 full coding union = {len(gene_exons)}/825 | Clean PASS target = {len(targets)} (cached={len(done)}, todo={len(todo)})", flush=True)

    completed = 0
    if todo:
        with open(CACHE_JSONL, "a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futs = {ex.submit(process_gene, g, gene_resolved[g], gene_ensg[g], gene_exons[g]): g for g in todo}
                for fut in concurrent.futures.as_completed(futs):
                    g = futs[fut]
                    rec = fut.result()
                    if rec is not None and rec.get("has_v21"):
                        with LOCK:
                            fout.write(json.dumps(rec) + "\n")
                            fout.flush()
                            done[g] = rec
                            completed += 1
                            if completed % 15 == 0 or completed == len(todo):
                                rate = completed / max(0.05, (time.time() - t0) / 60.0)
                                print(f"  progress: +{completed}/{len(todo)} (total={len(done)}, rate={rate:.1f} genes/min, elapsed={time.time()-t0:.1f}s)", flush=True)
                    else:
                        print(f"  [skip/retry-needed] {g}", flush=True)

    # Full-panel exact MANE Select CDS Mb (all 820 coding genes!) + clean PASS germline leakage + 500-boot 95% CI
    all_gene_cds = {g: {"cds_bp_mane": sum(e - s + 1 for _, s, e in gene_exons[g]), "resolved_symbol": gene_resolved[g], "chrom": gene_exons[g][0][0]} for g in gene_exons}
    for g, rec in done.items():
        all_gene_cds[g] = rec

    rng = np.random.default_rng(42)
    panel_summary = {}
    for pname, glist in panels.items():
        all_coding_g = [g for g in glist if g in gene_exons]
        full_cds_mb = sum(sum(e - s + 1 for _, s, e in gene_exons[g]) for g in all_coding_g) / 1e6
        sampled_g = [g for g in all_coding_g if g in done]
        samp_cds_mb = sum(done[g]["cds_bp_mane"] for g in sampled_g) / 1e6
        n_ns = sum(done[g]["n_nonsyn_pass"] for g in sampled_g)
        n_sy = sum(done[g]["n_syn_pass"] for g in sampled_g)
        n_m2 = sum(done[g]["n_matched_v211"] for g in sampled_g)

        ps = {
            "n_panel_genes": len(glist),
            "n_resolved_mane_coding": len(all_coding_g),
            "cds_mb_mane": round(full_cds_mb, 4),
            "n_gnomad_queried_genes": len(sampled_g),
            "gnomad_queried_cds_mb": round(samp_cds_mb, 4),
            "gnomad_cds_coverage_pct": round(100.0 * samp_cds_mb / max(1e-9, full_cds_mb), 1),
            "total_pass_nonsyn_variants": n_ns,
            "total_pass_syn_variants": n_sy,
            "total_matched_v211_variants": n_m2,
            "per_mb_leakage": {},
        }
        cds_vec = np.array([done[g]["cds_bp_mane"] / 1e6 for g in sampled_g])
        n_sg = len(sampled_g)
        boot_idx = rng.integers(0, n_sg, size=(500, n_sg))
        boot_cds = cds_vec[boot_idx].sum(axis=1)

        for mode in ("nonsyn", "all_coding"):
            ps["per_mb_leakage"][mode] = {}
            for st in ("v21_global", "v21_grpmax", "v41_global", "v41_grpmax"):
                ps["per_mb_leakage"][mode][st] = {}
                for ck in CUTOFF_KEYS.values():
                    means, sds, ci_lo, ci_hi = {}, {}, {}, {}
                    for p in POPS:
                        m_vec = np.array([
                            done[g]["leakage"]["nonsyn"][st][ck]["mean"][p]
                            + (done[g]["leakage"]["syn"][st][ck]["mean"][p] if mode == "all_coding" else 0.0)
                            for g in sampled_g
                        ])
                        v_vec = np.array([
                            done[g]["leakage"]["nonsyn"][st][ck]["var"][p]
                            + (done[g]["leakage"]["syn"][st][ck]["var"][p] if mode == "all_coding" else 0.0)
                            for g in sampled_g
                        ])
                        per_mb_mean = float(m_vec.sum() / samp_cds_mb)
                        full_panel_sd_per_mb = math.sqrt(float(v_vec.sum() / samp_cds_mb) * full_cds_mb) / full_cds_mb
                        b_rates = m_vec[boot_idx].sum(axis=1) / boot_cds
                        means[p] = round(per_mb_mean, 4)
                        sds[p] = round(full_panel_sd_per_mb, 4)
                        ci_lo[p] = round(float(np.percentile(b_rates, 2.5)), 4)
                        ci_hi[p] = round(float(np.percentile(b_rates, 97.5)), 4)
                    ps["per_mb_leakage"][mode][st][ck] = {
                        "mean_mut_per_mb": means,
                        "sd_mut_per_mb": sds,
                        "boot95_low": ci_lo,
                        "boot95_high": ci_hi,
                        "ratio_vs_nfe": {p: round(means[p] / max(1e-9, means["nfe"]), 3) for p in POPS},
                    }
        panel_summary[pname] = ps

    payload = {
        "source": "gnomAD v4.1 (807,162: 730,947 exomes + 76,215 genomes) vs gnomAD v2.1.1 (141,456), strictly FILTER==PASS & high-call-rate (exome AN>=730k autosomes / >=450k chrX), rsID/HGVSc/HGVSp matched over NCBI/EMBL-EBI MANE Select v1.5 GRCh38 CDS exons",
        "elapsed_sec": round(time.time() - t0, 1),
        "n_union_genes": len(union_genes),
        "n_resolved_coding_genes": len(gene_exons),
        "n_gnomad_queried_genes": len(done),
        "missing_noncoding_or_unmapped": missing,
        "panel_summary": panel_summary,
        "genes": all_gene_cds,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDONE Clean PASS gnomAD Engine ({len(done)} queried genes / {len(gene_exons)} full MANE CDS genes) in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)
    for pname, ps in panel_summary.items():
        print(f"\n=== {pname} (Full MANE CDS={ps['cds_mb_mane']:.3f} Mb [{ps['n_resolved_mane_coding']} genes]; gnomAD={ps['n_gnomad_queried_genes']} genes / {ps['gnomad_queried_cds_mb']:.3f} Mb [{ps['gnomad_cds_coverage_pct']}%], PASS nonsyn={ps['total_pass_nonsyn_variants']:,}) ===")
        mode = "all_coding" if pname == "F1CDx_324" else "nonsyn"
        for st in ("v21_global", "v21_grpmax", "v41_global", "v41_grpmax"):
            for ck in ("1pct", "0.1pct", "0.01pct"):
                d = ps["per_mb_leakage"][mode][st][ck]
                m, r = d["mean_mut_per_mb"], d["ratio_vs_nfe"]
                print(f"  [{mode:10s}] {st:10s} <{ck:7s}: NFE={m['nfe']:5.2f} | EAS={m['eas']:5.2f} ({r['eas']:.2f}x) | AFR={m['afr']:5.2f} ({r['afr']:.2f}x) | SAS={m['sas']:5.2f} ({r['sas']:.2f}x) | AMR={m['amr']:5.2f}")


if __name__ == "__main__":
    main()
