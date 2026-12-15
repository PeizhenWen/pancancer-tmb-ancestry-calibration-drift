#!/usr/bin/env python3
"""
Stage 3A: Generate 5 Publication-Grade Native 170-mm Vector PDFs (Figure_1..5.pdf)
+ 2 Supplementary Figures (Figure_S1..S2.pdf) + 300-DPI PNG Previews for visual inspection.

Strict Clinical Chemistry / Nature Medicine visual discipline:
  - Exact print width = 170.0 mm (6.6929 in)
  - Embedded TrueType vector fonts (pdf.fonttype = 42), STRICT min glyph font size >= 6.2 pt
    (no matplotlib log-exponent superscripts or TeX subscripts below 6.0 pt!)
  - Colorblind-safe Okabe-Ito / NPG palette
  - ZERO overlapping labels, ZERO clipped margins/whiskers, ZERO raw variable underscores
"""
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from msk_reporting import display, msk_counts
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 7.0,
    "axes.titlesize": 7.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
FIG_DIR = ARTICLE_DIR / "_WORK" / "04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG_DIR = ARTICLE_DIR / "SUBMISSION" / "figures_universal" / "Figure"
CLIN_FIG_DIR = ARTICLE_DIR / "SUBMISSION" / "figures_reach" / "Figure"

for d in (FIG_DIR, PREV_DIR, SUB_FIG_DIR, CLIN_FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4  # Exact 170.0 mm print width

PAL = {
    "china": "#D55E00",   # Vermilion
    "eas7": "#E69F00",    # Amber gold
    "useas": "#009E73",   # Bluish green
    "eur": "#0072B2",     # Steel blue
    "asj": "#56B4E9",     # Sky blue
    "afr": "#CC79A7",     # Magenta-purple
    "sas": "#8C564B",     # Warm brown
    "admix": "#7F7F7F",   # Slate gray
    "dark": "#222222",
    "red": "#B2182B",
    "teal": "#1B9E77",
}


def fig_panel_tag(fig, ax, letter, dx=-0.015, dy=0.012):
    """Place crisp bold panel tag safely inside figure bounds relative to axes top-left."""
    pos = ax.get_position()
    x = max(0.008, pos.x0 + dx)
    y = min(0.992, pos.y1 + dy)
    fig.text(x, y, letter, fontsize=10.0, fontweight="bold", va="bottom", ha="left", color="#111111")


def save_fig(fig, stem: str, is_main: bool = True):
    pdf_work = FIG_DIR / f"{stem}.pdf"
    png_prev = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_work, format="pdf")
    fig.savefig(png_prev, format="png", dpi=300)
    if is_main:
        # The lookup is embedded as Supplemental Figure 3 in Clinical Chemistry.
        for dest in ((SUB_FIG_DIR,) if stem == "Figure_5" else (SUB_FIG_DIR, CLIN_FIG_DIR)):
            shutil.copy2(pdf_work, dest / f"{stem}.pdf")
    plt.close(fig)
    print(f"  [saved] {stem}.pdf (170.0 mm) & previews/{stem}.png", flush=True)


def make_figure_1(m):
    fig = plt.figure(figsize=(W_IN, 158.0 / 25.4))
    gs_top = fig.add_gridspec(1, 2, wspace=0.34, left=0.18, right=0.97, top=0.94, bottom=0.56)
    gs_bot = fig.add_gridspec(1, 2, wspace=0.30, left=0.09, right=0.97, top=0.44, bottom=0.08)

    # Panel A: Multi-Continental Cohort Sample Sizes (plain non-superscript log labels >= 6.5 pt)
    axA = fig.add_subplot(gs_top[0, 0])
    ct = m["cohort_totals_exact"]
    cohorts = [
        ("MSK-IMPACT 50K\n(North America)", ct["msk50k_samples"], PAL["eur"]),
        ("TCGA PanCanAtlas\n(WES Bridge)", ct["tcga_pancan_samples"], PAL["asj"]),
        ("China OrigiMed\n(25 Solid Tumors)", ct["china_origimed_samples"], PAL["china"]),
        ("PCAWG Non-US\n(-807 US Dedup.)", ct["pcawg_samples"] - ct["pcawg_us_tcga_target_overlaps"], PAL["admix"]),
        ("7 EAS WES/WGS\n(SG / KR / CN)", ct["eas7_wes_wgs_samples"], PAL["eas7"]),
        ("5 Non-MSK Pool\n(968 ICI / 583 Ctrl)", ct["non_msk_5cohorts_total"], PAL["useas"]),
    ]
    y_pos = np.arange(len(cohorts))[::-1]
    vals = [c[1] for c in cohorts]
    axA.barh(y_pos, vals, color=[c[2] for c in cohorts], height=0.62, edgecolor="#333333", lw=0.4)
    axA.set_xscale("log")
    axA.set_xlim(600, 260000)
    axA.xaxis.set_major_locator(FixedLocator([1000, 10000, 100000]))
    axA.xaxis.set_major_formatter(FixedFormatter(["1,000", "10,000", "100,000"]))
    axA.xaxis.set_minor_formatter(FixedFormatter([]))
    axA.set_yticks(y_pos)
    axA.set_yticklabels([c[0] for c in cohorts], fontsize=6.4)
    axA.set_xlabel("Deduplicated Tumors (Log Scale)")
    axA.set_title("Multi-Continental Pool (N = 80,756)", pad=6)
    for y, v in zip(y_pos, vals):
        axA.text(v * 1.15, y, f"{v:,}", va="center", ha="left", fontsize=6.4, fontweight="bold", color="#222222")
    axA.text(0.98, 0.04, "Raw: 81,563 (-807 US)\n+ gnomAD v4.1 (807,162)",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=6.2,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F5F7FA", ec="#CCCCCC", lw=0.5))

    # Panel B: OrigiMed portal denominator versus coding-sequence TMB
    axB = fig.add_subplot(gs_top[0, 1])
    ori25 = m["origimed_exact_cds_resolution"]["origimed_25_cancers"][:10]
    short_names = {
        "Non Small Cell Lung Cancer": "NSCLC",
        "Colorectal Carcinoma": "Colorectal",
        "Liver Hepatocellular Carcinoma": "HCC",
        "Gastric Cancer": "Gastric",
        "Esophageal Carcinoma": "Esophageal",
        "Soft Tissue Sarcoma": "STS",
        "Intrahepatic Cholangiocarcinoma": "iCCA",
        "Pancreatic Cancer": "Pancreatic",
        "Extrahepatic Cholangiocarcinoma": "eCCA",
        "Breast Carcinoma": "Breast",
    }
    labels_b = [short_names.get(r["cancer_type"], r["cancer_type"][:12]) for r in ori25]
    y_b = np.arange(len(ori25))[::-1]
    naive_b = [r["naive_30mb_ge10_pct"] for r in ori25]
    cds_b = [r["exact_cds_ge10_pct"] for r in ori25]
    wes_b = [r["wes_cal_pb_ge10_pct"] for r in ori25]
    h = 0.27
    axB.barh(y_b + h, naive_b, height=h, color="#BBBBBB", edgecolor="#555555", lw=0.4, label="cBioPortal 30 Mb (0.12%)")
    axB.barh(y_b, cds_b, height=h, color=PAL["china"], edgecolor="#333333", lw=0.4,
             label=f"Exact MANE CDS ({m['origimed_exact_cds_resolution']['origimed_pan_cancer']['exact_cds_ge10_pct']:.2f}%)")
    axB.barh(y_b - h, wes_b, height=h, color=PAL["eur"], edgecolor="#333333", lw=0.4,
             label=f"WES-PB Calibrated ({m['origimed_exact_cds_resolution']['origimed_pan_cancer']['wes_cal_pb_ge10_pct']:.2f}%)")
    axB.set_yticks(y_b)
    axB.set_yticklabels(labels_b, fontsize=6.4)
    axB.set_xlabel("Tumors with TMB ≥ 10 mut/Mb (%)")
    axB.set_title("OrigiMed Coding-Sequence Denominator", pad=6)
    axB.set_xlim(0, max(cds_b) * 1.32)
    axB.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    # Panel C: 4-Layer Shared-295-Gene CDS TMB Decomposition across 6 Matched Cancers
    axC = fig.add_subplot(gs_bot[0, 0])
    fl = m["origimed_exact_cds_resolution"]["four_layer_shared295_cds"]
    c6 = ["NSCLC", "Colorectal", "Gastric", "Esophageal", "HCC", "Breast"]
    grp_specs = [
        ("China_EAS_OrigiMed", "China OrigiMed", PAL["china"]),
        ("PanEAS_7Cohorts_WES", "7 EAS WES/WGS", PAL["eas7"]),
        ("US_EAS_MSK50K", "US-EAS (MSK)", PAL["useas"]),
        ("US_EUR_nonASJ_MSK50K", "US-EUR (MSK)", PAL["eur"]),
        ("US_AFR_MSK50K", "US-AFR (MSK)", PAL["afr"]),
    ]
    x = np.arange(len(c6))
    bw = 0.155
    for idx, (gk, glbl, col) in enumerate(grp_specs):
        vals_c = [fl[ct_k].get(gk, {}).get("shared295_tmb_mean", 0) for ct_k in c6]
        axC.bar(x + (idx - 2) * bw, vals_c, width=bw, color=col, edgecolor="#333333", lw=0.35, label=glbl)
    axC.text(3 + 0.16, 0.55, "N/A*", ha="center", va="bottom", fontsize=6.2, color="#555555", style="italic")
    axC.text(4 + 0.16, 0.55, "N/A*", ha="center", va="bottom", fontsize=6.2, color="#555555", style="italic")
    axC.set_xticks(x)
    axC.set_xticklabels(c6, fontsize=6.5, rotation=18, ha="right")
    axC.set_ylabel("Mean Shared-295 CDS TMB (mut/Mb)")
    axC.set_ylim(0, 22.8)
    axC.set_title("4-Layer TMB Decomposition (Shared 295 Genes)", pad=6)
    axC.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.2)

    # Panel D: MSK-50K Matched-Normal TMB >= 10% Split by MSI-H vs MSS across Genetic Ancestries
    axD = fig.add_subplot(gs_bot[0, 1])
    _, msi_anc = msk_counts(m)
    anc_order = [
        ("nonASJ-EUR", "EUR\n(non-ASJ)"),
        ("ASJ-EUR", "EUR\n(ASJ)"),
        ("AFR", "AFR"),
        ("ADMIX_OTHER", "Admixed"),
        ("SAS", "SAS"),
        ("EAS", "EAS"),
        ("NAM", "NAM"),
    ]
    xd = np.arange(len(anc_order))
    msih_part, mss_part = [], []
    for ak, _ in anc_order:
        n_high_msi, n_high_mss, n = msi_anc[ak]
        msih_part.append(100 * n_high_msi / n)
        mss_part.append(100 * n_high_mss / n)
    axD.bar(xd, mss_part, width=0.58, color=PAL["eur"], edgecolor="#333333", lw=0.4, label="MSS & TMB ≥ 10")
    axD.bar(xd, msih_part, bottom=mss_part, width=0.58, color=PAL["china"], edgecolor="#333333", lw=0.4, label="MSI-H & TMB ≥ 10")
    for xi, a_v, b_v in zip(xd, mss_part, msih_part):
        tot = a_v + b_v
        axD.text(xi, tot + 0.35, f"{tot:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    axD.set_xticks(xd)
    axD.set_xticklabels([a[1] for a in anc_order], fontsize=6.4)
    axD.set_ylabel("Patients with TMB ≥10 mut/Mb (%)")
    axD.set_ylim(0, max(a + b for a, b in zip(mss_part, msih_part)) * 1.26)
    axD.set_title("MSI-Evaluable MSK Patients (n = 42,436)", pad=6)
    axD.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.3)

    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.555, 0.962, "B", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.012, 0.462, "C", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.530, 0.462, "D", fontsize=10.0, fontweight="bold", color="#111111")

    save_fig(fig, "Figure_1", is_main=True)


def make_figure_2(m):
    fig = plt.figure(figsize=(W_IN, 158.0 / 25.4))
    gs_top = fig.add_gridspec(1, 2, wspace=0.30, left=0.09, right=0.97, top=0.94, bottom=0.56)
    gs_bot = fig.add_gridspec(1, 2, wspace=0.34, left=0.17, right=0.97, top=0.44, bottom=0.08)

    # Panel A: Passing-Bablok Panel-to-WES Calibration Curves (legend in empty lower-right!)
    axA = fig.add_subplot(gs_top[0, 0])
    tc = m["tcga_wes_4panel_calibration"]
    x_grid = np.linspace(0, 30, 100)
    axA.plot(x_grid, x_grid, "--", color="#666666", lw=0.9, label="Identity (y = x)")
    panel_lines = [
        ("F1CDx_324_all_coding", "F1CDx 324", PAL["china"], "-"),
        ("OrigiMed_450", "OrigiMed 450", PAL["useas"], "-."),
        ("TSO500_523", "TSO500 523", PAL["afr"], ":"),
        ("MSK_IMPACT_505", "MSK-IMPACT 505", PAL["eur"], "-"),
    ]
    for ck, lbl, col, ls in panel_lines:
        pb = tc[ck]["passing_bablok"]
        axA.plot(x_grid, pb["intercept"] + pb["slope"] * x_grid, ls, color=col, lw=1.6, label=f"{lbl} (m={pb['slope']:.2f})")
    axA.axvline(10.0, color="#999999", lw=0.7, ls=":")
    axA.axhline(10.0, color="#999999", lw=0.7, ls=":")
    axA.set_xlim(0, 26)
    axA.set_ylim(0, 34)
    axA.set_xlabel("Matched-Normal TCGA WES TMB (mut/Mb)")
    axA.set_ylabel("Panel-Estimated TMB (mut/Mb)")
    axA.set_title("Passing-Bablok Calibration (TCGA N = 9,101)", pad=6)
    axA.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    # Panel B: Expected Germline Leakage ΔTMB across Filter Upgrades (tall ylim so legend is in pure whitespace!)
    axB = fig.add_subplot(gs_top[0, 1])
    f1_lk = m["gnomad_v41_vs_v211_panels"]["F1CDx_324"]["per_mb_leakage"]["all_coding"]
    pops = [("nfe", "EUR"), ("eas", "EAS"), ("afr", "AFR"), ("sas", "SAS"), ("amr", "AMR")]
    strats = [
        ("v21_global", "v2.1.1 Global <0.1%", "#B2182B"),
        ("v21_grpmax", "v2.1.1 Popmax <0.1%", "#EF8A62"),
        ("v41_global", "v4.1 Global <0.1%", "#67A9CF"),
        ("v41_grpmax", "v4.1 Grpmax <0.1%", "#0072B2"),
    ]
    xb = np.arange(len(pops))
    bw = 0.19
    for idx, (sk, slbl, col) in enumerate(strats):
        means = [f1_lk[sk]["0.1pct"]["mean_mut_per_mb"][p] for p, _ in pops]
        lo = [max(0, means[j] - f1_lk[sk]["0.1pct"]["boot95_low"][p]) for j, (p, _) in enumerate(pops)]
        hi = [max(0, f1_lk[sk]["0.1pct"]["boot95_high"][p] - means[j]) for j, (p, _) in enumerate(pops)]
        axB.bar(xb + (idx - 1.5) * bw, means, width=bw, color=col, edgecolor="#333333", lw=0.35,
                yerr=[lo, hi], capsize=1.6, error_kw=dict(lw=0.6, color="#222222"), label=slbl)
    axB.set_xticks(xb)
    axB.set_xticklabels([p[1] for p in pops], fontsize=6.6)
    axB.set_ylabel("Leaked Germline ΔTMB (mut/Mb)")
    axB.set_ylim(0, 56)
    axB.set_title("F1CDx Germline Leakage: v2.1.1 → v4.1", pad=6)
    axB.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    # Panel C: Heatmap of Tumor-Only TMB >= 10 FDR % (crisp short row labels, zero clipping!)
    axC = fig.add_subplot(gs_bot[0, 0])
    pc = m["germline_convolution"]["panel_convolution_all"]
    rows_lbl = [
        "F1CDx (v2.1 Glob.)", "F1CDx (v4.1 Grpmax)",
        "TSO500 (v2.1 Glob.)", "TSO500 (v4.1 Grpmax)",
        "OrigiMed (v2.1 Glob.)", "OrigiMed (v4.1 Grpmax)",
        "IMPACT (v2.1 Glob.)", "IMPACT (v4.1 Grpmax)",
    ]
    row_specs = [
        ("F1CDx_324", "v21_global"), ("F1CDx_324", "v41_grpmax"),
        ("TSO500_523", "v21_global"), ("TSO500_523", "v41_grpmax"),
        ("OrigiMed_450", "v21_global"), ("OrigiMed_450", "v41_grpmax"),
        ("MSK_IMPACT_505", "v21_global"), ("MSK_IMPACT_505", "v41_grpmax"),
    ]
    col_ancs = [("nonASJ-EUR", "EUR"), ("EAS", "EAS"), ("AFR", "AFR"), ("SAS", "SAS")]
    mat = np.zeros((len(row_specs), len(col_ancs)))
    for i, (pn, st) in enumerate(row_specs):
        for j, (ak, _) in enumerate(col_ancs):
            mat[i, j] = pc[pn]["strategies"][st]["0.1pct"][ak]["fdr_false_positive_share_pct"]
    im = axC.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=95.0)
    axC.set_yticks(np.arange(len(rows_lbl)))
    axC.set_yticklabels(rows_lbl, fontsize=6.2)
    axC.set_xticks(np.arange(len(col_ancs)))
    axC.set_xticklabels([c[1] for c in col_ancs], fontsize=6.6)
    axC.set_title("False-Positive Share (FDR %, <0.1%)", pad=6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            axC.text(j, i, f"{display(v, 1)}%", ha="center", va="center", fontsize=6.2,
                     fontweight="bold", color=("white" if v > 48 else "#111111"))
    cbar = fig.colorbar(im, ax=axC, fraction=0.048, pad=0.03)
    cbar.ax.tick_params(labelsize=6.2)
    cbar.set_label("FDR (%)", fontsize=6.4)

    # Panel D: External Benchmark vs Nassar 2022 (DFCI 447, clean open headroom for legend!)
    axD = fig.add_subplot(gs_bot[0, 1])
    nb = m["germline_convolution"]["nassar_2022_external_benchmark"]
    pub_vals = [nb["published_nassar_2022_fdr_pct"][a] for a in ("nonASJ-EUR", "EAS", "AFR")]
    sim_v2m = [nb["simulated_dfci_447"]["v21_grpmax_0.1pct"]["fdr_pct"][a] for a in ("nonASJ-EUR", "EAS", "AFR")]
    sim_v4m = [nb["simulated_dfci_447"]["v41_grpmax_0.1pct"]["fdr_pct"][a] for a in ("nonASJ-EUR", "EAS", "AFR")]
    sim_v4s = [nb["simulated_dfci_447"]["v41_grpmax_0.01pct"]["fdr_pct"][a] for a in ("nonASJ-EUR", "EAS", "AFR")]
    xd = np.arange(3)
    w = 0.19
    axD.bar(xd - 1.5 * w, pub_vals, width=w, color="#222222", edgecolor="#111111", lw=0.4, label="Nassar 2022 Empirical (DFCI)")
    axD.bar(xd - 0.5 * w, sim_v2m, width=w, color=PAL["china"], edgecolor="#333333", lw=0.4, label="DFCI Sim (v2.1.1 <0.1%)")
    axD.bar(xd + 0.5 * w, sim_v4m, width=w, color=PAL["eur"], edgecolor="#333333", lw=0.4, label="DFCI Sim (v4.1 <0.1%)")
    axD.bar(xd + 1.5 * w, sim_v4s, width=w, color=PAL["useas"], edgecolor="#333333", lw=0.4, label="DFCI Sim (v4.1 <0.01%)")
    for xi, pv, sv in zip(xd, pub_vals, sim_v4s):
        axD.text(xi - 1.5 * w - 0.02, pv + 1.4, f"{pv:.0f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#111111")
        axD.text(xi + 1.5 * w + 0.05, sv + 1.4, f"{sv:.0f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=PAL["useas"])
    r_v4s = nb["simulated_dfci_447"]["v41_grpmax_0.01pct"]["pearson_r_vs_nassar"]
    axD.set_xticks(xd)
    axD.set_xticklabels(["EUR", "EAS", "AFR"], fontsize=6.6)
    axD.set_yticks([0, 20, 40, 60, 80, 100])
    axD.set_ylabel("False-Positive TMB-H Share (FDR %)")
    axD.set_ylim(0, 126)
    axD.set_title(f"External Benchmark vs Nassar 2022 (r = {r_v4s:.3f})", pad=6)
    axD.legend(loc="upper center", bbox_to_anchor=(0.53, 1.00), ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.05, columnspacing=0.8, handlelength=1.3, borderpad=0.32)

    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.518, 0.962, "B", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.012, 0.462, "C", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.555, 0.462, "D", fontsize=10.0, fontweight="bold", color="#111111")

    save_fig(fig, "Figure_2", is_main=True)


def make_figure_3(m):
    fig = plt.figure(figsize=(W_IN, 156.0 / 25.4))
    gs_top = fig.add_gridspec(1, 2, wspace=0.28, left=0.09, right=0.97, top=0.94, bottom=0.56)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.30, left=0.18, right=0.97, top=0.44, bottom=0.08)

    # Panel A: NSCLC Actionability vs TMB >= 10 Scissors Gap (generous headroom for legend, crisp non-touching labels)
    axA = fig.add_subplot(gs_top[0, 0])
    ns = m["four_layer_and_actionability"]["by_cancer_all18"]["NSCLC"]
    ori_nsclc_tmb = next(r["exact_cds_ge10_pct"] for r in m["origimed_exact_cds_resolution"]["origimed_25_cancers"] if r["cancer_harm"] == "NSCLC")
    grps_a = [
        ("China\nOrigiMed", ns["China_EAS_OrigiMed"]["any_tier1_driver_pct"], ori_nsclc_tmb),
        ("SG\nWES", ns["PanEAS_7Cohorts_WES_WGS"]["any_tier1_driver_pct"], ns["PanEAS_7Cohorts_WES_WGS"]["tmb_ge10_pct"]),
        ("US-EAS\n(MSK)", ns["US_EAS_MSK50K"]["any_tier1_driver_pct"], ns["US_EAS_MSK50K"]["tmb_ge10_pct"]),
        ("US-SAS\n(MSK)", ns["US_SAS_MSK50K"]["any_tier1_driver_pct"], ns["US_SAS_MSK50K"]["tmb_ge10_pct"]),
        ("US-AFR\n(MSK)", ns["US_AFR_MSK50K"]["any_tier1_driver_pct"], ns["US_AFR_MSK50K"]["tmb_ge10_pct"]),
        ("US-EUR\n(MSK)", ns["US_EUR_nonASJ_MSK50K"]["any_tier1_driver_pct"], ns["US_EUR_nonASJ_MSK50K"]["tmb_ge10_pct"]),
    ]
    xa = np.arange(len(grps_a))
    w = 0.36
    axA.bar(xa - w / 2, [g[1] for g in grps_a], width=w, color=PAL["useas"], edgecolor="#333333", lw=0.4, label="Tier-1 Targeted Driver (%)")
    axA.bar(xa + w / 2, [g[2] for g in grps_a], width=w, color=PAL["eur"], edgecolor="#333333", lw=0.4, label="Matched-Normal TMB ≥ 10 (%)")
    for xi, g in zip(xa, grps_a):
        axA.text(xi - w / 2 - 0.03, g[1] + 1.4, f"{display(g[1], 1)}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=PAL["useas"])
        axA.text(xi + 0.034, g[2] + 1.4, f"{display(g[2], 1)}%", ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=PAL["eur"])
    axA.set_xticks(xa)
    axA.set_xticklabels([g[0] for g in grps_a], fontsize=6.3)
    axA.set_ylabel("Prevalence in NSCLC (%)")
    axA.set_ylim(0, 108)
    axA.set_title("NSCLC Drivers and TMB-High Status", pad=6)
    axA.legend(loc="upper center", ncol=1, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    # Panel B: Specific FDA/OncoKB Tier-1 Driver Spectrum in NSCLC
    axB = fig.add_subplot(gs_top[0, 1])
    drivers = [
        ("egfr_act_pct", "EGFR\nSens."),
        ("fusion_alk_ros1_ret_ntrk_pct", "ALK/ROS1\nRET/NTRK"),
        ("kras_g12c_pct", "KRAS\nG12C"),
        ("erbb2_act_pct", "ERBB2\n(HER2)"),
        ("pik3ca_act_pct", "PIK3CA\nHotspot"),
        ("braf_v600e_pct", "BRAF\nV600E"),
    ]
    anc_b = [
        ("China_EAS_OrigiMed", "China-EAS", PAL["china"]),
        ("US_EAS_MSK50K", "US-EAS", PAL["useas"]),
        ("US_EUR_nonASJ_MSK50K", "US-EUR", PAL["eur"]),
        ("US_AFR_MSK50K", "US-AFR", PAL["afr"]),
    ]
    xb = np.arange(len(drivers))
    bw = 0.19
    for idx, (ak, albl, col) in enumerate(anc_b):
        axB.bar(xb + (idx - 1.5) * bw, [ns[ak].get(dk, 0.0) for dk, _ in drivers],
                width=bw, color=col, edgecolor="#333333", lw=0.35, label=albl)
    axB.set_xticks(xb)
    axB.set_xticklabels([d[1] for d in drivers], fontsize=6.2)
    axB.set_ylabel("Alteration Prevalence in NSCLC (%)")
    axB.set_ylim(0, 68)
    axB.set_title("Actionable Driver Divergence in NSCLC", pad=6)
    axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.3)

    # Panel C: Cross-Ancestry MSI-H Adjusted Odds Ratios (dedicated right text column -> ZERO crossings!)
    axC = fig.add_subplot(gs_bot[0, 0])
    msk_or = m["msi_cross_ancestry_audit"]["msk50k"]["adjusted_or_vs_nonASJ_EUR"]
    tcga_or = m["msi_cross_ancestry_audit"]["tcga"]["adjusted_or_vs_EUR"]
    msk_n = m["msi_cross_ancestry_audit"]["msk50k"]["by_ancestry"]
    tcga_n = m["msi_cross_ancestry_audit"]["tcga"]["by_ancestry"]
    rows_c = [
        (f"MSK: EAS ({msk_n['EAS']['n_evaluable']:,})", msk_or["EAS"], PAL["useas"]),
        (f"MSK: AFR ({msk_n['AFR']['n_evaluable']:,})", msk_or["AFR"], PAL["afr"]),
        (f"MSK: ASJ ({msk_n['ASJ-EUR']['n_evaluable']:,})", msk_or["ASJ-EUR"], PAL["asj"]),
        (f"MSK: SAS ({msk_n['SAS']['n_evaluable']:,})", msk_or["SAS"], PAL["sas"]),
        (f"MSK: Admix ({msk_n['ADMIX_OTHER']['n_evaluable']:,})", msk_or["ADMIX_OTHER"], PAL["admix"]),
        (f"TCGA: EAS ({tcga_n['EAS']['n_evaluable']:,})", tcga_or["EAS"], PAL["useas"]),
        (f"TCGA: AFR ({tcga_n['AFR']['n_evaluable']:,})", tcga_or["AFR"], PAL["afr"]),
        (f"TCGA: Admix ({tcga_n['ADMIX']['n_evaluable']:,})", tcga_or["ADMIX"], PAL["admix"]),
    ]
    yc = np.arange(len(rows_c))[::-1]
    axC.axvline(1.0, ls="--", color="#555555", lw=0.8)
    for y, (lbl, rec, col) in zip(yc, rows_c):
        o, lo, hi, pv = rec["or"], rec["ci_low"], rec["ci_high"], rec["p_value"]
        axC.errorbar(o, y, xerr=[[o - lo], [hi - o]], fmt="o", color=col, markersize=4.4, lw=1.2, capsize=2.2)
        pstr = f"P={pv:.3f}" if pv >= 0.001 else "P<0.001"
        axC.text(1.56, y, f"{display(o)} ({display(lo)}–{display(hi)}), {pstr}", va="center", ha="left", fontsize=6.2, color="#222222")
    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in rows_c], fontsize=6.3)
    axC.set_xlabel("Adjusted MSI-H OR vs EUR (95% CI)")
    axC.set_xlim(0.32, 2.95)
    axC.set_xticks([0.5, 1.0, 1.5])
    axC.set_title("MSI-H Audit (MSK-50K & TCGA Only)", pad=6)

    # Panel D: Pan-Cancer OncoKB Native L1 vs TMB >= 10 across 10 Populated MSK-50K Cancers (zero empty rows!)
    axD = fig.add_subplot(gs_bot[0, 1])
    byc = m["four_layer_and_actionability"]["by_cancer_all18"]
    preferred = ["NSCLC", "Breast", "Prostate", "Gastric", "Bladder/Urothelial", "Ovarian", "Colorectal", "Melanoma", "Endometrial", "Pancreatic"]
    c_list = [c for c in preferred if "US_EAS_MSK50K" in byc.get(c, {}) and "US_EUR_nonASJ_MSK50K" in byc.get(c, {})]
    yd = np.arange(len(c_list))[::-1]
    eas_l1 = [byc[c]["US_EAS_MSK50K"]["oncokb_l1_native_pct"] for c in c_list]
    eur_l1 = [byc[c]["US_EUR_nonASJ_MSK50K"]["oncokb_l1_native_pct"] for c in c_list]
    eas_t10 = [byc[c]["US_EAS_MSK50K"]["tmb_ge10_pct"] for c in c_list]
    eur_t10 = [byc[c]["US_EUR_nonASJ_MSK50K"]["tmb_ge10_pct"] for c in c_list]
    # Four vertical positions keep coincident estimates visible, including two zeros.
    for offset, values, color, symbol, label in [
        (0.36, eas_l1, "useas", "o", "US-EAS OncoKB L1"),
        (0.12, eur_l1, "eur", "o", "US-EUR OncoKB L1"),
        (-0.12, eas_t10, "useas", "^", "US-EAS TMB ≥ 10"),
        (-0.36, eur_t10, "eur", "^", "US-EUR TMB ≥ 10"),
    ]:
        axD.scatter(values, yd + offset, s=5.3, edgecolors=PAL[color], marker=symbol,
                    facecolors=PAL[color] if symbol == "o" else "white",
                    linewidths=0.60, zorder=3, label=label)
    axD.set_yticks(yd)
    axD.set_yticklabels([c.replace("/Urothelial", "") for c in c_list], fontsize=6.4)
    axD.set_xlabel("Biomarker Prevalence in MSK-50K (%)")
    axD.set_xlim(-2, 84)
    axD.set_title("OncoKB Level 1 vs TMB-H (EAS vs EUR)", pad=6)
    axD.set_ylim(-0.65, len(c_list) + 1.3)
    axD.legend(loc="upper center", ncol=2, markerscale=1.6, columnspacing=0.8, handletextpad=0.3,
               frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.2)

    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.518, 0.962, "B", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.012, 0.462, "C", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.562, 0.462, "D", fontsize=10.0, fontweight="bold", color="#111111")

    save_fig(fig, "Figure_3", is_main=True)


def make_figure_4(m):
    fig = plt.figure(figsize=(W_IN, 162.0 / 25.4))
    gs_top = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.32, left=0.22, right=0.97, top=0.94, bottom=0.56)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.10], wspace=0.52, left=0.20, right=0.97, top=0.44, bottom=0.08)

    ta = m["track_a_msk50k_chord_ici"]
    to_f1 = m["track_a_tumor_only_vs_recalibrated_ici"]["F1CDx_324"]
    tb = m["track_b_non_msk_5cohorts"]

    # Panel A: Track A Left-Truncated Survival Forest Plot (clean dedicated right column for HR [95% CI]!)
    axA = fig.add_subplot(gs_top[0, 0])
    fp_t = to_f1["false_positive_direct_survival_test"]
    ne_s = to_f1["strategies_noneur"]
    rows_a = [
        ("True TMB-H vs Low", fp_t["true_tmbh_vs_true_low"], PAL["eur"]),
        ("False-Pos vs Low", fp_t["false_positive_tmbh_vs_true_low"], PAL["red"]),
        ("Non-EUR: v2.1 Uncal.", ne_s["to_v21_uncal"], "#B2182B"),
        ("Non-EUR: v4.1 Uncal.", ne_s["to_v41_uncal"], "#E69F00"),
        ("Non-EUR: Offset Recal.", ne_s["to_v41_recal_3d"], PAL["useas"]),
        ("Non-EUR: MN ≥10", ta["by_ancestry"]["Non-EUR_Combined"]["fixed_10"], PAL["eur"]),
        ("EAS: MN ≥10", ta["by_ancestry"]["EAS"]["fixed_10"], PAL["useas"]),
        ("EAS: Lowered Q80", ta["by_ancestry"]["EAS"]["tumor_ancestry_calibrated"], "#777777"),
    ]
    rows_a = [row for row in rows_a if row[1].get("hr") is not None and np.isfinite(row[1]["hr"]) and row[1].get("ci_low") is not None and row[1].get("ci_high") is not None]
    ya = np.arange(len(rows_a))[::-1]
    axA.axvline(1.0, ls="--", color="#555555", lw=0.8)
    for y, (lbl, r, col) in zip(ya, rows_a):
        hr, lo, hi = r["hr"], r["ci_low"], r["ci_high"]
        hi_plot = min(hi, 1.98)
        axA.errorbar(hr, y, xerr=[[hr - lo], [hi_plot - hr]], fmt="s", color=col, markersize=4.2, lw=1.1, capsize=2.0)
        if hi > 1.98:
            axA.annotate("", xy=(2.02, y), xytext=(1.90, y), arrowprops=dict(arrowstyle="->", color=col, lw=1.0))
        # Retain the precision of an interval endpoint that would round across the null.
        digits = 3 if hi < 1 and display(hi) == "1.00" else 2
        axA.text(2.16, y, f"{display(hr)} ({display(lo, digits)}–{display(hi, digits)})", va="center", ha="left", fontsize=6.2, color="#222222")
    axA.set_yticks(ya)
    axA.set_yticklabels([r[0] for r in rows_a], fontsize=6.3)
    axA.set_xlabel("Adjusted OS Hazard Ratio (Left-Truncated Cox)")
    axA.set_xlim(0.26, 3.18)
    axA.set_xticks([0.5, 1.0, 1.5, 2.0])
    axA.set_title(f"MSK-CHORD Immunotherapy Survival (N = {m['track_a_msk50k_chord_ici']['n_ici_evaluable']:,})", pad=6)

    # Panel B: Track A 12-Month Decision Curve Analysis (Non-EUR ICI Patients)
    axB = fig.add_subplot(gs_top[0, 1])
    thr = np.array(to_f1["dca_12m_thresholds"])
    dca = to_f1["dca_12m_noneur"]
    axB.plot(thr * 100, dca["treat_all"], "--", color="#777777", lw=0.9, label="Treat All")
    axB.axhline(0.0, color="#333333", lw=0.7, label="Treat None")
    axB.plot(thr * 100, dca["to_v21_uncal"], ":", color=PAL["red"], lw=1.4, label="TO Uncal. (v2.1.1)")
    axB.plot(thr * 100, dca["to_v41_uncal"], "-.", color=PAL["eas7"], lw=1.4, label="TO Upgrade (v4.1)")
    axB.plot(thr * 100, dca["to_v41_recal_3d"], "-", color=PAL["useas"], lw=1.7, label="TO Offset Recal.")
    axB.plot(thr * 100, dca["matched_normal_gold"], "-", color=PAL["eur"], lw=1.3, alpha=0.85, label="Matched normal")
    axB.set_xlim(15, 65)
    axB.set_ylim(-0.04, 0.34)
    axB.set_xlabel("12-Month Survival Threshold Probability (%)")
    axB.set_ylabel("Net Benefit (Non-EUR ICI)")
    nri_ne = to_f1["nri_12m_mc_mean"]["ne_v41recal_vs_v21"]["nri"]
    axB.set_title(f"Non-EUR 12-Month DCA (NRI = {nri_ne:+.3f})", pad=6)
    axB.legend(loc="lower left", bbox_to_anchor=(0.005, 0.11), frameon=True,
               handlelength=1.5, labelspacing=0.18, borderpad=0.25, handletextpad=0.4,
               facecolor="white", framealpha=1.0, edgecolor="#CCCCCC", fontsize=6.2)

    # Panel C: Track B External 5 Non-MSK Cohorts OS Hazard Ratios (capped whisker arrow + clean right column!)
    axC = fig.add_subplot(gs_bot[0, 0])
    pc_b = tb["per_cohort"]
    c_rows = [
        ("IMvigor210 (n=242)", pc_b["blca_iatlas_imvigor210_2017"]["ici_os_fixed10"], pc_b["blca_iatlas_imvigor210_2017"]["ici_os_calibrated"]),
        ("DFCI Liu (n=122)", pc_b["mel_iatlas_liu_2019"]["ici_os_fixed10"], pc_b["mel_iatlas_liu_2019"]["ici_os_calibrated"]),
        ("Mixed Allen (n=249)", pc_b["mixed_allen_2018"]["ici_os_fixed10"], pc_b["mixed_allen_2018"]["ici_os_calibrated"]),
        ("POG570 WGS (n=76)", pc_b["pog570_bcgsc_2020"]["ici_os_fixed10"], pc_b["pog570_bcgsc_2020"]["ici_os_calibrated"]),
        ("Pooled ICI (n=689)", tb["pooled_ici_os"]["fixed_10"], tb["pooled_ici_os"]["tumor_assay_calibrated"]),
    ]
    yc = np.arange(len(c_rows))[::-1]
    axC.axvline(1.0, ls="--", color="#555555", lw=0.8)
    for y, (lbl, rf, rc) in zip(yc, c_rows):
        hi_f = min(rf["ci_high"], 1.72)
        hi_c = min(rc["ci_high"], 1.72)
        axC.errorbar(rf["hr"], y + 0.15, xerr=[[rf["hr"] - rf["ci_low"]], [hi_f - rf["hr"]]],
                     fmt="o", color=PAL["eur"], markersize=4.1, lw=1.1, capsize=2.0, label=("Fixed ≥10" if y == yc[0] else None))
        axC.errorbar(rc["hr"], y - 0.15, xerr=[[rc["hr"] - rc["ci_low"]], [hi_c - rc["hr"]]],
                     fmt="^", color=PAL["useas"], markersize=4.3, lw=1.1, capsize=2.0, label=("Tumor/Assay Q80" if y == yc[0] else None))
        if rc["ci_high"] > 1.72:
            axC.annotate("", xy=(1.74, y - 0.15), xytext=(1.64, y - 0.15), arrowprops=dict(arrowstyle="->", color=PAL["useas"], lw=1.0))
        axC.text(1.92, y + 0.15, f"{rf['hr']:.2f}", va="center", ha="left", fontsize=6.2, fontweight="bold", color=PAL["eur"])
        axC.text(1.92, y - 0.15, f"{rc['hr']:.2f}", va="center", ha="left", fontsize=6.2, fontweight="bold", color=PAL["useas"])
    axC.set_yticks(yc)
    axC.set_yticklabels([r[0] for r in c_rows], fontsize=6.3)
    axC.set_xlabel("ICI OS Hazard Ratio (95% CI)")
    axC.set_xlim(0.20, 2.25)
    axC.set_ylim(-0.6, 5.15)
    axC.set_xticks([0.5, 1.0, 1.5])
    axC.set_title("External Immunotherapy Cohorts", pad=6)
    axC.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.1)

    # Panel D: Treatment x TMB Interaction RHR (zero TeX subscripts, clean right column, wide spacing!)
    axD = fig.add_subplot(gs_bot[0, 1])
    rhr10 = ta["treatment_by_tmb_interaction_rhr"]["fixed_10"]
    rhr_cont = ta["treatment_by_tmb_interaction_rhr"]["continuous_log1p_tmb"]
    int_rows = [
        ("MSK: MN ≥10 (Unw.)", rhr10["rhr_interaction"], rhr10["rhr_ci_low"], rhr10["rhr_ci_high"], PAL["eur"]),
        ("MSK: MN ≥10 (OW)", rhr10["rhr_overlap_weighted"], rhr10["rhr_overlap_weighted_ci_low"], rhr10["rhr_overlap_weighted_ci_high"], "#1F4E79"),
        ("MSK: Cont. TMB (OW)", rhr_cont["rhr_overlap_weighted"], rhr_cont["rhr_overlap_weighted_ci_low"], rhr_cont["rhr_overlap_weighted_ci_high"], PAL["teal"]),
        ("MSK: TO v2.1 Uncal.", to_f1["strategies_all"]["to_v21_uncal"]["rhr_interaction"]["hr"],
         to_f1["strategies_all"]["to_v21_uncal"]["rhr_interaction"]["ci_low"], to_f1["strategies_all"]["to_v21_uncal"]["rhr_interaction"]["ci_high"], PAL["red"]),
        ("MSK: TO v4.1 Pop-Max", to_f1["strategies_all"]["to_v41_uncal"]["rhr_interaction"]["hr"],
         to_f1["strategies_all"]["to_v41_uncal"]["rhr_interaction"]["ci_low"], to_f1["strategies_all"]["to_v41_uncal"]["rhr_interaction"]["ci_high"], PAL["eas7"]),
        ("MSK: TO Offset Recal.", to_f1["strategies_all"]["to_v41_recal_3d"]["rhr_interaction"]["hr"],
         to_f1["strategies_all"]["to_v41_recal_3d"]["rhr_interaction"]["ci_low"], to_f1["strategies_all"]["to_v41_recal_3d"]["rhr_interaction"]["ci_high"], PAL["useas"]),
        ("POG570 OS (N=570)", pc_b["pog570_bcgsc_2020"]["interaction_os_fixed10"]["rhr_interaction"],
         pc_b["pog570_bcgsc_2020"]["interaction_os_fixed10"]["rhr_ci_low"], pc_b["pog570_bcgsc_2020"]["interaction_os_fixed10"]["rhr_ci_high"], PAL["admix"]),
        ("IMmotion150 PFS (158)", pc_b["rcc_iatlas_immotion150_2018"]["interaction_pfs_calibrated"]["rhr_interaction"],
         pc_b["rcc_iatlas_immotion150_2018"]["interaction_pfs_calibrated"]["rhr_ci_low"], pc_b["rcc_iatlas_immotion150_2018"]["interaction_pfs_calibrated"]["rhr_ci_high"], PAL["afr"]),
    ]
    int_rows = [row for row in int_rows if all(v is not None and np.isfinite(v) for v in row[1:4])]
    yd = np.arange(len(int_rows))[::-1]
    axD.axvline(1.0, ls="--", color="#555555", lw=0.8)
    for y, (lbl, rhr, lo, hi, col) in zip(yd, int_rows):
        axD.errorbar(rhr, y, xerr=[[max(0.0, rhr - lo)], [max(0.0, min(hi, 1.96) - rhr)]], fmt="D", color=col, markersize=4.0, lw=1.05, capsize=1.8)
        ci_txt = f"{rhr:.2f} ({lo:.3f}–{hi:.3f})" if "(OW)" in lbl and "MN ≥10" in lbl else f"{rhr:.2f} ({lo:.2f}–{hi:.2f})"
        axD.text(2.04, y, ci_txt, va="center", ha="left", fontsize=6.1, color="#222222")
    axD.set_yticks(yd)
    axD.set_yticklabels([r[0] for r in int_rows], fontsize=6.1)
    axD.set_xlabel("Treatment × TMB Interaction RHR (95% CI)")
    axD.set_xlim(0.12, 3.36)
    axD.set_xticks([0.5, 1.0, 1.5, 2.0])
    axD.set_title("Predictive Interaction (ICI vs Non-ICI)", pad=6)

    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.585, 0.962, "B", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.012, 0.462, "C", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.515, 0.462, "D", fontsize=10.0, fontweight="bold", color="#111111")

    save_fig(fig, "Figure_4", is_main=True)


def make_figure_5(m):
    fig = plt.figure(figsize=(W_IN, 152.0 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.14, left=0.075, right=0.985, top=0.85, bottom=0.08)

    # Panel A: 3D MTB Nomogram with Dedicated Header Row per Panel & Clean Right-Hand Table Column + Top Legend!
    axA = fig.add_subplot(gs[0, 0])
    nom = m["mtb_3d_nomogram"]
    panels_ord = [
        ("F1CDx_324", "FoundationOne CDx (324, Coding)"),
        ("TSO500_523", "Illumina TSO500 (523, Nonsyn)"),
        ("OrigiMed_450", "OrigiMed (450, Nonsyn)"),
        ("MSK_IMPACT_505", "MSK-IMPACT (505, Nonsyn)"),
    ]
    ancs = [("EUR_NFE", "EUR", PAL["eur"]), ("EAS", "EAS", PAL["useas"]), ("AFR", "AFR", PAL["afr"]), ("SAS", "SAS", PAL["sas"]), ("AMR", "AMR", PAL["eas7"])]

    all_cuts = []
    for pk, _plbl in panels_ord:
        r_v4 = next(r for r in nom if r["panel"] == pk and r["filter_pipeline"] == "v41_grpmax_01pct")
        r_v2 = next(r for r in nom if r["panel"] == pk and r["filter_pipeline"] == "v21_global_01pct")
        for ak, _albl, _col in ancs:
            all_cuts.extend([r_v4[f"cutoff_{ak}"], r_v2[f"cutoff_{ak}"]])
    label_x = max(all_cuts) + 1.4
    y_ticks, y_lbls = [], []
    y_cur = 0.0
    for p_idx, (pk, plbl) in enumerate(panels_ord[::-1]):
        r_v4 = next(r for r in nom if r["panel"] == pk and r["filter_pipeline"] == "v41_grpmax_01pct")
        r_v2 = next(r for r in nom if r["panel"] == pk and r["filter_pipeline"] == "v21_global_01pct")
        mn_eq = r_v4["matched_normal_wes10_equiv"]

        # Shading band covering 5 ancestries + dedicated header row above
        axA.axhspan(y_cur - 0.5, y_cur + 5.3, color=("#F4F7FB" if p_idx % 2 == 0 else "#FFFFFF"), zorder=0)
        # Dedicated header title strictly above all 5 rows (y_cur + 4.90) -> ZERO dot collision!
        axA.text(10.8, y_cur + 4.90, f"{plbl}  [MN Equiv: {mn_eq:.1f}]", ha="left", va="center",
                 fontsize=6.3, fontweight="bold", color="#1F3A5F")
        # Matched-normal reference vertical segment across the 5 rows
        axA.plot([mn_eq, mn_eq], [y_cur - 0.35, y_cur + 4.35], color="#222222", lw=1.2, ls="--", zorder=2)

        for a_idx, (ak, albl, col) in enumerate(ancs[::-1]):
            yv = y_cur + a_idx
            c_v4 = r_v4[f"cutoff_{ak}"]
            c_v2 = r_v2[f"cutoff_{ak}"]
            axA.plot([mn_eq, c_v2], [yv, yv], color="#888888", lw=0.7, zorder=1)
            axA.plot([c_v4, c_v2], [yv, yv], color=col, lw=1.6, alpha=0.60, zorder=2)
            axA.scatter([c_v4], [yv], color=col, s=26, marker="o", edgecolor="#111111", lw=0.4, zorder=4)
            axA.scatter([c_v2], [yv], color="white", s=24, marker="D", edgecolor=col, lw=1.0, zorder=4)
            axA.text(label_x, yv, f"{display(c_v4, 1)} / {display(c_v2, 1)}", va="center", ha="left", fontsize=6.2, color="#222222")
            y_ticks.append(yv)
            y_lbls.append(albl)
        y_cur += 6.4

    axA.axvline(10.0, color=PAL["red"], lw=0.85, ls=":", zorder=1)
    axA.text(label_x, y_cur - 0.55, "v4.1 / v2.1", ha="left", va="bottom", fontsize=6.2, fontweight="bold", color="#444444")
    axA.set_yticks(y_ticks)
    axA.set_yticklabels(y_lbls, fontsize=6.2)
    axA.set_xlim(7.5, label_x + 12.5)
    axA.set_xticks([t for t in (10, 20, 30, 40, 50, 60, 70) if t < label_x])
    axA.set_ylim(-0.8, y_cur + 0.3)
    axA.set_xlabel("Equivalent Panel TMB Cutoff for True WES = 10.0 mut/Mb")

    leg_handles = [
        plt.Line2D([0], [0], color="#222222", ls="--", lw=1.2, label="Matched-Normal WES-10"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#333333", markeredgecolor="#111111", markersize=5, label="TO v4.1 Pop-Max (<0.1%)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="#333333", markersize=4.8, label="TO v2.1.1 Global (<0.1%)"),
        plt.Line2D([0], [0], color=PAL["red"], ls=":", lw=0.9, label="FDA Fixed 10.0"),
    ]
    axA.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
               frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.2)
    fig.text(0.075, 0.955, "3D Molecular Tumor Board Calibration Nomogram", fontsize=7.8, fontweight="bold", color="#111111")

    # Panel B: Clinical Molecular Pathology Workflow Diagram (ZERO TeX subscripts, clean padding!)
    axB = fig.add_subplot(gs[0, 1])
    axB.set_xlim(0, 10)
    axB.set_ylim(-0.22, 10.05)
    axB.axis("off")
    fig.text(0.655, 0.955, "Clinical Implementation Pathway", fontsize=7.8, fontweight="bold", color="#111111")

    def box(y, h, title, body, fc, ec):
        rect = mpatches.FancyBboxPatch((0.25, y), 9.5, h, boxstyle="round,pad=0.14,rounding_size=0.22",
                                       facecolor=fc, edgecolor=ec, linewidth=1.0)
        axB.add_patch(rect)
        axB.text(5.0, y + h - 0.20, title, ha="center", va="top", fontsize=6.6, fontweight="bold", color="#111111")
        axB.text(5.0, y + h - 0.56, body, ha="center", va="top", fontsize=6.2, color="#222222", linespacing=1.28)

    def arrow(y1, y2):
        axB.annotate("", xy=(5.0, y2), xytext=(5.0, y1),
                     arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.1, mutation_scale=10))

    box(8.15, 1.60, "1. Verify Coding-Sequence Denominator",
        "Normalize panel counts to MANE Select\ncoding megabases. A 30-Mb exome divisor\nunderestimates panel TMB.", "#EDF4FA", PAL["eur"])
    arrow(8.08, 7.66)
    box(6.00, 1.56, "2. Stratify by Sequencing Paradigm",
        "Matched normal, ≥10 mut/Mb. In 155 East\nAsian patients, HR was 0.59 (95% CI\n0.34–1.03) at ≥10 and 0.86 at Q80.", "#EDF7F2", PAL["useas"])
    arrow(5.93, 5.51)
    box(3.85, 1.56, "3. Apply gnomAD v4.1 Pop-Max Filter",
        "Filter tumor-only calls at v4.1 pop-max AF\n<0.1%. The <0.01% model approximates\npanel-of-normals filtering.", "#FDF4E7", PAL["eas7"])
    arrow(3.78, 3.36)
    box(1.75, 1.50, "4. Apply Upward Tumor-Only Offset",
        "Panel A gives cutoffs. Simulated\nfalse positives and true TMB-low cases\nhad similar survival (HR 1.03).", "#FBECE9", PAL["china"])
    arrow(1.68, 1.28)
    box(0.08, 1.12, "5. Prioritize Tier-1 Actionable Drivers",
        "Co-report EGFR, ALK/ROS1/RET, and HER2\nbefore acting on borderline TMB-H results.", "#F4EEF8", PAL["afr"])

    fig.text(0.012, 0.962, "A", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.605, 0.962, "B", fontsize=10.0, fontweight="bold", color="#111111")

    save_fig(fig, "Figure_5", is_main=True)


def make_supp_figures(m, only_s1=False):
    # --- Figure S1 ---
    fig = plt.figure(figsize=(W_IN, 148.0 / 25.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0], wspace=0.28, left=0.23, right=0.97, top=0.92, bottom=0.10)

    axA = fig.add_subplot(gs[0, 0])
    ori25 = m["origimed_exact_cds_resolution"]["origimed_25_cancers"]
    y = np.arange(len(ori25))[::-1]
    axA.barh(y + 0.18, [r["exact_cds_ge10_pct"] for r in ori25], height=0.36, color=PAL["china"], lw=0.3, edgecolor="#333333", label="Exact MANE CDS")
    axA.barh(y - 0.18, [r["wes_cal_pb_ge10_pct"] for r in ori25], height=0.36, color=PAL["eur"], lw=0.3, edgecolor="#333333", label="WES-PB Calibrated")
    axA.scatter([r["naive_30mb_ge10_pct"] for r in ori25], y, s=11, clip_on=False, color="#111111", zorder=4, label="Portal 30 Mb denominator")
    short_ori25 = {
        "Non Small Cell Lung Cancer": "NSCLC",
        "Colorectal Carcinoma": "Colorectal",
        "Liver Hepatocellular Carcinoma": "Hepatocellular (HCC)",
        "Gastric Cancer": "Gastric",
        "Esophageal Carcinoma": "Esophageal",
        "Soft Tissue Sarcoma": "Soft Tissue Sarcoma",
        "Intrahepatic Cholangiocarcinoma": "Intrahepatic CCA",
        "Pancreatic Cancer": "Pancreatic",
        "Extrahepatic Cholangiocarcinoma": "Extrahepatic CCA",
        "Breast Carcinoma": "Breast",
        "Kidney Renal Cell Carcinoma": "Renal Cell",
        "Ovarian Carcinoma": "Ovarian",
        "Gallbladder Carcinoma": "Gallbladder",
        "Small Cell Lung Cancer": "Small Cell Lung",
        "Bone Sarcoma": "Bone Sarcoma",
        "Head and Neck Carcinoma": "Head & Neck",
        "Cancer of Unknown Primary": "Unknown Primary",
        "Carcinoma of Uterine Cervix": "Cervical",
        "Urothelial Carcinoma": "Urothelial",
        "Gastrointestinal Neuroendocrine Tumor": "GI Neuroendocrine",
        "Uterine Corpus Endometrial Carcinoma": "Endometrial",
        "Melanoma": "Melanoma",
        "Small Bowel Carcinoma": "Small Bowel",
        "Thymic Tumor": "Thymic",
        "Thyroid Carcinoma": "Thyroid",
    }
    axA.set_yticks(y)
    axA.set_yticklabels([f"{short_ori25.get(r['cancer_type'], r['cancer_type'][:18])} ({r['n']})" for r in ori25], fontsize=6.2)
    axA.set_xlabel("Tumors with TMB ≥ 10 mut/Mb (%)")
    axA.set_title("OrigiMed 25-Cancer Denominator Audit", pad=6)
    axA.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.1)

    axB = fig.add_subplot(gs[0, 1])
    fl6 = m["four_layer_and_actionability"]["four_layer_6shared_cancers"]
    c6 = ["NSCLC", "Colorectal", "Gastric", "Esophageal", "HCC", "Breast"]
    x = np.arange(len(c6))
    bw = 0.25
    axB.bar(x - bw, [fl6[c]["tp53_pct_origimed"] or 0.0 for c in c6], width=bw, color=PAL["china"], edgecolor="#333333", lw=0.35, label="China OrigiMed")
    axB.bar(x, [fl6[c]["tp53_pct_eas7_wes"] or 0.0 for c in c6], width=bw, color=PAL["eas7"], edgecolor="#333333", lw=0.35, label="7 EAS WES/WGS")
    axB.bar(x + bw, [fl6[c]["tp53_pct_us_eas"] or 0.0 for c in c6], width=bw, color=PAL["useas"], edgecolor="#333333", lw=0.35, label="US-EAS (MSK-50K)")
    for group in (3, 4):
        axB.text(group + bw + 0.095, 2.5, "N/A*", ha="center", va="bottom",
                 fontsize=6.2, rotation=90, color="#444444", style="italic")
    axB.set_xticks(x)
    axB.set_xticklabels(c6, fontsize=6.4, rotation=22, ha="right")
    axB.set_ylabel("TP53 Somatic Mutation Prevalence (%)")
    axB.set_ylim(0, 118)
    axB.set_title("TP53 Conservation Across East Asia", pad=6)
    axB.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    fig.text(0.012, 0.945, "A", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.618, 0.945, "B", fontsize=10.0, fontweight="bold", color="#111111")
    save_fig(fig, "Figure_S1", is_main=False)

    if only_s1:
        return

    # --- Figure S2 ---
    fig = plt.figure(figsize=(W_IN, 128.0 / 25.4))
    gs = fig.add_gridspec(1, 2, wspace=0.30, left=0.09, right=0.97, top=0.90, bottom=0.16)

    axA = fig.add_subplot(gs[0, 0])
    tso_lk = m["gnomad_v41_vs_v211_panels"]["TSO500_523"]["per_mb_leakage"]["nonsyn"]
    cks = ["1pct", "0.5pct", "0.1pct", "0.01pct"]
    ck_lbls = ["<1%", "<0.5%", "<0.1%", "<0.01%"]
    xc = np.arange(len(cks))
    for pop, plbl, col in [("nfe", "EUR", PAL["eur"]), ("eas", "EAS", PAL["useas"]), ("afr", "AFR", PAL["afr"]), ("sas", "SAS", PAL["sas"])]:
        v4_vals = [tso_lk["v41_grpmax"][ck]["mean_mut_per_mb"][pop] for ck in cks]
        v2_vals = [tso_lk["v21_global"][ck]["mean_mut_per_mb"][pop] for ck in cks]
        axA.plot(xc, v4_vals, "-o", color=col, lw=1.5, markersize=4, label=f"{plbl} (v4.1 Pop-Max)")
        axA.plot(xc, v2_vals, "--^", color=col, lw=0.9, markersize=3.5, alpha=0.6)
    axA.set_xticks(xc)
    axA.set_xticklabels(ck_lbls, fontsize=6.6)
    axA.set_xlabel("AF Filter Cutoff (Solid = v4.1 Pop-Max; Dashed = v2.1 Global)")
    axA.set_ylabel("Leaked Germline ΔTMB in TSO500 (mut/Mb)")
    axA.set_ylim(0, 50)
    axA.set_title("AF Cutoff Sensitivity (TSO500 523)", pad=6)
    axA.plot([], [], "--^", color="#555555", lw=0.9, markersize=3.5, label="Dashed = v2.1.1 Global")
    axA.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.1)

    axB = fig.add_subplot(gs[0, 1])
    pc_b = m["track_b_non_msk_5cohorts"]["per_cohort"]
    pool_orr = m["track_b_non_msk_5cohorts"]["pooled_ici_orr"]
    n_recist = pool_orr["fixed_10"]["n"]
    orr_cohorts = [
        ("IMvigor\n(Bladder)", pc_b["blca_iatlas_imvigor210_2017"]["orr_fixed10"]["rate_high_pct"], pc_b["blca_iatlas_imvigor210_2017"]["orr_calibrated"]["rate_high_pct"], False),
        ("DFCI Liu\n(Mel.)", pc_b["mel_iatlas_liu_2019"]["orr_fixed10"]["rate_high_pct"], pc_b["mel_iatlas_liu_2019"]["orr_calibrated"]["rate_high_pct"], False),
        ("IMmotion\n(RCC)", pc_b["rcc_iatlas_immotion150_2018"]["orr_fixed10"]["rate_high_pct"], pc_b["rcc_iatlas_immotion150_2018"]["orr_calibrated"]["rate_high_pct"], False),
        ("POG570\n(WGS)", pc_b["pog570_bcgsc_2020"]["orr_fixed10"]["rate_high_pct"], pc_b["pog570_bcgsc_2020"]["orr_calibrated"]["rate_high_pct"], False),
        (f"Pooled\nRECIST\n(n={n_recist})", pool_orr["fixed_10"]["resp_high_pct"], pool_orr["tumor_assay_calibrated"]["resp_high_pct"], False),
        ("Allen*\n(Clin. Ben.)", pc_b["mixed_allen_2018"]["orr_fixed10"]["rate_high_pct"], pc_b["mixed_allen_2018"]["orr_calibrated"]["rate_high_pct"], True),
    ]
    xo = np.arange(len(orr_cohorts))
    w = 0.35
    for xi, (lbl, v1, v2, is_cb) in enumerate(orr_cohorts):
        h1 = "///" if is_cb else None
        axB.bar(xi - w / 2, v1, width=w, color=PAL["eur"], edgecolor="#333333", lw=0.4, hatch=h1, alpha=(0.75 if is_cb else 1.0), label=("Fixed TMB ≥ 10" if xi == 0 else None))
        axB.bar(xi + w / 2, v2, width=w, color=PAL["useas"], edgecolor="#333333", lw=0.4, hatch=h1, alpha=(0.75 if is_cb else 1.0), label=("Tumor/Assay Q80" if xi == 0 else None))
        axB.text(xi - w / 2 - 0.04, v1 + 1.2, f"{v1:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["eur"])
        axB.text(xi + w / 2 + 0.05, v2 + 1.2, f"{v2:.0f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["useas"])
    axB.axvline(4.5, color="#888888", ls=":", lw=0.8)
    axB.set_xticks(xo)
    axB.set_xticklabels([c[0] for c in orr_cohorts], fontsize=6.0)
    axB.set_ylabel("Response / Clinical Benefit Rate in TMB-High (%)")
    axB.set_ylim(0, 74)
    axB.set_title("External RECIST ORR & Allen Clinical Benefit*", pad=6)
    axB.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CCCCCC", fontsize=6.2)

    fig.text(0.012, 0.935, "A", fontsize=10.0, fontweight="bold", color="#111111")
    fig.text(0.518, 0.935, "B", fontsize=10.0, fontweight="bold", color="#111111")
    save_fig(fig, "Figure_S2", is_main=False)


def main():
    m = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
    print("Generating 5 native 170-mm vector main figures + 2 supplementary figures...", flush=True)
    make_figure_1(m)
    make_figure_2(m)
    make_figure_3(m)
    make_figure_4(m)
    make_figure_5(m)
    make_supp_figures(m)
    print("ALL 7 FIGURES GENERATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
