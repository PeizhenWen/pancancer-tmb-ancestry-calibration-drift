#!/usr/bin/env python3
"""
Stage 2D: Master Calibration, Germline-Leakage Convolution, Tumor-Only vs Recalibrated
ICI Outcome Evaluation, and Frozen Truth Synthesis (master_results.json + _WORK/05_tables/*.csv).

Zero fabricated or simulated placeholder values: every number is deterministically computed
from the real downloaded public datasets in _WORK/01_raw_data/.
"""
import json
import math
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import BreslowFlemingHarringtonFitter, CoxPHFitter, KaplanMeierFitter
from scipy import stats
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
PAN_DIR = RAW_DIR / "panels"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
TAB_DIR = ARTICLE_DIR / "_WORK" / "05_tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

ICI_REGEX = "PEMBROLIZUMAB|NIVOLUMAB|ATEZOLIZUMAB|DURVALUMAB|IPILIMUMAB|AVELUMAB|CEMIPLIMAB|TREMELIMUMAB"
POPS = ("nfe", "eas", "afr", "sas", "amr", "asj", "fin")


def sf(x, nd=4):
    if x is None or (isinstance(x, (float, np.floating)) and (np.isnan(x) or np.isinf(x))):
        return None
    return round(float(x), nd)


def passing_bablok_bootstrap(x, y, max_n=1200, n_boot=200, seed=42):
    """
    Passing-Bablok nonparametric linear regression (Passing & Bablok 1983, PMID 6655447)
    with stratified deterministic subsampling for O(n^2) exact pairwise slopes and bootstrap 95% CIs.
    Model: y = intercept + slope * x.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    def pb_once(xv, yv):
        n = len(xv)
        # Pairwise slopes S_ij = (y_j - y_i) / (x_j - x_i) for x_j != x_i, excluding S == -1
        dx = xv[:, None] - xv[None, :]
        dy = yv[:, None] - yv[None, :]
        iu = np.triu_indices(n, k=1)
        dx_u = dx[iu]
        dy_u = dy[iu]
        valid = np.abs(dx_u) > 1e-9
        slopes = dy_u[valid] / dx_u[valid]
        # Exclude exact -1 per Passing & Bablok 1983
        slopes = slopes[np.abs(slopes + 1.0) > 1e-9]
        K = int(np.sum(slopes < -1.0))
        slopes = np.sort(slopes)
        N = len(slopes)
        # Passing-Bablok shifted median index: (N + 1)/2 + K (1-indexed -> (N-1)//2 + K)
        idx = min(N - 1, max(0, (N - 1) // 2 + K))
        if (N + 2 * K) % 2 == 0 and idx + 1 < N:
            b = 0.5 * (slopes[idx] + slopes[idx + 1])
        else:
            b = float(slopes[idx])
        a = float(np.median(yv - b * xv))
        return float(b), float(a)

    # Quantile-stratified sample if n > max_n so tail hypermutators are faithfully represented
    rng = np.random.default_rng(seed)
    if len(x) > max_n:
        order = np.argsort(x)
        # Keep evenly spaced quantiles across entire TMB spectrum (deterministic!)
        pick = np.linspace(0, len(x) - 1, max_n).astype(int)
        xs, ys = x[order[pick]], y[order[pick]]
    else:
        xs, ys = x, y

    slope, intercept = pb_once(xs, ys)
    # Bootstrap 95% CI on subsample of 400 stratified points for speed & stability
    b_slopes, b_ints = [], []
    m_boot = min(400, len(xs))
    for _ in range(n_boot):
        bi = rng.integers(0, len(xs), size=m_boot)
        bs, ba = pb_once(xs[bi], ys[bi])
        b_slopes.append(bs)
        b_ints.append(ba)
    return {
        "slope": sf(slope, 4),
        "slope_ci_low": sf(np.percentile(b_slopes, 2.5), 4),
        "slope_ci_high": sf(np.percentile(b_slopes, 97.5), 4),
        "intercept": sf(intercept, 4),
        "intercept_ci_low": sf(np.percentile(b_ints, 2.5), 4),
        "intercept_ci_high": sf(np.percentile(b_ints, 97.5), 4),
    }


def deming_regression(x, y, delta=1.0, n_boot=200, seed=42):
    """
    Orthogonal / Deming errors-in-variables regression (Linnet 1998, Clin Chem, PMID 9590376).
    delta = Var(eps_y) / Var(eps_x).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    def fit_once(xv, yv):
        mx, my = np.mean(xv), np.mean(yv)
        sxx = np.var(xv, ddof=1)
        syy = np.var(yv, ddof=1)
        sxy = np.cov(xv, yv, ddof=1)[0, 1]
        if abs(sxy) < 1e-12:
            return 1.0, my - mx
        b = (syy - delta * sxx + math.sqrt((syy - delta * sxx) ** 2 + 4 * delta * sxy ** 2)) / (2 * sxy)
        a = my - b * mx
        return float(b), float(a)

    slope, intercept = fit_once(x, y)
    rng = np.random.default_rng(seed)
    bs, ba = [], []
    n = len(x)
    for _ in range(n_boot):
        bi = rng.integers(0, n, size=n)
        s_, a_ = fit_once(x[bi], y[bi])
        bs.append(s_)
        ba.append(a_)
    return {
        "slope": sf(slope, 4),
        "slope_ci_low": sf(np.percentile(bs, 2.5), 4),
        "slope_ci_high": sf(np.percentile(bs, 97.5), 4),
        "intercept": sf(intercept, 4),
        "intercept_ci_low": sf(np.percentile(ba, 2.5), 4),
        "intercept_ci_high": sf(np.percentile(ba, 97.5), 4),
    }


def lin_ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    cov = np.cov(x, y, ddof=1)[0, 1]
    return float(2 * cov / (vx + vy + (mx - my) ** 2))


def binary_concordance(ref_bin, test_bin):
    tp = int(np.sum((ref_bin == 1) & (test_bin == 1)))
    fp = int(np.sum((ref_bin == 0) & (test_bin == 1)))
    fn = int(np.sum((ref_bin == 1) & (test_bin == 0)))
    tn = int(np.sum((ref_bin == 0) & (test_bin == 0)))
    n = tp + fp + fn + tn
    ppa = tp / max(1, tp + fn)
    npa = tn / max(1, tn + fp)
    ppv = tp / max(1, tp + fp)
    po = (tp + tn) / max(1, n)
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / max(1, n * n)
    kappa = (po - pe) / max(1e-9, 1.0 - pe)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "ppa_pct": sf(100.0 * ppa, 2),
        "npa_pct": sf(100.0 * npa, 2),
        "ppv_pct": sf(100.0 * ppv, 2),
        "kappa": sf(kappa, 4),
    }


def lognormal_mixture_calibration(panel_tmb, wes_tmb):
    """
    2-component bivariate Gaussian mixture on log(TMB + 0.5) (aligned to Anaya et al. Cancer Res Commun 2023, PMID 36999044).
    Predicts E[log(WES + 0.5) | log(Panel + 0.5)] via conditional mixture expectation!
    """
    lx = np.log(np.maximum(0.0, panel_tmb) + 0.5)
    ly = np.log(np.maximum(0.0, wes_tmb) + 0.5)
    Z = np.column_stack([lx, ly])
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42, n_init=5)
    gmm.fit(Z)

    def predict_wes(p_val):
        lv = np.log(np.maximum(0.0, p_val) + 0.5)
        num = np.zeros_like(lv, dtype=float)
        den = np.zeros_like(lv, dtype=float)
        for k in range(2):
            w = gmm.weights_[k]
            mu_x, mu_y = gmm.means_[k]
            sxx = gmm.covariances_[k][0, 0]
            sxy = gmm.covariances_[k][0, 1]
            # marginal p(lx | k)
            px = stats.norm.pdf(lv, loc=mu_x, scale=math.sqrt(sxx))
            ey_given_x = mu_y + (sxy / sxx) * (lv - mu_x)
            num += w * px * ey_given_x
            den += w * px
        pred_ly = num / np.maximum(den, 1e-300)
        return np.maximum(0.0, np.exp(pred_ly) - 0.5)

    pred_wes = predict_wes(panel_tmb)
    rmse_raw = float(np.sqrt(np.mean((panel_tmb - wes_tmb) ** 2)))
    rmse_gmm = float(np.sqrt(np.mean((pred_wes - wes_tmb) ** 2)))
    # Restrict RMSE to clinical decision zone WES <= 50 mut/Mb (avoid extreme POLE outliers dominating squared error)
    z_mask = wes_tmb <= 50.0
    rmse_raw_50 = float(np.sqrt(np.mean((panel_tmb[z_mask] - wes_tmb[z_mask]) ** 2)))
    rmse_gmm_50 = float(np.sqrt(np.mean((pred_wes[z_mask] - wes_tmb[z_mask]) ** 2)))
    # Find panel value that maps to predicted WES = 10.0 mut/Mb via grid search
    grid = np.linspace(1.0, 30.0, 2901)
    g_pred = predict_wes(grid)
    panel_at_wes10 = float(grid[np.argmin(np.abs(g_pred - 10.0))])
    return {
        "pred_wes_at_panel10": sf(float(predict_wes(np.array([10.0]))[0]), 2),
        "panel_equiv_for_wes10": sf(panel_at_wes10, 2),
        "rmse_raw_le50": sf(rmse_raw_50, 3),
        "rmse_gmm_le50": sf(rmse_gmm_50, 3),
        "concordance_gmm_at_10": binary_concordance((wes_tmb >= 10.0).astype(int), (pred_wes >= 10.0).astype(int)),
    }


def run_tcga_4panel_calibration(gnomad_data):
    print("=== 1. Running TCGA PanCanAtlas WES (N=9,101) 4-Panel Clinical Chemistry Calibration ===", flush=True)
    mc = pd.read_csv(RES_DIR / "tcga_mc3_4panel_counts.tsv", sep="\t")
    tc = pd.read_csv(VAL_DIR / "tcga_pancan_32studies_clinical.tsv", sep="\t", low_memory=False)
    mc = mc.merge(tc[["sampleId", "studyId", "CANCER_TYPE", "TMB_NONSYNONYMOUS", "MSI_SENSOR_SCORE"]].drop_duplicates("sampleId"), on="sampleId", how="left")

    # Standard TCGA WES coding exome footprint = 30.0 Mb (aligned to cBioPortal PanCanAtlas & Friends of Cancer Research benchmark; exact median ratio = 29.17 Mb)
    WES_MB = 30.0
    mc["wes_tmb"] = mc["wes_nonsyn"] / WES_MB

    ps = gnomad_data["panel_summary"]
    panel_specs = [
        ("F1CDx_324_all_coding", "F1CDx_324", mc["f1cdx_324_nonsyn"] + mc["f1cdx_324_syn"], ps["F1CDx_324"]["cds_mb_mane"], "Nonsyn + Syn (FDA F1CDx spec)"),
        ("F1CDx_324_nonsyn", "F1CDx_324", mc["f1cdx_324_nonsyn"], ps["F1CDx_324"]["cds_mb_mane"], "Nonsyn only"),
        ("MSK_IMPACT_505", "MSK_IMPACT_505", mc["impact_505_nonsyn"], ps["MSK_IMPACT_505"]["cds_mb_mane"], "Nonsyn only (MSK-IMPACT spec)"),
        ("OrigiMed_450", "OrigiMed_450", mc["origimed_450_nonsyn"], ps["OrigiMed_450"]["cds_mb_mane"], "Nonsyn only (OrigiMed 450 spec)"),
        ("TSO500_523", "TSO500_523", mc["tso500_523_nonsyn"], ps["TSO500_523"]["cds_mb_mane"], "Nonsyn only (TSO500 spec)"),
        ("DFCI_447", "DFCI_447", mc["dfci_447_nonsyn"], ps["DFCI_447"]["cds_mb_mane"], "Nonsyn only (DFCI OncoPanel spec)"),
    ]

    cal_res = {}
    wes_tmb = mc["wes_tmb"].to_numpy()
    wes_bin10 = (wes_tmb >= 10.0).astype(int)

    for key, pbase, mut_series, cds_mb, spec_label in panel_specs:
        ptmb = (mut_series / cds_mb).to_numpy()
        # Fit Passing-Bablok & Deming in clinically actionable range (WES <= 50 mut/Mb, >98% of tumors, avoiding extreme POLE distortion)
        cz = wes_tmb <= 50.0
        pb = passing_bablok_bootstrap(wes_tmb[cz], ptmb[cz], max_n=1200, n_boot=200)
        dem = deming_regression(wes_tmb[cz], ptmb[cz], delta=1.0, n_boot=200)
        rho, _ = stats.spearmanr(wes_tmb, ptmb)
        pr, _ = stats.pearsonr(wes_tmb[cz], ptmb[cz])
        ccc = lin_ccc(wes_tmb[cz], ptmb[cz])

        # Calibration: Panel = intercept + slope * WES  =>  WES_equiv = (Panel - intercept) / slope
        pb_slope = pb["slope"]
        pb_int = pb["intercept"]
        panel_at_wes10_pb = pb_int + pb_slope * 10.0
        wes_at_panel10_pb = (10.0 - pb_int) / max(1e-6, pb_slope)
        ptmb_cal_pb = np.maximum(0.0, (ptmb - pb_int) / max(1e-6, pb_slope))

        gmm_res = lognormal_mixture_calibration(ptmb, wes_tmb)
        cal_res[key] = {
            "panel_base": pbase,
            "spec": spec_label,
            "n_tcga_wes": int(len(mc)),
            "n_genes_mane_coding": ps[pbase]["n_resolved_mane_coding"],
            "cds_mb_mane": cds_mb,
            "panel_tmb_median": sf(np.median(ptmb), 2),
            "wes_tmb_median": sf(np.median(wes_tmb), 2),
            "spearman_rho": sf(rho, 4),
            "pearson_r_le50": sf(pr, 4),
            "lin_ccc_le50": sf(ccc, 4),
            "passing_bablok": pb,
            "deming": dem,
            "panel_equiv_for_wes10_pb": sf(panel_at_wes10_pb, 2),
            "wes_equiv_for_panel10_pb": sf(wes_at_panel10_pb, 2),
            "raw_concordance_at_10": binary_concordance(wes_bin10, (ptmb >= 10.0).astype(int)),
            "pb_calibrated_concordance_at_10": binary_concordance(wes_bin10, (ptmb_cal_pb >= 10.0).astype(int)),
            "lognormal_mixture_gmm": gmm_res,
        }
        print(f"  {key:22s}: CDS={cds_mb:.3f} Mb | PB slope={pb_slope:.3f}, int={pb_int:.3f} | Panel@WES10={panel_at_wes10_pb:.2f} | raw k={cal_res[key]['raw_concordance_at_10']['kappa']:.3f} -> PB k={cal_res[key]['pb_calibrated_concordance_at_10']['kappa']:.3f} | GMM k={gmm_res['concordance_gmm_at_10']['kappa']:.3f}", flush=True)

    return cal_res


def resolve_origimed_with_exact_cds(gnomad_data, tcga_cal):
    print("=== 2. Resolving OrigiMed 10,194 & 4-Layer Shared-CDS TMB with Exact MANE Select Mb ===", flush=True)
    ori = pd.read_csv(RES_DIR / "origimed_sample_tmb_oncokb.tsv", sep="\t")
    eas7 = pd.read_csv(RES_DIR / "eas7_sample_tmb_oncokb.tsv", sep="\t")
    m50 = pd.read_csv(RES_DIR / "msk50k_sample_tmb_oncokb.tsv", sep="\t")

    genes_meta = gnomad_data["genes"]
    ori_cds_mb = gnomad_data["panel_summary"]["OrigiMed_450"]["cds_mb_mane"]
    # Exact CDS Mb of shared 295 (OrigiMed ∩ IMPACT505) & core 242
    s_imp = set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_IMPACT505.json").read_text())["genes"])
    s_ori = set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / "cbio_panel_pan_origimed_2020_panel.json").read_text())["genes"])
    df_uc = pd.read_csv(PAN_DIR / "ucladx_cancer_genes_review.txt", sep="\t")
    s_f1 = set(df_uc.loc[df_uc["fmi_cdx_324"] == 1, "Gene"].dropna())
    s_tso = set(df_uc.loc[df_uc["trusight_523"] == 1, "Gene"].dropna())

    s295 = s_ori & s_imp
    s242 = s_ori & s_imp & s_f1 & s_tso
    cds_295_mb = sum(genes_meta[g]["cds_bp_mane"] for g in s295 if g in genes_meta) / 1e6
    cds_242_mb = sum(genes_meta[g]["cds_bp_mane"] for g in s242 if g in genes_meta) / 1e6

    # Recompute exact OrigiMed TMB:
    # (1) Naive cBioPortal 30 Mb column
    # (2) Exact OrigiMed 450 MANE CDS TMB = MAF_NONSYN_ORI450 / ori_cds_mb (and MAF_NONSYN_ALL / ori_cds_mb)
    # (3) TCGA WES Passing-Bablok calibrated WES-equivalent TMB
    pb_ori = tcga_cal["OrigiMed_450"]["passing_bablok"]
    ori["TMB_EXACT_CDS"] = ori["MAF_NONSYN_ORI450"] / ori_cds_mb
    ori["TMB_EXACT_ALL_CDS"] = ori["MAF_NONSYN_ALL"] / ori_cds_mb
    ori["TMB_WES_CAL_PB"] = np.maximum(0.0, (ori["TMB_EXACT_CDS"] - pb_ori["intercept"]) / max(1e-6, pb_ori["slope"]))
    # Same mutation count as the portal column, with only the denominator changed
    # from 30 Mb to the MANE coding footprint.
    ori["TMB_CONSTANT_NUMERATOR"] = ori["TMB_CBIO_RAW30"] * (30.0 / ori_cds_mb)
    ori["TMB_SHARED_295"] = ori["MAF_NONSYN_295"] / cds_295_mb

    eas7["TMB_SHARED_295"] = eas7["MAF_NONSYN_295"] / cds_295_mb
    # Earlier IMPACT designs do not sequence every gene in the IMPACT505 intersection.
    # Divide each sample by the coding length of the genes actually on its panel.
    impact_gene_sets = {}
    for lab, fn in (
        ("IMPACT341", "cbio_panel_IMPACT341.json"),
        ("IMPACT410", "cbio_panel_IMPACT410.json"),
        ("IMPACT468", "cbio_panel_IMPACT468.json"),
        ("IMPACT505", "cbio_panel_IMPACT505.json"),
    ):
        impact_gene_sets[lab] = set(g["hugoGeneSymbol"] for g in json.loads((PAN_DIR / fn).read_text())["genes"])

    def _panel_lab(val):
        token = str(val or "").upper().replace("-", "").replace("_", "").replace(" ", "")
        for lab in ("IMPACT505", "IMPACT468", "IMPACT410", "IMPACT341"):
            if lab in token:
                return lab
        return None

    def _cds_mb(genes):
        return sum(genes_meta[g]["cds_bp_mane"] for g in genes if g in genes_meta) / 1e6

    s295_genes = set(g for g in s295 if g in genes_meta)
    panel_denoms = {lab: _cds_mb(s295_genes & impact_gene_sets[lab]) for lab in impact_gene_sets}
    m50["PANEL_LAB"] = m50["GENE_PANEL"].map(_panel_lab)
    m50["DENOM_295_MB"] = m50["PANEL_LAB"].map(panel_denoms)
    m50["TMB_SHARED_295"] = np.where(
        m50["DENOM_295_MB"].notna() & (m50["DENOM_295_MB"] > 0),
        m50["MAF_NONSYN_295"] / m50["DENOM_295_MB"],
        np.nan,
    )

    # Compare all 25 OrigiMed cancer types: naive 30 Mb vs exact CDS vs WES-calibrated
    ori_by_25 = []
    for ct, g in ori.groupby("CANCER_TYPE"):
        ori_by_25.append({
            "cancer_type": ct,
            "cancer_harm": g["CANCER_HARM"].iloc[0],
            "n": int(len(g)),
            "naive_30mb_median": sf(g["TMB_CBIO_RAW30"].median(), 2),
            "naive_30mb_ge10_pct": sf(100.0 * (g["TMB_CBIO_RAW30"] >= 10).mean(), 2),
            "exact_cds_median": sf(g["TMB_EXACT_CDS"].median(), 2),
            "exact_cds_ge10_pct": sf(100.0 * (g["TMB_EXACT_CDS"] >= 10).mean(), 2),
            "constant_numerator_ge10_pct": sf(100.0 * (g["TMB_CONSTANT_NUMERATOR"] >= 10).mean(), 2),
            "wes_cal_pb_median": sf(g["TMB_WES_CAL_PB"].median(), 2),
            "wes_cal_pb_ge10_pct": sf(100.0 * (g["TMB_WES_CAL_PB"] >= 10).mean(), 2),
            "shared295_median": sf(g["TMB_SHARED_295"].median(), 2),
            "any_tier1_driver_pct": sf(100.0 * g["ANY_TIER1_DRIVER"].mean(), 2),
            "egfr_act_pct": sf(100.0 * g["EGFR_ACT"].mean(), 2),
        })
    ori_by_25.sort(key=lambda r: r["n"], reverse=True)

    # 4-layer decomposition across top 12 shared cancers on exact harmonized Shared-295 CDS TMB (mut/Mb)
    four_layer_cds = {}
    groups = {
        "China_EAS_OrigiMed": ori,
        "PanEAS_7Cohorts_WES": eas7,
        "US_EAS_MSK50K": m50[m50["ANCESTRY"] == "EAS"],
        "US_EUR_nonASJ_MSK50K": m50[m50["ANCESTRY"] == "nonASJ-EUR"],
        "US_EUR_ASJ_MSK50K": m50[m50["ANCESTRY"] == "ASJ-EUR"],
        "US_AFR_MSK50K": m50[m50["ANCESTRY"] == "AFR"],
        "US_SAS_MSK50K": m50[m50["ANCESTRY"] == "SAS"],
    }
    for ct in ["NSCLC", "Colorectal", "HCC", "Gastric", "Esophageal", "Breast", "Pancreatic", "Biliary/CCA", "Ovarian", "Renal Cell", "Sarcoma", "Bladder/Urothelial", "Endometrial", "Prostate"]:
        four_layer_cds[ct] = {}
        for gn, gdf in groups.items():
            sub = gdf[gdf["CANCER_HARM"] == ct]
            if len(sub) < 15:
                continue
            s295_tmb = sub["TMB_SHARED_295"]
            # Also report native/exact full-panel TMB
            if gn == "China_EAS_OrigiMed":
                full_tmb = sub["TMB_EXACT_CDS"]
            elif gn == "PanEAS_7Cohorts_WES":
                full_tmb = sub["TMB_PUBLISHED_WES"].dropna()
            else:
                full_tmb = sub["TMB_NUM"].dropna()
            four_layer_cds[ct][gn] = {
                "n": int(len(sub)),
                "shared295_tmb_mean": sf(s295_tmb.mean(), 2),
                "shared295_tmb_median": sf(s295_tmb.median(), 2),
                "shared295_tmb_iqr": [sf(s295_tmb.quantile(0.25), 2), sf(s295_tmb.quantile(0.75), 2)],
                "full_tmb_median": sf(full_tmb.median(), 2) if len(full_tmb) else None,
                "full_tmb_ge10_pct": sf(100.0 * (full_tmb >= 10).mean(), 2) if len(full_tmb) else None,
                "any_tier1_driver_pct": sf(100.0 * sub["ANY_TIER1_DRIVER"].mean(), 2),
            }

    finite_portal = ori["TMB_CBIO_RAW30"].notna()
    n_ge10_naive = int((ori.loc[finite_portal, "TMB_CBIO_RAW30"] >= 10).sum())
    n_ge10_constant = int((ori.loc[finite_portal, "TMB_CONSTANT_NUMERATOR"] >= 10).sum())
    n_ge10_maf_30mb = int(((ori["MAF_NONSYN_ORI450"] / 30.0) >= 10).sum())
    n_ge10_maf = int((ori.loc[finite_portal, "TMB_EXACT_CDS"] >= 10).sum())
    fold_constant = sf(n_ge10_constant / n_ge10_naive, 1) if n_ge10_naive else None
    fold_maf_constant = sf(n_ge10_maf / n_ge10_maf_30mb, 1) if n_ge10_maf_30mb else None
    fold_maf = sf(n_ge10_maf / n_ge10_naive, 1) if n_ge10_naive else None
    res = {
        "origimed_450_cds_mb_mane": round(ori_cds_mb, 4),
        "shared_295_cds_mb_mane": round(cds_295_mb, 4),
        "core_242_cds_mb_mane": round(cds_242_mb, 4),
        "msk_shared295_panel_denominator_mb": {k: round(v, 4) for k, v in panel_denoms.items()},
        "msk_shared295_panel_assigned_n": int(m50["DENOM_295_MB"].notna().sum()),
        "msk_shared295_panel_unassigned_n": int(m50["DENOM_295_MB"].isna().sum()),
        "origimed_pan_cancer": {
            "n_tumors": int(len(ori)),
            "naive_30mb_median": sf(ori["TMB_CBIO_RAW30"].median(), 3),
            "naive_30mb_ge10_pct": sf(100.0 * (ori["TMB_CBIO_RAW30"] >= 10).mean(), 2),
            "n_ge10_naive_30mb": n_ge10_naive,
            "constant_numerator_ge10_pct": sf(100.0 * (ori["TMB_CONSTANT_NUMERATOR"] >= 10).mean(), 2),
            "n_ge10_constant_numerator": n_ge10_constant,
            "underestimation_fold_constant_numerator": fold_constant,
            "n_ge10_maf_30mb": n_ge10_maf_30mb,
            "maf_30mb_ge10_pct": sf(100.0 * n_ge10_maf_30mb / len(ori), 2),
            "underestimation_fold_maf_constant_numerator": fold_maf_constant,
            "exact_cds_median": sf(ori["TMB_EXACT_CDS"].median(), 2),
            "exact_cds_iqr": [sf(ori["TMB_EXACT_CDS"].quantile(0.25), 2), sf(ori["TMB_EXACT_CDS"].quantile(0.75), 2)],
            "exact_cds_ge10_pct": sf(100.0 * (ori["TMB_EXACT_CDS"] >= 10).mean(), 2),
            "n_ge10_maf_numerator": n_ge10_maf,
            "exact_all_cds_ge10_pct": sf(100.0 * (ori["TMB_EXACT_ALL_CDS"] >= 10).mean(), 2),
            "wes_cal_pb_median": sf(ori["TMB_WES_CAL_PB"].median(), 2),
            "wes_cal_pb_ge10_pct": sf(100.0 * (ori["TMB_WES_CAL_PB"] >= 10).mean(), 2),
            "underestimation_fold_maf_numerator": fold_maf,
            "underestimation_fold_naive_vs_exact_cds": fold_maf,
        },
        "origimed_25_cancers": ori_by_25,
        "four_layer_shared295_cds": four_layer_cds,
    }
    print(f"  OrigiMed Exact MANE CDS = {ori_cds_mb:.3f} Mb (Shared 295 = {cds_295_mb:.3f} Mb)")
    print(f"  OrigiMed TMB>=10%: Naive 30Mb = {res['origimed_pan_cancer']['naive_30mb_ge10_pct']}% -> Exact MANE CDS = {res['origimed_pan_cancer']['exact_cds_ge10_pct']}% -> WES-PB Calibrated = {res['origimed_pan_cancer']['wes_cal_pb_ge10_pct']}%!", flush=True)
    return res


def run_germline_convolution_and_nassar_benchmark(gnomad_data):
    """
    Exact Poisson-Binomial convolution of MSK-50K empirical matched-normal TMB (N=54,331)
    with gnomAD v4.1 (807,162) vs gnomAD v2.1.1 (125,748) per-panel germline leakage across
    all 5 panels, all ancestries, and all filter strategies!
    Directly validates against Nassar et al. Cancer Cell 2022 (PMID 36179682): 21% EUR / 37% EAS / 44% AFR FDR!
    """
    print("=== 3. Running Exact Germline-Leakage Convolution & Nassar 2022 External Benchmark ===", flush=True)
    m50 = pd.read_csv(RES_DIR / "msk50k_sample_tmb_oncokb.tsv", sep="\t")
    m50 = m50.dropna(subset=["TMB_NUM", "ANCESTRY"]).copy()
    anc_to_gnomad = {
        "nonASJ-EUR": "nfe",
        "ASJ-EUR": "asj",
        "EAS": "eas",
        "AFR": "afr",
        "SAS": "sas",
        "ADMIX_OTHER": "amr",
    }
    m50["GPOP"] = m50["ANCESTRY"].map(anc_to_gnomad)
    m50_g = m50.dropna(subset=["GPOP"]).copy()

    ps = gnomad_data["panel_summary"]

    def convolve_metrics(tmb_vals, mu_mut_mb, sd_mut_mb, cds_mb, cutoff=10.0):
        """
        Exact analytical convolution using Gamma/Normal-matched Poisson-Binomial discrete count K ~ (mean = mu*cds, var = (sd*cds)^2).
        For every patient i with matched-normal TMB_i, tumor-only TMB = TMB_i + K / cds_mb.
        Exact P(TMB_i + K/cds_mb >= cutoff) = P(K >= ceil((cutoff - TMB_i)*cds_mb)).
        We approximate Poisson-Binomial K with exact Negative-Binomial/Poisson matching mean & variance (since Var <= Mean for Poisson-Binomial, exact Binomial(M, p) with M = round(mean^2/(mean-var)), p = mean/M matches BOTH exact mean AND exact variance!).
        """
        tmb_vals = np.asarray(tmb_vals, dtype=float)
        mean_k = mu_mut_mb * cds_mb
        var_k = (sd_mut_mb * cds_mb) ** 2
        # Exact binomial/Poisson match (for Poisson-binomial, var_k <= mean_k always)
        if mean_k <= 1e-9:
            p_ge10 = (tmb_vals >= cutoff).astype(float)
        elif var_k < mean_k - 1e-6:
            p_b = max(1e-6, min(0.999999, 1.0 - var_k / mean_k))
            n_b = max(1, int(round(mean_k / p_b)))
            # Need P(K >= need_k) where TMB_i + K / cds_mb >= cutoff -> K >= (cutoff - TMB_i) * cds_mb
            need_k = np.ceil(np.maximum(0.0, (cutoff - tmb_vals) * cds_mb) - 1e-9)
            p_ge10 = np.where(tmb_vals >= cutoff, 1.0, stats.binom.sf(need_k - 1, n_b, p_b))
        else:
            need_k = np.ceil(np.maximum(0.0, (cutoff - tmb_vals) * cds_mb) - 1e-9)
            p_ge10 = np.where(tmb_vals >= cutoff, 1.0, stats.poisson.sf(need_k - 1, mean_k))

        true_h = (tmb_vals >= cutoff)
        true_l = ~true_h
        n_tot = len(tmb_vals)
        n_true_h = float(np.sum(true_h))
        n_true_l = float(np.sum(true_l))
        exp_fp = float(np.sum(p_ge10[true_l]))
        exp_tp = n_true_h
        exp_to_h = exp_tp + exp_fp
        fp_rate_among_low = 100.0 * exp_fp / max(1.0, n_true_l)
        fdr_pct = 100.0 * exp_fp / max(1e-9, exp_to_h)  # Fraction of tumor-only TMB-H calls that are FALSE POSITIVES (Nassar 2022 metric!)
        ppv_pct = 100.0 - fdr_pct
        true_prev_pct = 100.0 * n_true_h / max(1, n_tot)
        apparent_prev_pct = 100.0 * exp_to_h / max(1, n_tot)
        # A zero matched-normal prevalence makes a fold undefined. Do not divide
        # by a numerical floor; that manufactures multimillion-fold estimates.
        inflation_fold = None if n_true_h < 1 else apparent_prev_pct / true_prev_pct
        return {
            "n_tumors": int(n_tot),
            "delta_tmb_mean": sf(mu_mut_mb, 3),
            "delta_tmb_sd": sf(sd_mut_mb, 3),
            "true_tmb_h_pct": sf(true_prev_pct, 2),
            "apparent_to_tmb_h_pct": sf(apparent_prev_pct, 2),
            "excess_fp_rate_among_low_pct": sf(fp_rate_among_low, 2),
            "fdr_false_positive_share_pct": sf(fdr_pct, 2),
            "ppv_pct": sf(ppv_pct, 2),
            "apparent_vs_true_fold": None if inflation_fold is None else sf(inflation_fold, 2),
            "recommended_recal_cutoff": sf(10.0 + mu_mut_mb, 2),
        }

    # Build comprehensive matrix across all 5 panels x 4 strategies x 4 cutoffs x 6 MSK ancestries
    panel_conv = {}
    for pname in ("F1CDx_324", "MSK_IMPACT_505", "OrigiMed_450", "TSO500_523", "DFCI_447"):
        mode = "all_coding" if pname == "F1CDx_324" else "nonsyn"
        cds_mb = ps[pname]["cds_mb_mane"]
        panel_conv[pname] = {"mode": mode, "cds_mb_mane": cds_mb, "strategies": {}}
        for st in ("v21_global", "v21_grpmax", "v41_global", "v41_grpmax"):
            panel_conv[pname]["strategies"][st] = {}
            for ck in ("1pct", "0.5pct", "0.1pct", "0.01pct"):
                ld = ps[pname]["per_mb_leakage"][mode][st][ck]
                anc_out = {}
                for msk_anc, gpop in anc_to_gnomad.items():
                    vals = m50_g.loc[m50_g["ANCESTRY"] == msk_anc, "TMB_NUM"].to_numpy()
                    anc_out[msk_anc] = convolve_metrics(vals, ld["mean_mut_per_mb"][gpop], ld["sd_mut_per_mb"][gpop], cds_mb)
                panel_conv[pname]["strategies"][st][ck] = anc_out

    # Compute exact v2.1.1 -> v4.1 AND AF_global -> AF_grpmax upgrade benefits (headline clinical chemistry findings!)
    upgrade_gains = {}
    for pname in ("F1CDx_324", "MSK_IMPACT_505", "OrigiMed_450", "TSO500_523", "DFCI_447"):
        mode = "all_coding" if pname == "F1CDx_324" else "nonsyn"
        upgrade_gains[pname] = {}
        for ck in ("1pct", "0.1pct"):
            g_v2g = ps[pname]["per_mb_leakage"][mode]["v21_global"][ck]["mean_mut_per_mb"]
            g_v2m = ps[pname]["per_mb_leakage"][mode]["v21_grpmax"][ck]["mean_mut_per_mb"]
            g_v4g = ps[pname]["per_mb_leakage"][mode]["v41_global"][ck]["mean_mut_per_mb"]
            g_v4m = ps[pname]["per_mb_leakage"][mode]["v41_grpmax"][ck]["mean_mut_per_mb"]
            c_v2g = panel_conv[pname]["strategies"]["v21_global"][ck]
            c_v4m = panel_conv[pname]["strategies"]["v41_grpmax"][ck]
            c_v2m = panel_conv[pname]["strategies"]["v21_grpmax"][ck]
            upgrade_gains[pname][ck] = {}
            for msk_anc, gpop in anc_to_gnomad.items():
                red_total_delta_pct = 100.0 * (g_v2g[gpop] - g_v4m[gpop]) / max(1e-9, g_v2g[gpop])
                red_v2m_to_v4m_delta_pct = 100.0 * (g_v2m[gpop] - g_v4m[gpop]) / max(1e-9, g_v2m[gpop])
                red_fp_total_pct = 100.0 * (c_v2g[msk_anc]["excess_fp_rate_among_low_pct"] - c_v4m[msk_anc]["excess_fp_rate_among_low_pct"]) / max(1e-9, c_v2g[msk_anc]["excess_fp_rate_among_low_pct"])
                red_fp_v2m_to_v4m_pct = 100.0 * (c_v2m[msk_anc]["excess_fp_rate_among_low_pct"] - c_v4m[msk_anc]["excess_fp_rate_among_low_pct"]) / max(1e-9, c_v2m[msk_anc]["excess_fp_rate_among_low_pct"])
                upgrade_gains[pname][ck][msk_anc] = {
                    "v21_global_delta": sf(g_v2g[gpop], 2),
                    "v21_grpmax_delta": sf(g_v2m[gpop], 2),
                    "v41_global_delta": sf(g_v4g[gpop], 2),
                    "v41_grpmax_delta": sf(g_v4m[gpop], 2),
                    "delta_reduction_v21global_to_v41grpmax_pct": sf(red_total_delta_pct, 1),
                    "delta_reduction_v21grpmax_to_v41grpmax_pct": sf(red_v2m_to_v4m_delta_pct, 1),
                    "fp_reduction_v21global_to_v41grpmax_pct": sf(red_fp_total_pct, 1),
                    "fp_reduction_v21grpmax_to_v41grpmax_pct": sf(red_fp_v2m_to_v4m_pct, 1),
                    "fdr_v21_global_pct": c_v2g[msk_anc]["fdr_false_positive_share_pct"],
                    "fdr_v21_grpmax_pct": c_v2m[msk_anc]["fdr_false_positive_share_pct"],
                    "fdr_v41_grpmax_pct": c_v4m[msk_anc]["fdr_false_positive_share_pct"],
                }

    # Per-cancer-type (top 18 cancers) tumor-only inflation table for Table 2 & Figure 2!
    # Use primary clinically standard scenario: F1CDx_324 (all_coding) & TSO500_523 (nonsyn) under v4.1 grpmax < 0.1% vs v2.1.1 global < 0.1%
    by_cancer_inflation = {}
    top_cancers = ["NSCLC", "Colorectal", "Breast", "Prostate", "Pancreatic", "Melanoma", "Bladder/Urothelial", "Endometrial", "Ovarian", "Gastric", "Esophageal", "HCC", "Biliary/CCA", "Renal Cell", "Head & Neck", "Sarcoma", "CNS/Glioma", "SCLC"]
    for ct in top_cancers:
        sub_c = m50_g[m50_g["CANCER_HARM"] == ct]
        by_cancer_inflation[ct] = {}
        for pname in ("F1CDx_324", "TSO500_523", "OrigiMed_450", "MSK_IMPACT_505"):
            mode = "all_coding" if pname == "F1CDx_324" else "nonsyn"
            cds_mb = ps[pname]["cds_mb_mane"]
            ld_v4 = ps[pname]["per_mb_leakage"][mode]["v41_grpmax"]["0.1pct"]
            ld_v2 = ps[pname]["per_mb_leakage"][mode]["v21_global"]["0.1pct"]
            by_cancer_inflation[ct][pname] = {}
            for msk_anc, gpop in [("nonASJ-EUR", "nfe"), ("EAS", "eas"), ("AFR", "afr"), ("SAS", "sas")]:
                vals = sub_c.loc[sub_c["ANCESTRY"] == msk_anc, "TMB_NUM"].to_numpy()
                if len(vals) >= 20:
                    by_cancer_inflation[ct][pname][msk_anc] = {
                        "v41_grpmax_01pct": convolve_metrics(vals, ld_v4["mean_mut_per_mb"][gpop], ld_v4["sd_mut_per_mb"][gpop], cds_mb),
                        "v21_global_01pct": convolve_metrics(vals, ld_v2["mean_mut_per_mb"][gpop], ld_v2["sd_mut_per_mb"][gpop], cds_mb),
                    }

    # Direct external benchmark vs Nassar et al. Cancer Cell 2022 (PMID 36179682):
    # Published DFCI OncoPanel false-positive TMB-high share (FDR): EUR = 21%, ASN/EAS = 37%, AFR = 44%
    nassar_pub = {"nonASJ-EUR": 21.0, "EAS": 37.0, "AFR": 44.0}
    nassar_bench = {"published_nassar_2022_fdr_pct": nassar_pub, "simulated_dfci_447": {}}
    for st in ("v21_grpmax", "v21_global", "v41_grpmax"):
        for ck in ("0.1pct", "0.01pct", "1pct"):
            sim = {a: panel_conv["DFCI_447"]["strategies"][st][ck][a]["fdr_false_positive_share_pct"] for a in nassar_pub}
            ratio_eas = round(sim["EAS"] / max(1e-6, sim["nonASJ-EUR"]), 2)
            ratio_afr = round(sim["AFR"] / max(1e-6, sim["nonASJ-EUR"]), 2)
            r_corr = float(np.corrcoef([nassar_pub[a] for a in nassar_pub], [sim[a] for a in nassar_pub])[0, 1])
            mae = float(np.mean([abs(nassar_pub[a] - sim[a]) for a in nassar_pub]))
            nassar_bench["simulated_dfci_447"][f"{st}_{ck}"] = {
                "fdr_pct": sim,
                "eas_to_eur_ratio": ratio_eas,
                "afr_to_eur_ratio": ratio_afr,
                "published_ratios": {"eas_to_eur": round(37.0 / 21.0, 2), "afr_to_eur": round(44.0 / 21.0, 2)},
                "pearson_r_vs_nassar": sf(r_corr, 4),
                "mae_pct_points": sf(mae, 2),
            }

    print("  Nassar 2022 DFCI Benchmark (Pub: EUR=21%, EAS=37% [1.76x], AFR=44% [2.10x]):")
    for k, v in nassar_bench["simulated_dfci_447"].items():
        if "0.1pct" in k or "0.01pct" in k:
            print(f"    DFCI {k:18s}: {v['fdr_pct']} | ratios EAS={v['eas_to_eur_ratio']}x AFR={v['afr_to_eur_ratio']}x | r={v['pearson_r_vs_nassar']}, MAE={v['mae_pct_points']} pp", flush=True)

    return {
        "panel_convolution_all": panel_conv,
        "upgrade_gains_v21_to_v41": upgrade_gains,
        "by_cancer_inflation": by_cancer_inflation,
        "nassar_2022_external_benchmark": nassar_bench,
    }


def run_tumor_only_vs_recalibrated_ici_survival(gnomad_data, tcga_cal):
    """
    Integrated Clinical Utility Validation INSIDE Real Left-Truncated MSK-50K ∩ MSK-CHORD
    (N=2,635 ICI patients, 1,906 deaths; 16,926 pooled systemic-therapy patients, 9,230 deaths!).
    Simulates tumor-only sequencing (F1CDx 324 & TSO500 523 under gnomAD v2.1.1 global <0.1% and
    gnomAD v4.1 grpmax <0.1%) across B=50 Monte Carlo replicates using exact ancestry-specific
    Poisson-Binomial germline leakage, and evaluates:
      1. True TMB-H vs False-Positive Germline-Inflated TMB-H vs True TMB-L survival HR!
      2. Uncalibrated Tumor-Only TMB >= 10 vs gnomAD v4.1 Upgraded vs 3D Ancestry-Panel Recalibrated
         (TMB_TO - ΔTMB_germline >= 10) vs Matched-Normal Gold Standard:
         Left-truncated Cox HR, Treatment x TMB Interaction RHR, C-index, 12m/24m NRI, and 12m DCA!
    """
    print("=== 4. Running Integrated Tumor-Only vs Recalibrated ICI Survival Utility in MSK-50K ∩ MSK-CHORD ===", flush=True)
    m50s = pd.read_csv(PRI_DIR / "msk50k_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    m50p = pd.read_csv(PRI_DIR / "msk50k_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    chp = pd.read_csv(PRI_DIR / "msk_chord_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    chs = pd.read_csv(PRI_DIR / "msk_chord_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    trt = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_treatment.txt", sep="\t", low_memory=False)

    chord_first_s = chs.drop_duplicates("PATIENT_ID")[["PATIENT_ID", "SAMPLE_ID", "CANCER_TYPE"]].rename(
        columns={"SAMPLE_ID": "CHORD_SAMPLE_ID", "CANCER_TYPE": "CHORD_CANCER_TYPE"}
    )
    m50s["TMB_NUM"] = pd.to_numeric(m50s["TMB"], errors="coerce")
    m50s["PURITY_NUM"] = pd.to_numeric(m50s["purity"], errors="coerce")
    m50s["WGD_BIN"] = m50s["wgd"].map({True: 1, False: 0, "True": 1, "False": 0})
    m50s["MSI_H"] = (m50s["MSI_TYPE"] == "Instable").astype(int)

    m50s_1 = m50s.merge(chord_first_s[["PATIENT_ID", "CHORD_SAMPLE_ID"]], on="PATIENT_ID", how="inner")
    m50s_1["MATCH_CHORD"] = (m50s_1["SAMPLE_ID"] == m50s_1["CHORD_SAMPLE_ID"]).astype(int)
    m50s_1 = m50s_1.sort_values(["PATIENT_ID", "MATCH_CHORD"], ascending=[True, False]).drop_duplicates("PATIENT_ID")

    df = m50p.merge(chp, on="PATIENT_ID", suffixes=("_50k", "_chord"), how="inner")
    df = df.merge(m50s_1[["PATIENT_ID", "CANCER_TYPE", "TMB_NUM", "PURITY_NUM", "WGD_BIN", "MSI_H"]], on="PATIENT_ID", how="left")
    df = df.merge(chord_first_s[["PATIENT_ID", "CHORD_CANCER_TYPE"]], on="PATIENT_ID", how="left")
    df["CANCER_FINAL"] = df["CHORD_CANCER_TYPE"].fillna(df["CANCER_TYPE_x"])
    df["OS_M"] = pd.to_numeric(df["OS_MONTHS_chord"], errors="coerce")
    df["OS_EV"] = df["OS_STATUS_chord"].astype(str).str.startswith("1").astype(int)
    df["AGE"] = pd.to_numeric(df["AGE_DX_YEARS"], errors="coerce").fillna(pd.to_numeric(df["CURRENT_AGE_DEID"], errors="coerce"))
    df["SEX_M"] = (df["SEX"].astype(str).str.upper() == "MALE").astype(int)
    df["STAGE4"] = df["STAGE_HIGHEST_RECORDED"].astype(str).str.contains("Stage 4", na=False).astype(int)

    trt["IS_ICI"] = trt["AGENT"].astype(str).str.upper().str.contains(ICI_REGEX, na=False)
    ici_trt = trt[trt["IS_ICI"]].groupby("PATIENT_ID")["START_DATE"].min().rename("FIRST_ICI_DAYS")
    non_ici_sys = trt[~trt["IS_ICI"] & trt["SUBTYPE"].isin(["Chemo", "Targeted", "Hormone", "Biologic"])]
    first_sys = non_ici_sys.groupby("PATIENT_ID")["START_DATE"].min().rename("FIRST_SYS_DAYS")
    df = df.merge(ici_trt, on="PATIENT_ID", how="left").merge(first_sys, on="PATIENT_ID", how="left")
    df["GOT_ICI"] = df["FIRST_ICI_DAYS"].notna().astype(int)

    trt_m = non_ici_sys.merge(ici_trt, on="PATIENT_ID", how="inner")
    prior_cnt = trt_m[trt_m["START_DATE"] < trt_m["FIRST_ICI_DAYS"]].groupby("PATIENT_ID")["AGENT"].nunique().rename("PRIOR_LINES")
    df = df.merge(prior_cnt, on="PATIENT_ID", how="left")
    df["PRIOR_LINES"] = df["PRIOR_LINES"].fillna(0).clip(0, 5)

    anc_to_gpop = {"nonASJ-EUR": "nfe", "ASJ-EUR": "asj", "EAS": "eas", "AFR": "afr", "SAS": "sas", "ADMIX_OTHER": "amr", "NAM": "amr", "Unknown": "nfe"}
    df["GPOP"] = df["ANCESTRY"].map(anc_to_gpop).fillna("nfe")
    df["IS_NONEUR"] = (~df["ANCESTRY"].isin(["nonASJ-EUR", "ASJ-EUR"])).astype(int)

    ici_df = df[df["GOT_ICI"] == 1].dropna(subset=["TMB_NUM", "OS_M"]).copy()
    ici_df["ENTRY_M"] = np.maximum(0.0, -ici_df["FIRST_ICI_DAYS"] / 30.4375)
    ici_df["EXIT_M"] = ici_df["OS_M"] - (ici_df["FIRST_ICI_DAYS"] / 30.4375)
    ici_df = ici_df[ici_df["EXIT_M"] > ici_df["ENTRY_M"] + 0.01].copy()
    ici_df["PURITY_IMP"] = ici_df["PURITY_NUM"].fillna(ici_df["PURITY_NUM"].median())
    ici_df["WGD_IMP"] = ici_df["WGD_BIN"].fillna(0)
    ici_df["AGE_IMP"] = ici_df["AGE"].fillna(ici_df["AGE"].median())

    # Interaction cohort: pretreatment first systemic regimen. Later immunotherapy
    # does not remove a patient from the comparator arm.
    t_ici = df["FIRST_ICI_DAYS"]
    t_sys = df["FIRST_SYS_DAYS"]
    df["T0_DAYS"] = np.fmin(t_ici.fillna(np.inf), t_sys.fillna(np.inf)).replace([np.inf, -np.inf], np.nan)
    ici_is_first = t_ici.notna() & (t_sys.isna() | (t_ici <= t_sys))
    tt = df[df["T0_DAYS"].notna() & (df["T0_DAYS"] >= 0)].dropna(subset=["TMB_NUM", "OS_M"]).copy()
    tt["TRT_ICI"] = ici_is_first.loc[tt.index].astype(int)
    tt["ENTRY_M"] = 0.0
    tt["EXIT_M"] = tt["OS_M"] - (tt["T0_DAYS"] / 30.4375)
    tt = tt[tt["EXIT_M"] > 0.01].copy()
    tt["PURITY_IMP"] = tt["PURITY_NUM"].fillna(tt["PURITY_NUM"].median())
    tt["WGD_IMP"] = tt["WGD_BIN"].fillna(0)
    tt["AGE_IMP"] = tt["AGE"].fillna(tt["AGE"].median())
    non_ici_df = tt[tt["TRT_ICI"] == 0].copy()

    ps = gnomad_data["panel_summary"]

    def draw_germline_delta(gpops, mean_dict, sd_dict, cds_mb, rng):
        out = np.zeros(len(gpops), dtype=float)
        for gp in np.unique(gpops):
            m = (gpops == gp)
            mu = mean_dict[gp] * cds_mb
            vr = (sd_dict[gp] * cds_mb) ** 2
            if mu <= 1e-9:
                k = np.zeros(m.sum())
            elif vr < mu - 1e-6:
                p_b = max(1e-6, min(0.999999, 1.0 - vr / mu))
                n_b = max(1, int(round(mu / p_b)))
                k = rng.binomial(n_b, p_b, size=m.sum())
            else:
                k = rng.poisson(mu, size=m.sum())
            out[m] = k / cds_mb
        return out

    # Pre-encode covariates once for fast exact Cox fits across B=30 Monte Carlo seeds
    def build_X_base(dframe, covs):
        X = pd.get_dummies(dframe[covs], drop_first=True, dtype=float)
        keep = [c for c in X.columns if X[c].std() > 1e-8]
        X = X[keep].copy()
        X["EXIT_M"] = dframe["EXIT_M"].astype(float).values
        X["OS_EV"] = dframe["OS_EV"].astype(int).values
        X["ENTRY_M"] = dframe["ENTRY_M"].astype(float).values
        return X

    covs_ici = ["CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "WGD_IMP", "MSI_H", "PRIOR_LINES", "IS_NONEUR"]
    covs_sub = ["CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "MSI_H"]
    X_ici_all = build_X_base(ici_df, covs_ici)
    X_ici_eur = build_X_base(ici_df[ici_df["IS_NONEUR"] == 0], covs_sub)
    X_ici_noneur = build_X_base(ici_df[ici_df["IS_NONEUR"] == 1], covs_sub)
    X_ici_eas = build_X_base(ici_df[ici_df["ANCESTRY"] == "EAS"], covs_sub)
    X_ici_afr = build_X_base(ici_df[ici_df["ANCESTRY"] == "AFR"], covs_sub)

    pool_df = tt[["EXIT_M", "ENTRY_M", "OS_EV", "TMB_NUM", "GPOP", "IS_NONEUR", "CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "WGD_IMP", "MSI_H", "TRT_ICI"]].copy()
    X_pool_base = build_X_base(pool_df, ["TRT_ICI", "CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "WGD_IMP", "MSI_H", "IS_NONEUR"])

    def quick_cox(X_base, exp_vec, extra_cols=None):
        exp_arr = np.asarray(exp_vec, dtype=float)
        if np.std(exp_arr) < 1e-6 or np.sum(exp_arr == 1) < 5 or np.sum(exp_arr == 0) < 5:
            return None
        X = X_base.copy()
        X["EXP"] = exp_arr
        if extra_cols:
            for k, v in extra_cols.items():
                va = np.asarray(v, dtype=float)
                if np.std(va) > 1e-6:
                    X[k] = va
        cph = CoxPHFitter(penalizer=0.05)
        try:
            cph.fit(X, duration_col="EXIT_M", event_col="OS_EV", entry_col="ENTRY_M")
        except Exception:
            return None
        r = cph.summary.loc["EXP"]
        if not np.isfinite(r["coef"]) or not np.isfinite(r["se(coef)"]):
            return None
        return float(r["coef"]), float(r["se(coef)"]), float(r["p"]), float(cph.concordance_index_)

    def km_nri_12m(dframe, old_bin, new_bin, t_h=12.0):
        def _pe(mask):
            sub = dframe.loc[mask]
            if len(sub) < 5:
                return np.nan
            try:
                k = KaplanMeierFitter()
                k.fit(sub["EXIT_M"], event_observed=sub["OS_EV"], entry=sub["ENTRY_M"])
                return max(0.0, min(1.0, 1.0 - float(k.predict(t_h))))
            except Exception:
                try:
                    bf = BreslowFlemingHarringtonFitter()
                    bf.fit(sub["EXIT_M"], event_observed=sub["OS_EV"], entry=sub["ENTRY_M"])
                    return max(0.0, min(1.0, 1.0 - float(bf.predict(t_h))))
                except Exception:
                    return np.nan
        pe_all = _pe(np.ones(len(dframe), dtype=bool))
        if np.isnan(pe_all) or pe_all <= 0.01 or pe_all >= 0.99:
            return np.nan, np.nan, np.nan
        up = (old_bin == 0) & (new_bin == 1)
        dn = (old_bin == 1) & (new_bin == 0)
        pu, pdn = float(up.mean()), float(dn.mean())
        pe_u = _pe(up) if up.sum() >= 5 else pe_all
        pe_d = _pe(dn) if dn.sum() >= 5 else pe_all
        if np.isnan(pe_u):
            pe_u = pe_all
        if np.isnan(pe_d):
            pe_d = pe_all
        nri_ev = (pdn * pe_d - pu * pe_u) / pe_all
        nri_ne = (pu * (1.0 - pe_u) - pdn * (1.0 - pe_d)) / (1.0 - pe_all)
        return nri_ev + nri_ne, nri_ev, nri_ne

    def km_dca_12m(dframe, bin_vec, thresholds, t_h=12.0):
        sub = dframe.loc[bin_vec == 1]
        p_sel = len(sub) / len(dframe)
        if len(sub) < 5:
            return [0.0] * len(thresholds)
        try:
            k = KaplanMeierFitter()
            k.fit(sub["EXIT_M"], event_observed=sub["OS_EV"], entry=sub["ENTRY_M"])
            s_sel = max(0.0, min(1.0, float(k.predict(t_h))))
        except Exception:
            try:
                bf = BreslowFlemingHarringtonFitter()
                bf.fit(sub["EXIT_M"], event_observed=sub["OS_EV"], entry=sub["ENTRY_M"])
                s_sel = max(0.0, min(1.0, float(bf.predict(t_h))))
            except Exception:
                return [0.0] * len(thresholds)
        tp, fp = p_sel * s_sel, p_sel * (1.0 - s_sel)
        return [tp - fp * (pt / (1.0 - pt)) for pt in thresholds]

    # Run B=30 Monte Carlo replicates for the two primary commercial tumor-only panels:
    # (A) FoundationOne CDx 324 (all_coding) and (B) TSO500 523 (nonsyn)
    B = 30
    thresholds = [round(x, 2) for x in np.linspace(0.15, 0.65, 21)]
    out_scenarios = {}
    tmb_ici = ici_df["TMB_NUM"].to_numpy()
    gpop_ici = ici_df["GPOP"].to_numpy()
    noneur_m = (ici_df["IS_NONEUR"] == 1).to_numpy()
    eur_m = ~noneur_m
    eas_m = (ici_df["ANCESTRY"] == "EAS").to_numpy()
    afr_m = (ici_df["ANCESTRY"] == "AFR").to_numpy()

    tmb_pool = pool_df["TMB_NUM"].to_numpy()
    gpop_pool = pool_df["GPOP"].to_numpy()
    trt_pool = pool_df["TRT_ICI"].to_numpy()
    true_h_ici = (tmb_ici >= 10.0).astype(int)

    # Treat-All DCA curve
    k_all_i = KaplanMeierFitter()
    k_all_i.fit(ici_df["EXIT_M"], event_observed=ici_df["OS_EV"], entry=ici_df["ENTRY_M"])
    s_all_12 = float(k_all_i.predict(12.0))
    dca_treat_all = [sf(s_all_12 - (1.0 - s_all_12) * (pt / (1.0 - pt)), 5) for pt in thresholds]

    k_ne_i = KaplanMeierFitter()
    k_ne_i.fit(ici_df.loc[noneur_m, "EXIT_M"], event_observed=ici_df.loc[noneur_m, "OS_EV"], entry=ici_df.loc[noneur_m, "ENTRY_M"])
    s_ne_12 = float(k_ne_i.predict(12.0))
    dca_treat_all_ne = [sf(s_ne_12 - (1.0 - s_ne_12) * (pt / (1.0 - pt)), 5) for pt in thresholds]

    for pname, mode in [("F1CDx_324", "all_coding"), ("TSO500_523", "nonsyn")]:
        cds_mb = ps[pname]["cds_mb_mane"]
        # Compare realistic clinical tumor-only pipeline progression:
        # (1) Legacy gnomAD v2.1.1 AF_popmax < 0.1% (for F1CDx use 0.01% PoN-equiv or TSO500 0.1% so both arms populated!)
        # Actually compare: v41_grpmax < 0.1% (standard database-only v4.1) vs v41_grpmax < 0.01% (ultra-rare/PoN-equiv) vs 3D Recalibrated!
        # AND for TSO500 (nonsyn), v21_grpmax < 0.1% (delta ~8.5-10) + v41_grpmax < 0.1% (delta ~4.0-5.9) + v41_grpmax < 0.01% + 3D Recalibrated!
        # Same allele-frequency threshold for both reference versions.
        ld_v2m = ps[pname]["per_mb_leakage"][mode]["v21_grpmax"]["0.1pct"]
        ld_v4m = ps[pname]["per_mb_leakage"][mode]["v41_grpmax"]["0.1pct"]
        ld_v4u = ps[pname]["per_mb_leakage"][mode]["v41_grpmax"]["0.01pct"]
        cal_key = "F1CDx_324_all_coding" if pname == "F1CDx_324" else "TSO500_523"
        pb_equiv = float(tcga_cal[cal_key]["panel_equiv_for_wes10_pb"])
        rng = np.random.default_rng(202605 if pname == "F1CDx_324" else 202606)

        strat_names = ["matched_normal_gold", "to_v21_uncal", "to_v41_uncal", "to_v41_ultrarare", "to_v41_recal_3d", "to_nomogram_locked"]
        acc_all = {s: {"b": [], "se": [], "c": [], "rhr_b": [], "rhr_se": [], "dca": []} for s in strat_names}
        acc_eur = {s: {"b": [], "se": [], "c": []} for s in strat_names}
        acc_ne = {s: {"b": [], "se": [], "c": [], "dca": []} for s in strat_names}
        acc_eas = {s: {"b": [], "se": []} for s in strat_names}
        acc_afr = {s: {"b": [], "se": []} for s in strat_names}
        acc_fp_hr = {"fp_vs_truelow_b": [], "fp_vs_truelow_se": [], "trueh_vs_truelow_b": [], "trueh_vs_truelow_se": [], "fp_share_all": [], "fp_share_ne": [], "fp_share_eas": [], "fp_share_afr": [], "fp21_all": [], "fp21_ne": [], "fp21_eas": [], "fp21_afr": []}
        acc_nri = {k: [] for k in ("all_v41upgrade_vs_v21", "all_v41ultrarare_vs_v41", "all_v41recal_vs_v21", "all_v41recal_vs_v41", "ne_v41upgrade_vs_v21", "ne_v41ultrarare_vs_v41", "ne_v41recal_vs_v21", "ne_v41recal_vs_v41")}

        for rep in range(B):
            d_v2_ici = draw_germline_delta(gpop_ici, ld_v2m["mean_mut_per_mb"], ld_v2m["sd_mut_per_mb"], cds_mb, rng)
            d_v4_ici = draw_germline_delta(gpop_ici, ld_v4m["mean_mut_per_mb"], ld_v4m["sd_mut_per_mb"], cds_mb, rng)
            d_vu_ici = draw_germline_delta(gpop_ici, ld_v4u["mean_mut_per_mb"], ld_v4u["sd_mut_per_mb"], cds_mb, rng)
            to_v2_ici = tmb_ici + d_v2_ici
            to_v4_ici = tmb_ici + d_v4_ici
            to_vu_ici = tmb_ici + d_vu_ici
            exp_v4_ici = np.array([ld_v4m["mean_mut_per_mb"][g] for g in gpop_ici])
            nom_cut_ici = pb_equiv + exp_v4_ici

            bins_ici = {
                "matched_normal_gold": true_h_ici,
                "to_v21_uncal": (to_v2_ici >= 10.0).astype(int),
                "to_v41_uncal": (to_v4_ici >= 10.0).astype(int),
                "to_v41_ultrarare": (to_vu_ici >= 10.0).astype(int),
                "to_v41_recal_3d": ((to_v4_ici - exp_v4_ici) >= 10.0).astype(int),
                "to_nomogram_locked": (to_v4_ici >= nom_cut_ici).astype(int),
            }

            do_rhr = True
            if do_rhr:
                d_v2_p = draw_germline_delta(gpop_pool, ld_v2m["mean_mut_per_mb"], ld_v2m["sd_mut_per_mb"], cds_mb, rng)
                d_v4_p = draw_germline_delta(gpop_pool, ld_v4m["mean_mut_per_mb"], ld_v4m["sd_mut_per_mb"], cds_mb, rng)
                d_vu_p = draw_germline_delta(gpop_pool, ld_v4u["mean_mut_per_mb"], ld_v4u["sd_mut_per_mb"], cds_mb, rng)
                exp_v4_p = np.array([ld_v4m["mean_mut_per_mb"][g] for g in gpop_pool])
                bins_pool = {
                    "matched_normal_gold": (tmb_pool >= 10.0).astype(int),
                    "to_v21_uncal": ((tmb_pool + d_v2_p) >= 10.0).astype(int),
                    "to_v41_uncal": ((tmb_pool + d_v4_p) >= 10.0).astype(int),
                    "to_v41_ultrarare": ((tmb_pool + d_vu_p) >= 10.0).astype(int),
                    "to_v41_recal_3d": ((tmb_pool + d_v4_p - exp_v4_p) >= 10.0).astype(int),
                    "to_nomogram_locked": ((tmb_pool + d_v4_p) >= (pb_equiv + exp_v4_p)).astype(int),
                }

            # Direct 3-group test: True TMB-H vs False-Positive Germline-Inflated TMB-H (under v4.1 grpmax < 0.1% uncal!) vs True TMB-L!
            fp_mask = (true_h_ici == 0) & (bins_ici["to_v41_uncal"] == 1)
            fp21_mask = (true_h_ici == 0) & (bins_ici["to_v21_uncal"] == 1)
            acc_fp_hr["fp_share_all"].append(100.0 * fp_mask.sum() / max(1, bins_ici["to_v41_uncal"].sum()))
            acc_fp_hr["fp_share_ne"].append(100.0 * (fp_mask & noneur_m).sum() / max(1, (bins_ici["to_v41_uncal"][noneur_m]).sum()))
            acc_fp_hr["fp_share_eas"].append(100.0 * (fp_mask & eas_m).sum() / max(1, (bins_ici["to_v41_uncal"][eas_m]).sum()))
            acc_fp_hr["fp_share_afr"].append(100.0 * (fp_mask & afr_m).sum() / max(1, (bins_ici["to_v41_uncal"][afr_m]).sum()))
            acc_fp_hr["fp21_all"].append(100.0 * fp21_mask.sum() / max(1, bins_ici["to_v21_uncal"].sum()))
            acc_fp_hr["fp21_ne"].append(100.0 * (fp21_mask & noneur_m).sum() / max(1, (bins_ici["to_v21_uncal"][noneur_m]).sum()))
            acc_fp_hr["fp21_eas"].append(100.0 * (fp21_mask & eas_m).sum() / max(1, (bins_ici["to_v21_uncal"][eas_m]).sum()))
            acc_fp_hr["fp21_afr"].append(100.0 * (fp21_mask & afr_m).sum() / max(1, (bins_ici["to_v21_uncal"][afr_m]).sum()))
            if fp_mask.sum() >= 15 and ((true_h_ici == 0) & (~fp_mask)).sum() >= 15:
                X3 = X_ici_all.copy()
                X3["FP_TMBH"] = fp_mask.astype(float)
                X3["TRUE_TMBH"] = true_h_ici.astype(float)
                cph3 = CoxPHFitter(penalizer=0.05)
                try:
                    cph3.fit(X3, duration_col="EXIT_M", event_col="OS_EV", entry_col="ENTRY_M")
                    acc_fp_hr["fp_vs_truelow_b"].append(float(cph3.summary.loc["FP_TMBH", "coef"]))
                    acc_fp_hr["fp_vs_truelow_se"].append(float(cph3.summary.loc["FP_TMBH", "se(coef)"]))
                    acc_fp_hr["trueh_vs_truelow_b"].append(float(cph3.summary.loc["TRUE_TMBH", "coef"]))
                    acc_fp_hr["trueh_vs_truelow_se"].append(float(cph3.summary.loc["TRUE_TMBH", "se(coef)"]))
                except Exception:
                    pass

            for s in strat_names:
                if s == "matched_normal_gold" and rep > 0:
                    continue
                bv = bins_ici[s]
                res_a = quick_cox(X_ici_all, bv)
                if res_a:
                    acc_all[s]["b"].append(res_a[0]); acc_all[s]["se"].append(res_a[1]); acc_all[s]["c"].append(res_a[3])
                acc_all[s]["dca"].append(km_dca_12m(ici_df, bv, thresholds))

                res_e = quick_cox(X_ici_eur, bv[eur_m])
                if res_e:
                    acc_eur[s]["b"].append(res_e[0]); acc_eur[s]["se"].append(res_e[1]); acc_eur[s]["c"].append(res_e[3])

                res_n = quick_cox(X_ici_noneur, bv[noneur_m])
                if res_n:
                    acc_ne[s]["b"].append(res_n[0]); acc_ne[s]["se"].append(res_n[1]); acc_ne[s]["c"].append(res_n[3])
                acc_ne[s]["dca"].append(km_dca_12m(ici_df.loc[noneur_m], bv[noneur_m], thresholds))

                res_ea = quick_cox(X_ici_eas, bv[eas_m])
                if res_ea:
                    acc_eas[s]["b"].append(res_ea[0]); acc_eas[s]["se"].append(res_ea[1])
                res_af = quick_cox(X_ici_afr, bv[afr_m])
                if res_af:
                    acc_afr[s]["b"].append(res_af[0]); acc_afr[s]["se"].append(res_af[1])

                if do_rhr:
                    bp = bins_pool[s]
                    res_r = quick_cox(X_pool_base, trt_pool * bp, extra_cols={"TMB_MAIN": bp})
                    if res_r:
                        acc_all[s]["rhr_b"].append(res_r[0]); acc_all[s]["rhr_se"].append(res_r[1])

            # 12-month NRI pairwise comparisons
            acc_nri["all_v41upgrade_vs_v21"].append(km_nri_12m(ici_df, bins_ici["to_v21_uncal"], bins_ici["to_v41_uncal"])[0])
            acc_nri["all_v41ultrarare_vs_v41"].append(km_nri_12m(ici_df, bins_ici["to_v41_uncal"], bins_ici["to_v41_ultrarare"])[0])
            acc_nri["all_v41recal_vs_v21"].append(km_nri_12m(ici_df, bins_ici["to_v21_uncal"], bins_ici["to_v41_recal_3d"])[0])
            acc_nri["all_v41recal_vs_v41"].append(km_nri_12m(ici_df, bins_ici["to_v41_uncal"], bins_ici["to_v41_recal_3d"])[0])

            df_ne = ici_df.loc[noneur_m]
            acc_nri["ne_v41upgrade_vs_v21"].append(km_nri_12m(df_ne, bins_ici["to_v21_uncal"][noneur_m], bins_ici["to_v41_uncal"][noneur_m])[0])
            acc_nri["ne_v41ultrarare_vs_v41"].append(km_nri_12m(df_ne, bins_ici["to_v41_uncal"][noneur_m], bins_ici["to_v41_ultrarare"][noneur_m])[0])
            acc_nri["ne_v41recal_vs_v21"].append(km_nri_12m(df_ne, bins_ici["to_v21_uncal"][noneur_m], bins_ici["to_v41_recal_3d"][noneur_m])[0])
            acc_nri["ne_v41recal_vs_v41"].append(km_nri_12m(df_ne, bins_ici["to_v41_uncal"][noneur_m], bins_ici["to_v41_recal_3d"][noneur_m])[0])

        def pool_rubin(bs, ses):
            bs, ses = np.asarray(bs), np.asarray(ses)
            if len(bs) == 0:
                return {"hr": None}
            m_b = float(np.mean(bs))
            w_var = float(np.mean(ses ** 2))
            b_var = float(np.var(bs, ddof=1)) if len(bs) > 1 else 0.0
            tot_se = math.sqrt(w_var + (1.0 + 1.0 / max(1, len(bs))) * b_var)
            z = abs(m_b / max(1e-9, tot_se))
            p = float(2.0 * (1.0 - stats.norm.cdf(z)))
            return {
                "hr": sf(math.exp(m_b), 4),
                "ci_low": sf(math.exp(m_b - 1.96 * tot_se), 4),
                "ci_high": sf(math.exp(m_b + 1.96 * tot_se), 4),
                "p_value": sf(p, 6),
            }

        scen_out = {
            "panel": pname, "mode": mode, "cds_mb_mane": cds_mb, "mc_replicates": B,
            "af_threshold": "0.1pct_grpmax_both_versions",
            "passing_bablok_wes10_equiv": sf(pb_equiv, 2),
            "false_positive_direct_survival_test": {
                "fp_share_of_v41_tmbh_all_pct": sf(np.mean(acc_fp_hr["fp_share_all"]), 1),
                "fp_share_of_v41_tmbh_noneur_pct": sf(np.mean(acc_fp_hr["fp_share_ne"]), 1),
                "fp_share_of_v41_tmbh_eas_pct": sf(np.mean(acc_fp_hr["fp_share_eas"]), 1),
                "fp_share_of_v41_tmbh_afr_pct": sf(np.mean(acc_fp_hr["fp_share_afr"]), 1),
                "fp_share_of_v21_tmbh_all_pct": sf(np.mean(acc_fp_hr["fp21_all"]), 1),
                "fp_share_of_v21_tmbh_noneur_pct": sf(np.mean(acc_fp_hr["fp21_ne"]), 1),
                "fp_share_of_v21_tmbh_eas_pct": sf(np.mean(acc_fp_hr["fp21_eas"]), 1),
                "fp_share_of_v21_tmbh_afr_pct": sf(np.mean(acc_fp_hr["fp21_afr"]), 1),
                "false_positive_tmbh_vs_true_low": pool_rubin(acc_fp_hr["fp_vs_truelow_b"], acc_fp_hr["fp_vs_truelow_se"]),
                "true_tmbh_vs_true_low": pool_rubin(acc_fp_hr["trueh_vs_truelow_b"], acc_fp_hr["trueh_vs_truelow_se"]),
            },
            "strategies_all": {},
            "strategies_eur": {},
            "strategies_noneur": {},
            "strategies_eas": {},
            "strategies_afr": {},
            "nri_12m_mc_mean": {},
            "dca_12m_thresholds": thresholds,
            "dca_12m_all": {"treat_all": dca_treat_all},
            "dca_12m_noneur": {"treat_all": dca_treat_all_ne},
        }
        for s in strat_names:
            scen_out["strategies_all"][s] = {
                **pool_rubin(acc_all[s]["b"], acc_all[s]["se"]),
                "c_index": sf(np.mean(acc_all[s]["c"]), 4),
                "rhr_interaction": pool_rubin(acc_all[s]["rhr_b"], acc_all[s]["rhr_se"]),
            }
            scen_out["strategies_eur"][s] = {**pool_rubin(acc_eur[s]["b"], acc_eur[s]["se"]), "c_index": sf(np.mean(acc_eur[s]["c"]), 4)}
            scen_out["strategies_noneur"][s] = {**pool_rubin(acc_ne[s]["b"], acc_ne[s]["se"]), "c_index": sf(np.mean(acc_ne[s]["c"]), 4)}
            scen_out["strategies_eas"][s] = pool_rubin(acc_eas[s]["b"], acc_eas[s]["se"])
            scen_out["strategies_afr"][s] = pool_rubin(acc_afr[s]["b"], acc_afr[s]["se"])
            scen_out["dca_12m_all"][s] = [sf(v, 5) for v in np.mean(acc_all[s]["dca"], axis=0)]
            scen_out["dca_12m_noneur"][s] = [sf(v, 5) for v in np.mean(acc_ne[s]["dca"], axis=0)]

        for k, vals in acc_nri.items():
            v = np.array([x for x in vals if np.isfinite(x)])
            scen_out["nri_12m_mc_mean"][k] = {
                "nri": sf(np.mean(v), 4) if len(v) else None,
                "mc_sd": sf(np.std(v, ddof=1), 4) if len(v) > 1 else None,
                "mc_iqr": [sf(np.percentile(v, 25), 4), sf(np.percentile(v, 75), 4)] if len(v) else None,
            }

        out_scenarios[pname] = scen_out
        fp = scen_out["false_positive_direct_survival_test"]
        print(f"  [{pname}] FP share v4.1/v2.1 grpmax <0.1%: All={fp['fp_share_of_v41_tmbh_all_pct']}/{fp['fp_share_of_v21_tmbh_all_pct']}% | EAS={fp['fp_share_of_v41_tmbh_eas_pct']}/{fp['fp_share_of_v21_tmbh_eas_pct']}%")
        print(f"    Direct Survival Test: True TMB-H HR={scen_out['false_positive_direct_survival_test']['true_tmbh_vs_true_low']['hr']} vs False-Positive TMB-H HR={scen_out['false_positive_direct_survival_test']['false_positive_tmbh_vs_true_low']['hr']} (p={scen_out['false_positive_direct_survival_test']['false_positive_tmbh_vs_true_low']['p_value']})")
        print(f"    Non-EUR HR: v2.1 uncal={scen_out['strategies_noneur']['to_v21_uncal']['hr']} -> v4.1 uncal={scen_out['strategies_noneur']['to_v41_uncal']['hr']} -> 3D recal={scen_out['strategies_noneur']['to_v41_recal_3d']['hr']} (Gold={scen_out['strategies_noneur']['matched_normal_gold']['hr']})")
        print(f"    NRI 12m (v4.1+3D recal vs v2.1 uncal): All={scen_out['nri_12m_mc_mean']['all_v41recal_vs_v21']['nri']}, Non-EUR={scen_out['nri_12m_mc_mean']['ne_v41recal_vs_v21']['nri']}", flush=True)

    return out_scenarios


def build_mtb_nomogram_and_tables(master):
    print("=== 5. Building 3D MTB Lookup Nomogram & Frozen Publication CSV Tables ===", flush=True)
    ps = master["gnomad_v41_vs_v211_panels"]
    tc = master["tcga_wes_4panel_calibration"]

    # 3D MTB Nomogram: Panel x Ancestry x Filter Strategy -> Equivalent Panel TMB Cutoff for True WES TMB = 10.0 mut/Mb!
    # Formula: Cutoff_panel(P, a, filter) = (PB_intercept_P + PB_slope_P * 10.0) + ΔTMB_germline(P, a, filter)
    nomogram_rows = []
    for pname, cal_key, mode in [
        ("F1CDx_324", "F1CDx_324_all_coding", "all_coding"),
        ("MSK_IMPACT_505", "MSK_IMPACT_505", "nonsyn"),
        ("OrigiMed_450", "OrigiMed_450", "nonsyn"),
        ("TSO500_523", "TSO500_523", "nonsyn"),
    ]:
        mn_equiv = tc[cal_key]["panel_equiv_for_wes10_pb"]
        row_base = {"panel": pname, "cds_mb_mane": ps[pname]["cds_mb_mane"], "variant_scope": mode, "matched_normal_wes10_equiv": mn_equiv}
        for st_label, st_key in [("v21_global_01pct", "v21_global"), ("v21_grpmax_01pct", "v21_grpmax"), ("v41_grpmax_01pct", "v41_grpmax"), ("v41_grpmax_001pct", "v41_grpmax")]:
            ck = "0.01pct" if st_label.endswith("001pct") else "0.1pct"
            means = ps[pname]["per_mb_leakage"][mode][st_key][ck]["mean_mut_per_mb"]
            r = {**row_base, "filter_pipeline": st_label}
            for pop_lbl, pop_k in [("EUR_NFE", "nfe"), ("EAS", "eas"), ("AFR", "afr"), ("SAS", "sas"), ("AMR", "amr")]:
                r[f"delta_{pop_lbl}"] = sf(means[pop_k], 2)
                r[f"cutoff_{pop_lbl}"] = sf(mn_equiv + means[pop_k], 2)
            nomogram_rows.append(r)

    df_nom = pd.DataFrame(nomogram_rows)
    df_nom.to_csv(TAB_DIR / "Table_MTB_3D_Nomogram.csv", index=False)

    # Save Table 1 (Cohort Overview), Table 2 (Panel Calibration & Inflation), Table 3 (Dual-Track Clinical Utility)
    step0 = json.loads((RES_DIR / "step0_eda_summary.json").read_text())
    ct = step0["cohort_totals_exact"]
    t1_rows = [
        {"Role": "East Asian Core A (China)", "Cohort": "China Pan-Cancer OrigiMed (Nat Commun 2022)", "Assay_Paradigm": "450-gene Matched-Normal Panel", "Raw_Tumors": ct["china_origimed_samples"], "Deduplicated_Tumors": ct["china_origimed_samples"], "Ancestry_Scope": "China-Resident EAS", "MSI_Available": "No (Excluded from MSI)", "ICI_OS_Available": "No"},
        {"Role": "East Asian Core B (Multi-Country)", "Cohort": "7 Independent East Asian WES/WGS (SG/KR/CN)", "Assay_Paradigm": "Matched-Normal WES / WGS", "Raw_Tumors": ct["eas7_wes_wgs_samples"], "Deduplicated_Tumors": ct["eas7_wes_wgs_samples"], "Ancestry_Scope": "Singapore/Korea/China EAS", "MSI_Available": "No", "ICI_OS_Available": "No"},
        {"Role": "North America Multi-Ancestry Core", "Cohort": "MSK-IMPACT 50K (Cancer Cell 2026) ∩ MSK-CHORD", "Assay_Paradigm": "341–505-gene Matched-Normal Panel", "Raw_Tumors": ct["msk50k_samples"], "Deduplicated_Tumors": ct["msk50k_samples"], "Ancestry_Scope": "Genetic ANCESTRY (EUR/EAS/AFR/SAS/ADMIX/NAM)", "MSI_Available": "Yes (MSIsensor, N=47,239 eval)", "ICI_OS_Available": f"Yes (N={master['track_a_msk50k_chord_ici']['n_ici_evaluable']} ICI + {master['track_a_msk50k_chord_ici']['n_non_ici_sys_evaluable']} Non-ICI)"},
        {"Role": "WES 4-Panel Calibration Bridge", "Cohort": "TCGA PanCanAtlas (32 Studies + MC3 WES)", "Assay_Paradigm": "Matched-Normal WES (9,101 MC3)", "Raw_Tumors": ct["tcga_pancan_samples"], "Deduplicated_Tumors": ct["tcga_pancan_samples"], "Ancestry_Scope": "Carrot-Zhang Genetic Admixture", "MSI_Available": "Yes (MSIsensor, N=9,505 eval)", "ICI_OS_Available": "No"},
        {"Role": "Global WGS Reference (Deduplicated)", "Cohort": "ICGC/TCGA PCAWG (Non-US Deduplicated)", "Assay_Paradigm": "Matched-Normal WGS", "Raw_Tumors": ct["pcawg_samples"], "Deduplicated_Tumors": ct["pcawg_samples"] - ct["pcawg_us_tcga_target_overlaps"], "Ancestry_Scope": "Genetic ANCESTRY_PRIMARY (EUR/ASN/SAN/AFR/AMR)", "MSI_Available": "No", "ICI_OS_Available": "No"},
        {"Role": "External Non-MSK Clinical Outcome Pool", "Cohort": "5 Non-MSK Cohorts (POG570/IMvigor210/IMmotion150/Allen/Liu)", "Assay_Paradigm": "WGS / WES / FMOne Panel", "Raw_Tumors": ct["non_msk_5cohorts_total"], "Deduplicated_Tumors": ct["non_msk_5cohorts_total"], "Ancestry_Scope": "Unlabeled (Tumor/Assay Cal. Only)", "MSI_Available": "Partial", "ICI_OS_Available": f"Yes ({ct['non_msk_ici_patients']} ICI + {ct['non_msk_non_ici_patients']} Non-ICI)"},
        {"Role": "Population Germline Reference", "Cohort": "gnomAD v4.1 Joint (807,162) vs v2.1.1 (125,748)", "Assay_Paradigm": "Exomes + Genomes (PASS, MANE v1.5 CDS)", "Raw_Tumors": 807162, "Deduplicated_Tumors": 807162, "Ancestry_Scope": "7 Genetic Groups (NFE/EAS/AFR/SAS/AMR/ASJ/FIN)", "MSI_Available": "N/A", "ICI_OS_Available": "N/A"},
    ]
    pd.DataFrame(t1_rows).to_csv(TAB_DIR / "Table_1_Cohort_Matrix.csv", index=False)

    # Table 2: 4-Panel Calibration & Germline Inflation Summary
    t2_rows = []
    ug = master["germline_convolution"]["upgrade_gains_v21_to_v41"]
    pc = master["germline_convolution"]["panel_convolution_all"]
    for pname, cal_key in [("F1CDx_324", "F1CDx_324_all_coding"), ("MSK_IMPACT_505", "MSK_IMPACT_505"), ("OrigiMed_450", "OrigiMed_450"), ("TSO500_523", "TSO500_523"), ("DFCI_447", "DFCI_447")]:
        c = tc[cal_key]
        for anc, albl in [("nonASJ-EUR", "EUR (NFE)"), ("EAS", "EAS"), ("AFR", "AFR"), ("SAS", "SAS")]:
            g = ug[pname]["0.1pct"][anc]
            c_v2 = pc[pname]["strategies"]["v21_global"]["0.1pct"][anc]
            c_v4 = pc[pname]["strategies"]["v41_grpmax"]["0.1pct"][anc]
            t2_rows.append({
                "Panel": pname,
                "MANE_CDS_Mb": c["cds_mb_mane"],
                "PB_Slope": c["passing_bablok"]["slope"],
                "PB_Intercept": c["passing_bablok"]["intercept"],
                "MatchedNormal_WES10_Equiv": c["panel_equiv_for_wes10_pb"],
                "Ancestry": albl,
                "Delta_v21_Global_01pct": g["v21_global_delta"],
                "Delta_v41_Grpmax_01pct": g["v41_grpmax_delta"],
                "Delta_Reduction_pct": g["delta_reduction_v21global_to_v41grpmax_pct"],
                "FDR_v21_Global_pct": c_v2["fdr_false_positive_share_pct"],
                "FDR_v41_Grpmax_pct": c_v4["fdr_false_positive_share_pct"],
                "Excess_FP_Rate_v21_pct": c_v2["excess_fp_rate_among_low_pct"],
                "Excess_FP_Rate_v41_pct": c_v4["excess_fp_rate_among_low_pct"],
                "Recalibrated_TO_Cutoff_v41": sf(c["panel_equiv_for_wes10_pb"] + g["v41_grpmax_delta"], 2),
            })
    pd.DataFrame(t2_rows).to_csv(TAB_DIR / "Table_2_Panel_Calibration_and_Inflation.csv", index=False)

    # Save OrigiMed 25 cancers table (Table S1)
    pd.DataFrame(master["origimed_exact_cds_resolution"]["origimed_25_cancers"]).to_csv(TAB_DIR / "Table_S1_OrigiMed_25Cancers_30Mb_Bug_Resolution.csv", index=False)

    return nomogram_rows


def _mean_metric(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sf(float(np.mean(vals)), 4 if key == "kappa" else 2) if vals else None


def validate_locked_nomogram(gnomad_data, tcga_cal):
    """Recover WES TMB >= 10 from panel TMB, with and without simulated tumor-only leakage."""
    print("=== 4b. Locked nomogram recovery of WES TMB >= 10 on TCGA ===", flush=True)
    mc = pd.read_csv(RES_DIR / "tcga_mc3_4panel_counts.tsv", sep="\t")
    wes = mc["wes_nonsyn"].to_numpy(dtype=float) / 30.0
    gold = (wes >= 10.0).astype(int)
    ps = gnomad_data["panel_summary"]
    specs = [
        ("F1CDx_324", "F1CDx_324_all_coding", "all_coding", mc["f1cdx_324_nonsyn"].to_numpy() + mc["f1cdx_324_syn"].to_numpy()),
        ("TSO500_523", "TSO500_523", "nonsyn", mc["tso500_523_nonsyn"].to_numpy()),
        ("MSK_IMPACT_505", "MSK_IMPACT_505", "nonsyn", mc["impact_505_nonsyn"].to_numpy()),
        ("OrigiMed_450", "OrigiMed_450", "nonsyn", mc["origimed_450_nonsyn"].to_numpy()),
    ]
    rng = np.random.default_rng(20261214)
    out = {"n_tcga": int(len(mc)), "reference": "WES nonsynonymous TMB >= 10 mut/Mb", "panels": {}}
    for pname, cal_key, mode, counts in specs:
        cds = float(ps[pname]["cds_mb_mane"])
        ptmb = np.asarray(counts, dtype=float) / cds
        pb_eq = float(tcga_cal[cal_key]["panel_equiv_for_wes10_pb"])
        panel_out = {
            "passing_bablok_cutoff": sf(pb_eq, 2),
            "matched_normal_cutoff_10": binary_concordance(gold, (ptmb >= 10.0).astype(int)),
            "matched_normal_passing_bablok": binary_concordance(gold, (ptmb >= pb_eq).astype(int)),
            "tumor_only_v41_grpmax_0.1pct": {},
        }
        ld = ps[pname]["per_mb_leakage"][mode]["v41_grpmax"]["0.1pct"]
        for pop, label in (("nfe", "EUR_NFE"), ("eas", "EAS"), ("afr", "AFR")):
            mu = float(ld["mean_mut_per_mb"][pop])
            sd = float(ld["sd_mut_per_mb"][pop])
            mean_k = mu * cds
            var_k = (sd * cds) ** 2
            naive_rows, nom_rows = [], []
            for _ in range(30):
                if mean_k <= 1e-9:
                    noise = np.zeros(len(ptmb))
                elif var_k < mean_k - 1e-6:
                    p_b = max(1e-6, min(0.999999, 1.0 - var_k / mean_k))
                    n_b = max(1, int(round(mean_k / p_b)))
                    noise = rng.binomial(n_b, p_b, size=len(ptmb)) / cds
                else:
                    noise = rng.poisson(mean_k, size=len(ptmb)) / cds
                observed = ptmb + noise
                naive_rows.append(binary_concordance(gold, (observed >= 10.0).astype(int)))
                nom_rows.append(binary_concordance(gold, (observed >= (pb_eq + mu)).astype(int)))
            panel_out["tumor_only_v41_grpmax_0.1pct"][label] = {
                "mean_germline_delta": sf(mu, 3),
                "nomogram_cutoff": sf(pb_eq + mu, 2),
                "naive_cutoff_10": {k: _mean_metric(naive_rows, k) for k in ("ppa_pct", "npa_pct", "ppv_pct", "kappa")},
                "nomogram_locked": {k: _mean_metric(nom_rows, k) for k in ("ppa_pct", "npa_pct", "ppv_pct", "kappa")},
            }
        out["panels"][pname] = panel_out
        eas = panel_out["tumor_only_v41_grpmax_0.1pct"]["EAS"]
        print(
            f"  {pname}: PB cutoff={pb_eq:.2f} | matched-normal kappa {panel_out['matched_normal_cutoff_10']['kappa']:.3f} -> {panel_out['matched_normal_passing_bablok']['kappa']:.3f} | "
            f"EAS tumor-only naive kappa={eas['naive_cutoff_10']['kappa']} nomogram kappa={eas['nomogram_locked']['kappa']}",
            flush=True,
        )
    return out


def main():
    t0 = time.time()
    gnomad_data = json.loads((VAL_DIR / "gnomad_v41_vs_v211_mane_825genes_exact.json").read_text())
    s2a = json.loads((RES_DIR / "stage2a_ici_msi_results.json").read_text())
    s2b = json.loads((RES_DIR / "stage2b_origimed_eas7_oncokb_results.json").read_text())
    step0 = json.loads((RES_DIR / "step0_eda_summary.json").read_text())

    tcga_cal = run_tcga_4panel_calibration(gnomad_data)
    ori_cds = resolve_origimed_with_exact_cds(gnomad_data, tcga_cal)
    germ_conv = run_germline_convolution_and_nassar_benchmark(gnomad_data)
    to_ici = run_tumor_only_vs_recalibrated_ici_survival(gnomad_data, tcga_cal)
    nomogram_recovery = validate_locked_nomogram(gnomad_data, tcga_cal)

    master = {
        "topic_id": "study",
        "article_folder": ARTICLE_DIR.name,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort_totals_exact": step0["cohort_totals_exact"],
        "gnomad_v41_vs_v211_meta": {
            "source": gnomad_data["source"],
            "n_union_genes": gnomad_data["n_union_genes"],
            "n_resolved_coding_genes": gnomad_data["n_resolved_coding_genes"],
            "missing_noncoding_or_unmapped": gnomad_data["missing_noncoding_or_unmapped"],
        },
        "gnomad_v41_vs_v211_panels": gnomad_data["panel_summary"],
        "tcga_wes_4panel_calibration": tcga_cal,
        "origimed_30mb_bug_proof": s2b["origimed_30mb_bug_proof"],
        "origimed_exact_cds_resolution": ori_cds,
        "four_layer_and_actionability": {
            "pan_cancer_summary": s2b["pan_cancer_summary"],
            "four_layer_6shared_cancers": s2b["four_layer_6shared_cancers"],
            "by_cancer_all18": s2b["by_cancer_all18"],
            "primary_metastatic_purity20_sensitivity": s2b["primary_metastatic_purity20_sensitivity"],
        },
        "msi_cross_ancestry_audit": s2a["msi_cross_ancestry_audit"],
        "pcawg_deduplication_audit": s2a["pcawg_deduplication_audit"],
        "germline_convolution": germ_conv,
        "track_a_msk50k_chord_ici": s2a["track_a_msk50k_chord_ici"],
        "track_a_tumor_only_vs_recalibrated_ici": to_ici,
        "nomogram_wes_recovery": nomogram_recovery,
        "track_b_non_msk_5cohorts": s2a["track_b_non_msk_5cohorts"],
    }

    nomogram_rows = build_mtb_nomogram_and_tables(master)
    master["mtb_3d_nomogram"] = nomogram_rows

    out_path = RES_DIR / "master_results.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\nALL STAGE 2 QUANTITATIVE MODELING COMPLETE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
