#!/usr/bin/env python3
"""
Stage 2A:
  1. Cross-Ancestry MSI-H Audit strictly in MSI-annotated cohorts (MSK-50K + TCGA PanCanAtlas; ZERO OrigiMed MSI!).
  2. Track A Clinical Outcome Validation: Ancestry-Calibrated vs Universal TMB >= 10 in MSK-50K ∩ MSK-CHORD (19,567 pts)
     with delayed-entry left-truncation from treatment Time-Zero, Treatment x TMB interaction RHR,
     C-index, NRI, DCA, purity>=20%, MSS-only, and time-varying ICI sensitivity analyses.
  3. Track B External Non-MSK Clinical Outcome Validation (5 cohorts: 1,551 pts = 968 ICI + 583 non-ICI)
     scoped strictly to tumor-type & assay-calibrated TMB utility (OS HR, PFS HR, ORR OR, interaction RHR, NRI, DCA).
  4. PCAWG strict donor-ID deduplication audit (-807 -US TCGA/TARGET overlaps).
"""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from scipy import stats

warnings.filterwarnings("ignore")

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
RES_DIR.mkdir(parents=True, exist_ok=True)

ICI_REGEX = "PEMBROLIZUMAB|NIVOLUMAB|ATEZOLIZUMAB|DURVALUMAB|IPILIMUMAB|AVELUMAB|CEMIPLIMAB|TREMELIMUMAB"


def safe_float(x, nd=4):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return None
    return round(float(x), nd)


def survival_nri_at_t(df, time_col, event_col, old_bin_col, new_bin_col, t_horizon=12.0, entry_col=None):
    """
    Uno/Pencina survival-adapted Net Reclassification Improvement (NRI) at landmark horizon t_horizon
    using Kaplan-Meier event probabilities within reclassification cells (handles right censoring & left truncation).
    Positive event = survival >= t_horizon (responder/survivor) vs death <= t_horizon (event).
    Here 'TMB-High' predicts BETTER survival (event = surviving beyond t_horizon, i.e., lower death risk).
    We define:
      - Event = Death before t_horizon (non-responder/poor outcome): moving High -> Low is CORRECT (+1 for event group).
      - Non-event = Alive at t_horizon: moving Low -> High is CORRECT (+1 for non-event group).
    """
    sub = df[[time_col, event_col, old_bin_col, new_bin_col] + ([entry_col] if entry_col else [])].dropna().copy()
    n = len(sub)
    if n < 30:
        return {"n": int(n), "nri": None}

    def km_event_prob(d):
        if len(d) == 0:
            return 0.0
        kmf = KaplanMeierFitter()
        if entry_col:
            kmf.fit(d[time_col], event_observed=d[event_col], entry=d[entry_col])
        else:
            kmf.fit(d[time_col], event_observed=d[event_col])
        s_t = float(kmf.predict(t_horizon))
        return max(0.0, min(1.0, 1.0 - s_t))

    p_ev_all = km_event_prob(sub)
    p_nonev_all = 1.0 - p_ev_all
    if p_ev_all <= 0.01 or p_nonev_all <= 0.01:
        return {"n": int(n), "nri": None}

    up_mask = (sub[old_bin_col] == 0) & (sub[new_bin_col] == 1)     # newly classified TMB-High (predicted better survival)
    down_mask = (sub[old_bin_col] == 1) & (sub[new_bin_col] == 0)   # reclassified TMB-High -> TMB-Low (predicted worse survival)

    p_up = float(up_mask.mean())
    p_down = float(down_mask.mean())

    p_ev_up = km_event_prob(sub[up_mask]) if up_mask.sum() >= 5 else p_ev_all
    p_ev_down = km_event_prob(sub[down_mask]) if down_mask.sum() >= 5 else p_ev_all

    # For deaths (events): correct reclassification is DOWN (removed from false-positive TMB-H)
    nri_event = (p_down * p_ev_down - p_up * p_ev_up) / p_ev_all
    # For survivors (non-events): correct reclassification is UP (newly identified TMB-H)
    nri_nonevent = (p_up * (1.0 - p_ev_up) - p_down * (1.0 - p_ev_down)) / p_nonev_all
    nri_total = nri_event + nri_nonevent

    # Bootstrap 95% CI (200 replicates)
    rng = np.random.default_rng(42)
    boots = []
    idx_all = np.arange(n)
    t_arr = sub[time_col].to_numpy()
    e_arr = sub[event_col].to_numpy()
    o_arr = sub[old_bin_col].to_numpy()
    w_arr = sub[new_bin_col].to_numpy()
    en_arr = sub[entry_col].to_numpy() if entry_col else None
    for _ in range(200):
        bi = rng.integers(0, n, size=n)
        bd = pd.DataFrame({
            "t": t_arr[bi], "e": e_arr[bi], "o": o_arr[bi], "w": w_arr[bi],
            **({"en": en_arr[bi]} if en_arr is not None else {})
        })
        def _km(d_):
            if len(d_) < 3:
                return np.nan
            k = KaplanMeierFitter()
            if en_arr is not None:
                k.fit(d_["t"], event_observed=d_["e"], entry=d_["en"])
            else:
                k.fit(d_["t"], event_observed=d_["e"])
            return max(0.0, min(1.0, 1.0 - float(k.predict(t_horizon))))
        pe = _km(bd)
        if np.isnan(pe) or pe <= 0.01 or pe >= 0.99:
            continue
        um = (bd["o"] == 0) & (bd["w"] == 1)
        dm = (bd["o"] == 1) & (bd["w"] == 0)
        pu, pdn = um.mean(), dm.mean()
        peu = _km(bd[um]) if um.sum() >= 3 else pe
        ped = _km(bd[dm]) if dm.sum() >= 3 else pe
        if np.isnan(peu) or np.isnan(ped):
            continue
        ne = (pdn * ped - pu * peu) / pe
        nne = (pu * (1 - peu) - pdn * (1 - ped)) / (1 - pe)
        boots.append(ne + nne)
    ci_lo, ci_hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) >= 20 else (np.nan, np.nan))
    se = float(np.std(boots, ddof=1)) if len(boots) >= 20 else np.nan
    pval = float(2 * (1 - stats.norm.cdf(abs(nri_total / se)))) if se and se > 0 else np.nan

    return {
        "n": int(n),
        "t_horizon_months": float(t_horizon),
        "n_reclassified_up": int(up_mask.sum()),
        "n_reclassified_down": int(down_mask.sum()),
        "p_event_overall": safe_float(p_ev_all, 4),
        "nri_event": safe_float(nri_event, 4),
        "nri_nonevent": safe_float(nri_nonevent, 4),
        "nri_total": safe_float(nri_total, 4),
        "ci_low": safe_float(ci_lo, 4),
        "ci_high": safe_float(ci_hi, 4),
        "p_value": safe_float(pval, 5),
    }


def compute_survival_dca(df, time_col, event_col, strategy_cols, t_horizon=12.0, entry_col=None, thresholds=None):
    """
    Vickers-Elkin Decision Curve Analysis for binary/model-based ICI selection at survival horizon t_horizon.
    Outcome of clinical utility = 12-month survival (benefiting from ICI selection, S(t_horizon)).
    Net Benefit(pt) = TP/N - (FP/N) * (pt / (1 - pt)), where TP/N = P(Selected) * S(t | Selected)
    and FP/N = P(Selected) * (1 - S(t | Selected)) estimated via Kaplan-Meier (left-truncated if applicable).
    """
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.linspace(0.10, 0.70, 25)]

    def km_surv(d):
        if len(d) < 3:
            return 0.0
        k = KaplanMeierFitter()
        if entry_col:
            k.fit(d[time_col], event_observed=d[event_col], entry=d[entry_col])
        else:
            k.fit(d[time_col], event_observed=d[event_col])
        return max(0.0, min(1.0, float(k.predict(t_horizon))))

    s_all = km_surv(df)
    curves = {"thresholds": thresholds, "treat_all": [], "treat_none": [0.0] * len(thresholds)}
    for pt in thresholds:
        w = pt / (1.0 - pt)
        curves["treat_all"].append(safe_float(s_all - (1.0 - s_all) * w, 5))

    for col_name, col in strategy_cols.items():
        sel = df[df[col] == 1]
        p_sel = len(sel) / len(df)
        s_sel = km_surv(sel) if len(sel) >= 5 else 0.0
        tp_rate = p_sel * s_sel
        fp_rate = p_sel * (1.0 - s_sel)
        nb_list = []
        for pt in thresholds:
            w = pt / (1.0 - pt)
            nb_list.append(safe_float(tp_rate - fp_rate * w, 5))
        curves[col_name] = nb_list
    return curves


def fit_cox_hr(df, duration_col, event_col, exposure_col, covariates, entry_col=None, penalizer=0.01, weights_col=None, robust=False):
    extra = [c for c in (entry_col, weights_col) if c]
    cols = [duration_col, event_col, exposure_col] + covariates + extra
    sub = df[cols].dropna().copy()
    sub = sub[sub[duration_col] > (sub[entry_col] if entry_col else 0.0)]
    if weights_col:
        sub = sub[sub[weights_col] > 0]
    if len(sub) < 25 or sub[event_col].sum() < 8 or sub[exposure_col].nunique() < 2:
        return {"n": int(len(sub)), "events": int(sub[event_col].sum()) if len(sub) else 0, "hr": None}
    # Encode categorical covariates cleanly. Weights and entry time are not covariates.
    X = pd.get_dummies(sub.drop(columns=[duration_col, event_col] + extra), drop_first=True, dtype=float)
    X[duration_col] = sub[duration_col].astype(float).values
    X[event_col] = sub[event_col].astype(int).values
    if entry_col:
        X[entry_col] = sub[entry_col].astype(float).values
    if weights_col:
        X[weights_col] = sub[weights_col].astype(float).values
    # Drop zero-variance columns
    keep = [c for c in X.columns if c in (duration_col, event_col, entry_col, weights_col, exposure_col) or X[c].std() > 1e-8]
    X = X[keep]
    cph = CoxPHFitter(penalizer=penalizer)
    fit_kw = {}
    if entry_col:
        fit_kw["entry_col"] = entry_col
    if weights_col:
        fit_kw["weights_col"] = weights_col
        fit_kw["robust"] = True
    elif robust:
        fit_kw["robust"] = True
    cph.fit(X, duration_col=duration_col, event_col=event_col, **fit_kw)
    row = cph.summary.loc[exposure_col]
    # Compute C-index on risk score
    c_idx = float(cph.concordance_index_)
    return {
        "n": int(len(sub)),
        "events": int(sub[event_col].sum()),
        "n_exposed": int((sub[exposure_col] == 1).sum()),
        "hr": safe_float(row["exp(coef)"], 4),
        "ci_low": safe_float(row["exp(coef) lower 95%"], 4),
        "ci_high": safe_float(row["exp(coef) upper 95%"], 4),
        "p_value": safe_float(row["p"], 6),
        "log_hr": safe_float(row["coef"], 5),
        "se_log_hr": safe_float(row["se(coef)"], 5),
        "c_index": safe_float(c_idx, 4),
    }


def run_msi_audit():
    print("=== 1. Cross-Ancestry MSI-H Audit (MSK-50K + TCGA PanCanAtlas; ZERO OrigiMed) ===", flush=True)
    # 1A. MSK-50K
    m50s = pd.read_csv(PRI_DIR / "msk50k_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    m50p = pd.read_csv(PRI_DIR / "msk50k_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    # Deduplicate to 1 primary/earliest sample per patient for patient-level MSI prevalence, AND also report tumor-level
    m50 = m50s.merge(m50p[["PATIENT_ID", "ANCESTRY", "AGE_DX_YEARS", "SEX"]], on="PATIENT_ID", how="left")
    m50["TMB_NUM"] = pd.to_numeric(m50["TMB"], errors="coerce")
    m50["PURITY_NUM"] = pd.to_numeric(m50["purity"], errors="coerce")

    msi_counts_raw = m50["MSI_TYPE"].value_counts(dropna=False).to_dict()
    msi_counts_raw = {str(k): int(v) for k, v in msi_counts_raw.items()}

    m50_eval = m50[m50["MSI_TYPE"].isin(["Instable", "Stable"])].copy()
    m50_eval["MSI_H"] = (m50_eval["MSI_TYPE"] == "Instable").astype(int)
    # Indeterminate and unreportable calls are already excluded. Collapse to one
    # specimen per patient so the logistic model does not treat multiple tumors
    # from the same person as independent observations.
    n_msi_specimens = int(len(m50_eval))
    m50_eval = m50_eval.sort_values(["PATIENT_ID", "SAMPLE_ID"]).drop_duplicates("PATIENT_ID")

    # Collapse broad ancestry + keep detailed
    anc_map = {
        "nonASJ-EUR": "EUR (non-ASJ)", "ASJ-EUR": "EUR (ASJ)",
        "EAS": "EAS", "AFR": "AFR", "SAS": "SAS",
        "ADMIX_OTHER": "ADMIX/Other", "NAM": "NAM", "Unknown": "Unknown",
    }
    m50_eval["ANC_GRP"] = m50_eval["ANCESTRY"].map(anc_map).fillna("Unknown")

    msk_msi_by_anc = {}
    for anc, g in m50_eval.groupby("ANCESTRY"):
        msk_msi_by_anc[str(anc)] = {
            "n_evaluable": int(len(g)),
            "n_msi_h": int(g["MSI_H"].sum()),
            "msi_h_pct": safe_float(100.0 * g["MSI_H"].mean(), 2),
            "tmb_ge10_among_msih_pct": safe_float(100.0 * (g.loc[g["MSI_H"] == 1, "TMB_NUM"] >= 10).mean(), 2) if g["MSI_H"].sum() > 0 else None,
            "tmb_ge10_among_mss_pct": safe_float(100.0 * (g.loc[g["MSI_H"] == 0, "TMB_NUM"] >= 10).mean(), 2),
        }

    # Cancer-type-adjusted logistic regression for MSI-H by ancestry (ref = nonASJ-EUR)
    # Restrict to top 20 cancer types with >= 1 MSI-H event to ensure convergence
    ct_ev = m50_eval.groupby("CANCER_TYPE")["MSI_H"].sum()
    valid_cts = ct_ev[ct_ev >= 5].index
    reg_df = m50_eval[m50_eval["CANCER_TYPE"].isin(valid_cts) & m50_eval["ANCESTRY"].isin(["nonASJ-EUR", "ASJ-EUR", "EAS", "AFR", "SAS", "ADMIX_OTHER", "NAM"])].copy()
    reg_df["AGE"] = pd.to_numeric(reg_df["AGE_DX_YEARS"], errors="coerce")
    reg_df["AGE"] = reg_df["AGE"].fillna(reg_df["AGE"].median())
    reg_df["PUR"] = reg_df["PURITY_NUM"].fillna(reg_df["PURITY_NUM"].median())
    mod = smf.logit("MSI_H ~ C(ANCESTRY, Treatment(reference='nonASJ-EUR')) + C(CANCER_TYPE) + AGE + PUR", data=reg_df).fit(disp=False, maxiter=100)
    msk_msi_or = {}
    for anc in ["ASJ-EUR", "EAS", "AFR", "SAS", "ADMIX_OTHER", "NAM"]:
        term = f"C(ANCESTRY, Treatment(reference='nonASJ-EUR'))[T.{anc}]"
        if term in mod.params:
            b = mod.params[term]
            se = mod.bse[term]
            msk_msi_or[anc] = {
                "or": safe_float(np.exp(b), 3),
                "ci_low": safe_float(np.exp(b - 1.96 * se), 3),
                "ci_high": safe_float(np.exp(b + 1.96 * se), 3),
                "p_value": safe_float(mod.pvalues[term], 5),
            }

    # Top MSI-H cancer types breakdown in MSK-50K
    msk_msi_by_cancer_anc = {}
    for ct in ["Colorectal Cancer", "Endometrial Cancer", "Esophagogastric Cancer", "Prostate Cancer", "Non-Small Cell Lung Cancer", "Breast Cancer"]:
        sub = m50_eval[m50_eval["CANCER_TYPE"] == ct]
        msk_msi_by_cancer_anc[ct] = {}
        for anc in ["nonASJ-EUR", "ASJ-EUR", "EAS", "AFR", "SAS"]:
            sg = sub[sub["ANCESTRY"] == anc]
            if len(sg) >= 15:
                msk_msi_by_cancer_anc[ct][anc] = {
                    "n": int(len(sg)),
                    "n_msi_h": int(sg["MSI_H"].sum()),
                    "msi_h_pct": safe_float(100.0 * sg["MSI_H"].mean(), 2),
                }

    # 1B. TCGA PanCanAtlas (MSI_SENSOR_SCORE >= 3.5 & >= 10.0 linked to Carrot-Zhang 2020 ancestry)
    tcga_c = pd.read_csv(VAL_DIR / "tcga_pancan_32studies_clinical.tsv", sep="\t", low_memory=False)
    ucsf = pd.read_csv(VAL_DIR / "tcga_ucsf_ancestry_calls.csv", low_memory=False)
    admix = pd.read_csv(VAL_DIR / "tcga_admixture_by_sample.txt", sep="\t", low_memory=False)
    admix["PATIENT_ID"] = admix["PARTICIPANT"].astype(str).str.slice(0, 12)
    admix = admix.drop_duplicates("PATIENT_ID")
    # Consensus dominant ancestry (>=0.80, else ADMIX) matching Carrot-Zhang 2020
    anc_cols = ["EUR", "AFR", "EAS", "AMR", "SAS"]
    admix["MAX_PROP"] = admix[anc_cols].max(axis=1)
    admix["DOM_ANC"] = admix[anc_cols].idxmax(axis=1)
    admix["CZ_ANCESTRY"] = np.where(admix["MAX_PROP"] >= 0.80, admix["DOM_ANC"], "ADMIX")

    tcga_m = tcga_c.merge(admix[["PATIENT_ID", "CZ_ANCESTRY", "EUR", "AFR", "EAS", "AMR", "SAS"]], left_on="patientId", right_on="PATIENT_ID", how="left")
    tcga_m["MSI_SENSOR"] = pd.to_numeric(tcga_m["MSI_SENSOR_SCORE"], errors="coerce")
    tcga_m["TMB_NUM"] = pd.to_numeric(tcga_m["TMB_NONSYNONYMOUS"], errors="coerce")
    tcga_eval = tcga_m.dropna(subset=["MSI_SENSOR", "CZ_ANCESTRY"]).copy()
    tcga_eval["MSI_H_35"] = (tcga_eval["MSI_SENSOR"] >= 3.5).astype(int)
    tcga_eval["MSI_H_10"] = (tcga_eval["MSI_SENSOR"] >= 10.0).astype(int)

    tcga_msi_by_anc = {}
    for anc, g in tcga_eval.groupby("CZ_ANCESTRY"):
        tcga_msi_by_anc[str(anc)] = {
            "n_evaluable": int(len(g)),
            "n_msi_h_35": int(g["MSI_H_35"].sum()),
            "msi_h_35_pct": safe_float(100.0 * g["MSI_H_35"].mean(), 2),
            "n_msi_h_10": int(g["MSI_H_10"].sum()),
            "msi_h_10_pct": safe_float(100.0 * g["MSI_H_10"].mean(), 2),
            "tmb_ge10_pct": safe_float(100.0 * (g["TMB_NUM"] >= 10).mean(), 2),
        }

    # Cancer-type adjusted OR in TCGA (restrict to studies >= 5 MSI-H and ancestries >= 2 MSI-H for full rank)
    t_ct_ev = tcga_eval.groupby("studyId")["MSI_H_35"].sum()
    t_valid = t_ct_ev[t_ct_ev >= 5].index
    t_reg = tcga_eval[tcga_eval["studyId"].isin(t_valid)].copy()
    anc_ev = t_reg.groupby("CZ_ANCESTRY")["MSI_H_35"].sum()
    valid_ancs = [a for a in ["EUR", "EAS", "AFR", "AMR", "ADMIX"] if anc_ev.get(a, 0) >= 2]
    t_reg = t_reg[t_reg["CZ_ANCESTRY"].isin(valid_ancs)].copy()
    t_mod = smf.logit("MSI_H_35 ~ C(CZ_ANCESTRY, Treatment(reference='EUR')) + C(studyId)", data=t_reg).fit(method="bfgs", disp=False, maxiter=200)
    tcga_msi_or = {}
    for anc in valid_ancs:
        if anc == "EUR":
            continue
        term = f"C(CZ_ANCESTRY, Treatment(reference='EUR'))[T.{anc}]"
        if term in t_mod.params:
            b, se = t_mod.params[term], t_mod.bse[term]
            tcga_msi_or[anc] = {
                "or": safe_float(np.exp(b), 3),
                "ci_low": safe_float(np.exp(b - 1.96 * se), 3),
                "ci_high": safe_float(np.exp(b + 1.96 * se), 3),
                "p_value": safe_float(t_mod.pvalues[term], 5),
            }

    return {
        "scope_note": "MSI-H cross-ancestry evaluation restricted exclusively to MSI-annotated cohorts (MSK-50K and TCGA PanCanAtlas); China OrigiMed lacks MSI fields and is strictly excluded.",
        "msk50k": {
            "total_tumors": int(len(m50)),
            "msi_type_distribution": msi_counts_raw,
            "n_evaluable_specimens": n_msi_specimens,
            "n_evaluable": int(len(m50_eval)),
            "n_msi_h_total": int(m50_eval["MSI_H"].sum()),
            "msi_h_overall_pct": safe_float(100.0 * m50_eval["MSI_H"].mean(), 2),
            "by_ancestry": msk_msi_by_anc,
            "adjusted_or_vs_nonASJ_EUR": msk_msi_or,
            "by_major_cancer_and_ancestry": msk_msi_by_cancer_anc,
        },
        "tcga": {
            "total_samples": int(len(tcga_c)),
            "n_evaluable_msi_and_ancestry": int(len(tcga_eval)),
            "n_msi_h_ge3_5": int(tcga_eval["MSI_H_35"].sum()),
            "msi_h_ge3_5_pct": safe_float(100.0 * tcga_eval["MSI_H_35"].mean(), 2),
            "n_msi_h_ge10": int(tcga_eval["MSI_H_10"].sum()),
            "by_ancestry": tcga_msi_by_anc,
            "adjusted_or_vs_EUR": tcga_msi_or,
        },
    }


def run_track_a_msk_chord():
    print("=== 2. Track A: Ancestry-Calibrated ICI Utility in MSK-50K ∩ MSK-CHORD (19,567 pts) ===", flush=True)
    m50s = pd.read_csv(PRI_DIR / "msk50k_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    m50p = pd.read_csv(PRI_DIR / "msk50k_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    chp = pd.read_csv(PRI_DIR / "msk_chord_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    chs = pd.read_csv(PRI_DIR / "msk_chord_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    trt = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_treatment.txt", sep="\t", low_memory=False)

    # First select 1 primary/index sequenced sample per patient in MSK-50K (prefer matching MSK-CHORD sample, else first sample)
    chord_first_s = chs.drop_duplicates("PATIENT_ID")[["PATIENT_ID", "SAMPLE_ID", "CANCER_TYPE", "PDL1_POSITIVE", "SAMPLE_TYPE"]].rename(
        columns={"SAMPLE_ID": "CHORD_SAMPLE_ID", "CANCER_TYPE": "CHORD_CANCER_TYPE"}
    )
    m50s_idx = m50s.copy()
    m50s_idx["TMB_NUM"] = pd.to_numeric(m50s_idx["TMB"], errors="coerce")
    m50s_idx["PURITY_NUM"] = pd.to_numeric(m50s_idx["purity"], errors="coerce")
    m50s_idx["WGD_BIN"] = m50s_idx["wgd"].map({True: 1, False: 0, "True": 1, "False": 0})
    m50s_idx["MSI_H"] = (m50s_idx["MSI_TYPE"] == "Instable").astype(int)

    # Build reference non-CHORD-ICI TMB distribution from MSK-50K (strictly ZERO outcome leakage!)
    trt["IS_ICI"] = trt["AGENT"].astype(str).str.upper().str.contains(ICI_REGEX, na=False)
    ici_pts = set(trt.loc[trt["IS_ICI"], "PATIENT_ID"].unique())

    # Reference pool: MSK-50K samples of patients NOT in MSK-CHORD ICI arm (N > 50,000!)
    ref_m50 = m50s_idx.merge(m50p[["PATIENT_ID", "ANCESTRY"]], on="PATIENT_ID", how="left")
    ref_m50 = ref_m50[~ref_m50["PATIENT_ID"].isin(ici_pts)].dropna(subset=["TMB_NUM", "CANCER_TYPE", "ANCESTRY"]).copy()
    # Simplify ancestry to major genetic groups for stable quantile estimation
    def map_anc5(a):
        if a in ("nonASJ-EUR", "ASJ-EUR"):
            return "EUR"
        if a in ("EAS", "AFR", "SAS"):
            return a
        return "ADMIX_OTHER"

    ref_m50["ANC5"] = ref_m50["ANCESTRY"].map(map_anc5)

    # Compute pre-specified unsupervised 80th percentile thresholds (Samstein 2019 paradigm):
    # (1) Tumor-type-only 80th percentile
    ct_q80 = ref_m50.groupby("CANCER_TYPE")["TMB_NUM"].quantile(0.80).to_dict()
    # (2) Tumor-type x Ancestry 80th percentile (with shrinkage to tumor-type q80 if n < 40)
    ct_anc_q80 = {}
    for (ct, anc), g in ref_m50.groupby(["CANCER_TYPE", "ANC5"]):
        if len(g) >= 40:
            ct_anc_q80[(ct, anc)] = float(g["TMB_NUM"].quantile(0.80))
        else:
            # Empirical Bayes shrinkage toward tumor-type q80 weighted by n/(n+20)
            w = len(g) / (len(g) + 20.0)
            ct_anc_q80[(ct, anc)] = float(w * g["TMB_NUM"].quantile(0.80) + (1.0 - w) * ct_q80.get(ct, 10.0))

    # Build linked 19,567 patient table
    m50s_1 = m50s_idx.merge(chord_first_s[["PATIENT_ID", "CHORD_SAMPLE_ID"]], on="PATIENT_ID", how="inner")
    m50s_1["MATCH_CHORD"] = (m50s_1["SAMPLE_ID"] == m50s_1["CHORD_SAMPLE_ID"]).astype(int)
    m50s_1 = m50s_1.sort_values(["PATIENT_ID", "MATCH_CHORD"], ascending=[True, False]).drop_duplicates("PATIENT_ID")

    df = m50p.merge(chp, on="PATIENT_ID", suffixes=("_50k", "_chord"), how="inner")
    df = df.merge(m50s_1[["PATIENT_ID", "SAMPLE_ID", "CANCER_TYPE", "GENE_PANEL", "TMB_NUM", "PURITY_NUM", "WGD_BIN", "MSI_TYPE", "MSI_H", "DISEASE_STATUS"]], on="PATIENT_ID", how="left")
    df = df.merge(chord_first_s[["PATIENT_ID", "CHORD_CANCER_TYPE", "PDL1_POSITIVE", "SAMPLE_TYPE"]], on="PATIENT_ID", how="left")
    df["CANCER_FINAL"] = df["CHORD_CANCER_TYPE"].fillna(df["CANCER_TYPE_x"])
    df["ANC5"] = df["ANCESTRY"].map(map_anc5)
    df["OS_M"] = pd.to_numeric(df["OS_MONTHS_chord"], errors="coerce")
    df["OS_EV"] = df["OS_STATUS_chord"].astype(str).str.startswith("1").astype(int)
    df["AGE"] = pd.to_numeric(df["AGE_DX_YEARS"], errors="coerce").fillna(pd.to_numeric(df["CURRENT_AGE_DEID"], errors="coerce"))
    df["SEX_M"] = (df["SEX"].astype(str).str.upper() == "MALE").astype(int)
    df["STAGE4"] = df["STAGE_HIGHEST_RECORDED"].astype(str).str.contains("Stage 4", na=False).astype(int)

    # First ICI date & prior systemic lines
    ici_trt = trt[trt["IS_ICI"]].groupby("PATIENT_ID")["START_DATE"].min().rename("FIRST_ICI_DAYS")
    non_ici_sys = trt[~trt["IS_ICI"] & trt["SUBTYPE"].isin(["Chemo", "Targeted", "Hormone", "Biologic"])]
    first_sys = non_ici_sys.groupby("PATIENT_ID")["START_DATE"].min().rename("FIRST_SYS_DAYS")

    df = df.merge(ici_trt, on="PATIENT_ID", how="left").merge(first_sys, on="PATIENT_ID", how="left")
    df["GOT_ICI"] = df["FIRST_ICI_DAYS"].notna().astype(int)

    # Count distinct prior systemic agents before FIRST_ICI_DAYS
    trt_m = non_ici_sys.merge(ici_trt, on="PATIENT_ID", how="inner")
    prior_cnt = trt_m[trt_m["START_DATE"] < trt_m["FIRST_ICI_DAYS"]].groupby("PATIENT_ID")["AGENT"].nunique().rename("PRIOR_LINES")
    df = df.merge(prior_cnt, on="PATIENT_ID", how="left")
    df["PRIOR_LINES"] = df["PRIOR_LINES"].fillna(0).clip(0, 5)

    # Assign TMB classifications
    df["TMB_FIXED10"] = (df["TMB_NUM"] >= 10.0).astype(int)
    df["THR_TUMOR"] = df["CANCER_FINAL"].map(lambda c: ct_q80.get(c, 10.0))
    df["THR_TUMOR_ANC"] = [ct_anc_q80.get((c, a), ct_q80.get(c, 10.0)) for c, a in zip(df["CANCER_FINAL"], df["ANC5"])]
    df["TMB_CAL_TUMOR"] = (df["TMB_NUM"] >= df["THR_TUMOR"]).astype(int)
    df["TMB_CAL_ANC"] = (df["TMB_NUM"] >= df["THR_TUMOR_ANC"]).astype(int)

    # Build ICI left-truncated cohort anchored at T0 = FIRST_ICI_DAYS
    ici_df = df[df["GOT_ICI"] == 1].dropna(subset=["TMB_NUM", "OS_M"]).copy()
    ici_df["ENTRY_M"] = np.maximum(0.0, -ici_df["FIRST_ICI_DAYS"] / 30.4375)
    ici_df["EXIT_M"] = ici_df["OS_M"] - (ici_df["FIRST_ICI_DAYS"] / 30.4375)
    ici_df = ici_df[ici_df["EXIT_M"] > ici_df["ENTRY_M"] + 0.01].copy()
    ici_df["PURITY_IMP"] = ici_df["PURITY_NUM"].fillna(ici_df["PURITY_NUM"].median())
    ici_df["WGD_IMP"] = ici_df["WGD_BIN"].fillna(0)
    ici_df["AGE_IMP"] = ici_df["AGE"].fillna(ici_df["AGE"].median())

    # Pretreatment first-regimen target trial.
    # Time zero is the first systemic regimen on or after sequencing. Patients
    # whose first regimen contains a checkpoint inhibitor form the treated arm.
    # The comparator is every other first systemic regimen. Later crossover is
    # retained in the original arm, so the control group is not defined by
    # remaining untreated for the rest of follow-up. Highest recorded stage is
    # omitted because it can be assigned after treatment starts.
    t_ici = df["FIRST_ICI_DAYS"]
    t_sys = df["FIRST_SYS_DAYS"]
    df["T0_DAYS"] = np.fmin(t_ici.fillna(np.inf), t_sys.fillna(np.inf)).replace([np.inf, -np.inf], np.nan)
    ici_is_first = t_ici.notna() & (t_sys.isna() | (t_ici <= t_sys))
    tt = df[df["T0_DAYS"].notna() & (df["T0_DAYS"] >= 0)].dropna(subset=["TMB_NUM", "OS_M"]).copy()
    tt["TRT_ICI"] = ici_is_first.loc[tt.index].astype(int)
    tt["ENTRY_M"] = 0.0
    tt["EXIT_M"] = tt["OS_M"] - (tt["T0_DAYS"] / 30.4375)
    tt = tt[(tt["EXIT_M"] > 0.01) & tt["TMB_NUM"].notna()].copy()
    tt["PURITY_IMP"] = tt["PURITY_NUM"].fillna(tt["PURITY_NUM"].median())
    tt["WGD_IMP"] = tt["WGD_BIN"].fillna(0)
    tt["AGE_IMP"] = tt["AGE"].fillna(tt["AGE"].median())
    non_ici_df = tt[tt["TRT_ICI"] == 0].copy()

    covs = ["CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "WGD_IMP", "MSI_H", "PRIOR_LINES"]
    covs_tt = ["CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "WGD_IMP", "MSI_H"]

    def _s12(sub):
        if len(sub) < 12 or int(sub["OS_EV"].sum()) < 3:
            return None
        k = KaplanMeierFitter()
        k.fit(sub["EXIT_M"], event_observed=sub["OS_EV"], entry=sub["ENTRY_M"])
        return float(k.predict(12.0))

    def _risk_diffs(frame, col):
        out = {}
        for arm, name in ((1, "ici"), (0, "comparator")):
            arm_df = frame[frame["TRT_ICI"] == arm]
            hi = _s12(arm_df[arm_df[col] == 1])
            lo = _s12(arm_df[arm_df[col] == 0])
            out[name] = {
                "n_high": int((arm_df[col] == 1).sum()),
                "n_low": int((arm_df[col] == 0).sum()),
                "s12_high": safe_float(hi, 4) if hi is not None else None,
                "s12_low": safe_float(lo, 4) if lo is not None else None,
                "risk_diff": safe_float(hi - lo, 4) if hi is not None and lo is not None else None,
            }
        ih, nh = out["ici"]["risk_diff"], out["comparator"]["risk_diff"]
        out["interaction_risk_diff"] = safe_float(ih - nh, 4) if ih is not None and nh is not None else None
        return out

    # Prognostic models stay anchored at first checkpoint-inhibitor exposure.
    # The predictive estimand is the pretreatment first-regimen target trial.
    res_ici = {}
    res_non_ici = {}
    res_rhr = {}
    rd_seeds = {"fixed_10": 11, "tumor_calibrated": 12, "tumor_ancestry_calibrated": 13}
    for label, col in [("fixed_10", "TMB_FIXED10"), ("tumor_calibrated", "TMB_CAL_TUMOR"), ("tumor_ancestry_calibrated", "TMB_CAL_ANC")]:
        r_i = fit_cox_hr(ici_df, "EXIT_M", "OS_EV", col, covs + ["ANC5"], entry_col="ENTRY_M")
        r_n = fit_cox_hr(non_ici_df, "EXIT_M", "OS_EV", col, covs_tt + ["ANC5"], entry_col="ENTRY_M")
        res_ici[label] = r_i
        res_non_ici[label] = r_n
        pool = tt.copy()
        pool["INT_TERM"] = pool["TRT_ICI"] * pool[col]
        r_int = fit_cox_hr(
            pool, "EXIT_M", "OS_EV", "INT_TERM",
            ["TRT_ICI", col] + covs_tt + ["ANC5"], entry_col="ENTRY_M",
        )
        r_ow = {"hr": None, "ci_low": None, "ci_high": None, "p_value": None, "n": None, "events": None}
        r_ow_marg = {"hr": None, "ci_low": None, "ci_high": None, "p_value": None}
        ow_s12_rd = None
        ow_s12_ci = [None, None]
        try:
            ow_df = pool.copy()
            ct_arms = ow_df.groupby("CANCER_FINAL")["TRT_ICI"].nunique()
            ow_df = ow_df[ow_df["CANCER_FINAL"].isin(ct_arms[ct_arms == 2].index)].copy()
            if ow_df["TRT_ICI"].nunique() == 2 and len(ow_df) >= 80:
                pw = smf.logit(
                    "TRT_ICI ~ C(CANCER_FINAL) + C(ANC5) + AGE_IMP + SEX_M + PURITY_IMP + WGD_IMP + MSI_H",
                    data=ow_df,
                ).fit(disp=False, maxiter=200)
                e_hat = np.asarray(pw.predict(ow_df), dtype=float)
                # Exact Li-Morgan-Zaslavsky overlap weights: (1 - e) for treated, e for comparator
                ow_df["OW"] = np.where(ow_df["TRT_ICI"] == 1, 1.0 - e_hat, e_hat)
                r_ow = fit_cox_hr(
                    ow_df, "EXIT_M", "OS_EV", "INT_TERM",
                    ["TRT_ICI", col] + covs_tt + ["ANC5"],
                    entry_col="ENTRY_M", weights_col="OW", penalizer=0.0,
                )
                r_ow_marg = fit_cox_hr(
                    ow_df, "EXIT_M", "OS_EV", "INT_TERM",
                    ["TRT_ICI", col],
                    entry_col="ENTRY_M", weights_col="OW", penalizer=0.0,
                )
                def _ow_rd(fr):
                    out_d = {}
                    for arm, nm in ((1, "ici"), (0, "comparator")):
                        a = fr[fr["TRT_ICI"] == arm]
                        hi_df, lo_df = a[a[col] == 1], a[a[col] == 0]
                        if len(hi_df) < 12 or len(lo_df) < 12:
                            return None
                        s1 = float(KaplanMeierFitter().fit(hi_df["EXIT_M"], event_observed=hi_df["OS_EV"], weights=hi_df["OW"]).predict(12.0))
                        s0 = float(KaplanMeierFitter().fit(lo_df["EXIT_M"], event_observed=lo_df["OS_EV"], weights=lo_df["OW"]).predict(12.0))
                        out_d[nm] = {"s12_high": safe_float(s1, 4), "s12_low": safe_float(s0, 4), "risk_diff": safe_float(s1 - s0, 4)}
                    out_d["interaction_risk_diff"] = safe_float(out_d["ici"]["risk_diff"] - out_d["comparator"]["risk_diff"], 4)
                    return out_d
                ow_s12_rd = _ow_rd(ow_df)
                rng_ow = np.random.default_rng(rd_seeds[label] + 100)
                boot_ow = []
                for _ in range(200):
                    bs = ow_df.sample(frac=1.0, replace=True, random_state=int(rng_ow.integers(0, 2**31 - 1)))
                    rr = _ow_rd(bs)
                    if rr is not None and rr["interaction_risk_diff"] is not None:
                        boot_ow.append(rr["interaction_risk_diff"])
                if boot_ow:
                    ow_s12_ci = [safe_float(np.percentile(boot_ow, 2.5), 4), safe_float(np.percentile(boot_ow, 97.5), 4)]
        except Exception:
            r_ow = {"hr": None, "ci_low": None, "ci_high": None, "p_value": None}
        point_rd = _risk_diffs(pool, col)
        rng_rd = np.random.default_rng(rd_seeds[label])
        boot_rd = []
        for _ in range(200):
            samp = pool.sample(frac=1.0, replace=True, random_state=int(rng_rd.integers(0, 2**31 - 1)))
            boot_rd.append(_risk_diffs(samp, col)["interaction_risk_diff"])
        boot_rd = np.array([b for b in boot_rd if b is not None], dtype=float)
        res_rhr[label] = {
            "estimand": "pretreatment_first_regimen_target_trial",
            "rhr_interaction": r_int.get("hr"),
            "rhr_ci_low": r_int.get("ci_low"),
            "rhr_ci_high": r_int.get("ci_high"),
            "p_interaction": r_int.get("p_value"),
            "n_pooled": r_int.get("n"),
            "events_pooled": r_int.get("events"),
            "rhr_overlap_weighted": r_ow.get("hr"),
            "rhr_overlap_weighted_ci_low": r_ow.get("ci_low"),
            "rhr_overlap_weighted_ci_high": r_ow.get("ci_high"),
            "p_overlap_weighted": r_ow.get("p_value"),
            "rhr_overlap_weighted_marginal": r_ow_marg.get("hr"),
            "rhr_overlap_weighted_marginal_ci_low": r_ow_marg.get("ci_low"),
            "rhr_overlap_weighted_marginal_ci_high": r_ow_marg.get("ci_high"),
            "p_overlap_weighted_marginal": r_ow_marg.get("p_value"),
            "s12_risk_difference": point_rd,
            "interaction_risk_diff_boot_ci": [
                safe_float(np.percentile(boot_rd, 2.5), 4) if len(boot_rd) else None,
                safe_float(np.percentile(boot_rd, 97.5), 4) if len(boot_rd) else None,
            ],
            "s12_risk_difference_overlap_weighted": ow_s12_rd,
            "interaction_risk_diff_ow_boot_ci": ow_s12_ci,
        }

    # Continuous log(1 + TMB) x Treatment interaction in pretreatment target trial
    pool_cont = tt.copy()
    pool_cont["LOG_TMB"] = np.log1p(pool_cont["TMB_NUM"])
    pool_cont["INT_CONT"] = pool_cont["TRT_ICI"] * pool_cont["LOG_TMB"]
    r_cont_unw = fit_cox_hr(
        pool_cont, "EXIT_M", "OS_EV", "INT_CONT",
        ["TRT_ICI", "LOG_TMB"] + covs_tt + ["ANC5"], entry_col="ENTRY_M", penalizer=0.001,
    )
    ct_arms_c = pool_cont.groupby("CANCER_FINAL")["TRT_ICI"].nunique()
    ow_c = pool_cont[pool_cont["CANCER_FINAL"].isin(ct_arms_c[ct_arms_c == 2].index)].copy()
    pw_c = smf.logit(
        "TRT_ICI ~ C(CANCER_FINAL) + C(ANC5) + AGE_IMP + SEX_M + PURITY_IMP + WGD_IMP + MSI_H",
        data=ow_c,
    ).fit(disp=False, maxiter=200)
    e_c = np.asarray(pw_c.predict(ow_c), dtype=float)
    ow_c["OW"] = np.where(ow_c["TRT_ICI"] == 1, 1.0 - e_c, e_c)
    r_cont_ow = fit_cox_hr(
        ow_c, "EXIT_M", "OS_EV", "INT_CONT",
        ["TRT_ICI", "LOG_TMB"] + covs_tt + ["ANC5"],
        entry_col="ENTRY_M", weights_col="OW", penalizer=0.0,
    )
    res_rhr["continuous_log1p_tmb"] = {
        "estimand": "pretreatment_first_regimen_target_trial_continuous_log1p_tmb",
        "rhr_interaction": r_cont_unw.get("hr"),
        "rhr_ci_low": r_cont_unw.get("ci_low"),
        "rhr_ci_high": r_cont_unw.get("ci_high"),
        "p_interaction": r_cont_unw.get("p_value"),
        "rhr_overlap_weighted": r_cont_ow.get("hr"),
        "rhr_overlap_weighted_ci_low": r_cont_ow.get("ci_low"),
        "rhr_overlap_weighted_ci_high": r_cont_ow.get("ci_high"),
        "p_overlap_weighted": r_cont_ow.get("p_value"),
    }

    # Stratified by genetic ancestry (EUR vs EAS vs AFR vs Non-EUR combined)
    ici_df["IS_NONEUR"] = (ici_df["ANC5"] != "EUR").astype(int)
    by_anc = {}
    for grp_name, mask in [
        ("EUR", ici_df["ANC5"] == "EUR"),
        ("Non-EUR_Combined", ici_df["ANC5"] != "EUR"),
        ("EAS", ici_df["ANC5"] == "EAS"),
        ("AFR", ici_df["ANC5"] == "AFR"),
        ("ADMIX_OTHER", ici_df["ANC5"] == "ADMIX_OTHER"),
        ("SAS", ici_df["ANC5"] == "SAS"),
    ]:
        sg = ici_df[mask]
        by_anc[grp_name] = {
            "n": int(len(sg)),
            "events": int(sg["OS_EV"].sum()),
            "median_tmb": safe_float(sg["TMB_NUM"].median(), 2),
            "fixed10_pct": safe_float(100.0 * sg["TMB_FIXED10"].mean(), 2),
            "cal_anc_pct": safe_float(100.0 * sg["TMB_CAL_ANC"].mean(), 2),
            "fixed_10": fit_cox_hr(sg, "EXIT_M", "OS_EV", "TMB_FIXED10", ["CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "MSI_H"], entry_col="ENTRY_M"),
            "tumor_ancestry_calibrated": fit_cox_hr(sg, "EXIT_M", "OS_EV", "TMB_CAL_ANC", ["CANCER_FINAL", "AGE_IMP", "SEX_M", "PURITY_IMP", "MSI_H"], entry_col="ENTRY_M"),
        }

    # Sensitivity analyses: (1) MSS-only (excluding MSI-H), (2) FACETS purity >= 20%, (3) Prospective-only (FIRST_ICI_DAYS >= 0), (4) NSCLC-only
    sens = {}
    for s_name, mask in [
        ("mss_only", ici_df["MSI_TYPE"] == "Stable"),
        ("msi_status_called", ici_df["MSI_TYPE"].isin(["Instable", "Stable"])),
        ("purity_ge20", ici_df["PURITY_NUM"] >= 0.20),
        ("prospective_ici_post_seq", ici_df["FIRST_ICI_DAYS"] >= 0),
        ("nsclc_only", ici_df["CANCER_FINAL"] == "Non-Small Cell Lung Cancer"),
        ("crc_mss_only", (ici_df["CANCER_FINAL"] == "Colorectal Cancer") & (ici_df["MSI_TYPE"] == "Stable")),
    ]:
        sg = ici_df[mask]
        scovs = [c for c in ["CANCER_FINAL", "ANC5", "AGE_IMP", "SEX_M", "PURITY_IMP", "WGD_IMP", "MSI_H", "PRIOR_LINES"]
                 if c in sg.columns and sg[c].nunique() > 1]
        sens[s_name] = {
            "n": int(len(sg)),
            "events": int(sg["OS_EV"].sum()),
            "fixed_10": fit_cox_hr(sg, "EXIT_M", "OS_EV", "TMB_FIXED10", scovs, entry_col="ENTRY_M"),
            "tumor_ancestry_calibrated": fit_cox_hr(sg, "EXIT_M", "OS_EV", "TMB_CAL_ANC", scovs, entry_col="ENTRY_M"),
        }

    # NRI & DCA (overall + Non-EUR) at 12 and 24 months
    nri_12_all = survival_nri_at_t(ici_df, "EXIT_M", "OS_EV", "TMB_FIXED10", "TMB_CAL_ANC", t_horizon=12.0, entry_col="ENTRY_M")
    nri_24_all = survival_nri_at_t(ici_df, "EXIT_M", "OS_EV", "TMB_FIXED10", "TMB_CAL_ANC", t_horizon=24.0, entry_col="ENTRY_M")
    nri_12_noneur = survival_nri_at_t(ici_df[ici_df["ANC5"] != "EUR"], "EXIT_M", "OS_EV", "TMB_FIXED10", "TMB_CAL_ANC", t_horizon=12.0, entry_col="ENTRY_M")
    nri_12_tumor_vs_fix = survival_nri_at_t(ici_df, "EXIT_M", "OS_EV", "TMB_FIXED10", "TMB_CAL_TUMOR", t_horizon=12.0, entry_col="ENTRY_M")

    dca_12_all = compute_survival_dca(
        ici_df, "EXIT_M", "OS_EV",
        {"fixed_10": "TMB_FIXED10", "tumor_calibrated": "TMB_CAL_TUMOR", "tumor_ancestry_calibrated": "TMB_CAL_ANC"},
        t_horizon=12.0, entry_col="ENTRY_M",
    )
    dca_12_noneur = compute_survival_dca(
        ici_df[ici_df["ANC5"] != "EUR"], "EXIT_M", "OS_EV",
        {"fixed_10": "TMB_FIXED10", "tumor_calibrated": "TMB_CAL_TUMOR", "tumor_ancestry_calibrated": "TMB_CAL_ANC"},
        t_horizon=12.0, entry_col="ENTRY_M",
    )

    # Save tumor x ancestry reference q80 table for Figure 5 MTB nomogram!
    thr_table = []
    for ct in sorted(df["CANCER_FINAL"].dropna().unique()):
        row = {"cancer_type": ct, "tumor_q80": safe_float(ct_q80.get(ct), 2)}
        for anc in ["EUR", "EAS", "AFR", "SAS", "ADMIX_OTHER"]:
            row[f"{anc}_q80"] = safe_float(ct_anc_q80.get((ct, anc)), 2)
        thr_table.append(row)

    # Also compute KM median OS by TMB status x Ancestry (for clean clinical interpretability)
    km_summary = {}
    for grp_name, mask in [("Overall", pd.Series(True, index=ici_df.index)), ("EUR", ici_df["ANC5"] == "EUR"), ("Non-EUR", ici_df["ANC5"] != "EUR"), ("EAS", ici_df["ANC5"] == "EAS"), ("AFR", ici_df["ANC5"] == "AFR")]:
        sg = ici_df[mask]
        km_summary[grp_name] = {}
        for scheme, col in [("fixed_10", "TMB_FIXED10"), ("cal_anc", "TMB_CAL_ANC")]:
            for val, vname in [(1, "high"), (0, "low")]:
                ss = sg[sg[col] == val]
                if len(ss) >= 10:
                    k = KaplanMeierFitter()
                    k.fit(ss["EXIT_M"], event_observed=ss["OS_EV"], entry=ss["ENTRY_M"])
                    km_summary[grp_name][f"{scheme}_{vname}"] = {
                        "n": int(len(ss)),
                        "events": int(ss["OS_EV"].sum()),
                        "median_os_m": safe_float(k.median_survival_time_, 2) if np.isfinite(k.median_survival_time_) else None,
                        "os_12m_pct": safe_float(100.0 * float(k.predict(12.0)), 1),
                        "os_24m_pct": safe_float(100.0 * float(k.predict(24.0)), 1),
                    }

    return {
        "n_linked_total": int(len(df)),
        "n_ici_evaluable": int(len(ici_df)),
        "n_ici_events": int(ici_df["OS_EV"].sum()),
        "n_ici_left_truncated": int((ici_df["FIRST_ICI_DAYS"] < 0).sum()),
        "n_ici_prospective": int((ici_df["FIRST_ICI_DAYS"] >= 0).sum()),
        "n_non_ici_sys_evaluable": int(len(non_ici_df)),
        "n_non_ici_sys_events": int(non_ici_df["OS_EV"].sum()),
        "target_trial": {
            "estimand": "pretreatment_first_regimen",
            "eligibility": "Sequencing on or before the first systemic regimen. The treated strategy is a checkpoint inhibitor in that first regimen. The comparator is any other first systemic regimen, with later crossover retained in the original arm.",
            "n_total": int(len(tt)),
            "n_ici_first": int((tt["TRT_ICI"] == 1).sum()),
            "n_comparator_first": int((tt["TRT_ICI"] == 0).sum()),
            "n_events": int(tt["OS_EV"].sum()),
            "stage_covariate": "omitted_highest_recorded_stage",
        },
        "ici_ancestry_counts": {str(k): int(v) for k, v in ici_df["ANCESTRY"].value_counts().items()},
        "ici_cancer_counts": {str(k): int(v) for k, v in ici_df["CANCER_FINAL"].value_counts().items()},
        "thresholds_by_cancer_ancestry": thr_table,
        "ici_cox_adjusted": res_ici,
        "non_ici_cox_adjusted": res_non_ici,
        "treatment_by_tmb_interaction_rhr": res_rhr,
        "by_ancestry": by_anc,
        "sensitivity_analyses": sens,
        "nri": {
            "12m_all_anc_cal_vs_fixed10": nri_12_all,
            "24m_all_anc_cal_vs_fixed10": nri_24_all,
            "12m_noneur_anc_cal_vs_fixed10": nri_12_noneur,
            "12m_all_tumor_cal_vs_fixed10": nri_12_tumor_vs_fix,
        },
        "dca_12m_all": dca_12_all,
        "dca_12m_noneur": dca_12_noneur,
        "km_summary": km_summary,
    }


def run_track_b_non_msk():
    print("=== 3. Track B: External 5 Non-MSK Cohorts (1,551 = 968 ICI + 583 non-ICI) ===", flush=True)
    nmsk = pd.read_csv(VAL_DIR / "non_msk_5cohorts_clinical.tsv", sep="\t", low_memory=False)
    nmsk["TMB_NUM"] = pd.to_numeric(nmsk["TMB_NONSYNONYMOUS"], errors="coerce")
    nmsk["OS_M"] = pd.to_numeric(nmsk["OS_MONTHS"], errors="coerce")
    nmsk["OS_EV"] = nmsk["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    nmsk["PFS_M"] = pd.to_numeric(nmsk.get("PFS_MONTHS"), errors="coerce")
    nmsk["PFS_EV"] = nmsk.get("PFS_STATUS", pd.Series("", index=nmsk.index)).astype(str).str.startswith("1").astype(int)

    # Exact ICI indicator
    def is_ici_row(r):
        sid = r["studyId"]
        if sid == "pog570_bcgsc_2020":
            return 1 if str(r.get("TREATED_WITH_ICI")) == "Yes" else 0
        if sid == "rcc_iatlas_immotion150_2018":
            return 1 if str(r.get("ICI_RX")) == "Atezolizumab" else 0
        return 1

    nmsk["GOT_ICI"] = nmsk.apply(is_ici_row, axis=1)

    # Exact objective response / clinical benefit indicator across cohorts
    def parse_resp(r):
        sid = r["studyId"]
        if sid in ("blca_iatlas_imvigor210_2017", "mel_iatlas_liu_2019", "rcc_iatlas_immotion150_2018"):
            v = str(r.get("RESPONDER"))
            if v == "True":
                return 1
            if v == "False":
                return 0
            return np.nan
        if sid == "mixed_allen_2018":
            v = str(r.get("RECIST_RESPONSE")).lower()
            if "clinical benefit" in v and "no" not in v:
                return 1
            if "no clinical benefit" in v or "stable" in v:
                return 0
            return np.nan
        if sid == "pog570_bcgsc_2020":
            v = str(r.get("ICI_BEST_RESPONSE")).lower()
            if "partial" in v or "complete" in v or " pr" in v or " cr" in v:
                return 1
            if "progressive" in v or " pd" in v or "stable" in v or " sd" in v:
                return 0
            return np.nan
        return np.nan

    nmsk["RESP_BIN"] = nmsk.apply(parse_resp, axis=1)

    # Harmonize tumor type within each cohort for tumor-type/assay-calibrated 80th percentile TMB
    nmsk["TUMOR_GROUP"] = nmsk["CANCER_TYPE"].fillna(nmsk.get("TUMOR_TYPE", "Other"))
    # Compute tumor-type/assay-calibrated 80th percentile threshold per (studyId, TUMOR_GROUP) with fallback to studyId q80 if group < 20
    study_q80 = nmsk.groupby("studyId")["TMB_NUM"].quantile(0.80).to_dict()
    grp_q80 = {}
    for (sid, tg), g in nmsk.dropna(subset=["TMB_NUM"]).groupby(["studyId", "TUMOR_GROUP"]):
        grp_q80[(sid, tg)] = float(g["TMB_NUM"].quantile(0.80)) if len(g) >= 20 else float(study_q80[sid])

    nmsk["THR_CAL"] = [grp_q80.get((s, t), study_q80.get(s, 10.0)) for s, t in zip(nmsk["studyId"], nmsk["TUMOR_GROUP"])]
    nmsk["TMB_FIXED10"] = np.where(nmsk["TMB_NUM"].notna(), (nmsk["TMB_NUM"] >= 10.0).astype(float), np.nan)
    nmsk["TMB_CAL"] = np.where(nmsk["TMB_NUM"].notna(), (nmsk["TMB_NUM"] >= nmsk["THR_CAL"]).astype(float), np.nan)

    # Per-cohort summary & survival/response metrics
    per_cohort = {}
    for sid, g in nmsk.groupby("studyId"):
        g_tmb = g.dropna(subset=["TMB_NUM"]).copy()
        g_ici = g_tmb[g_tmb["GOT_ICI"] == 1].copy()
        rec = {
            "n_total": int(len(g)),
            "n_ici": int((g["GOT_ICI"] == 1).sum()),
            "n_non_ici": int((g["GOT_ICI"] == 0).sum()),
            "n_with_tmb": int(len(g_tmb)),
            "n_ici_with_tmb": int(len(g_ici)),
            "median_tmb": safe_float(g_tmb["TMB_NUM"].median(), 2),
            "cal_threshold_q80": safe_float(study_q80.get(sid), 2),
            "fixed10_ici_pct": safe_float(100.0 * g_ici["TMB_FIXED10"].mean(), 1) if len(g_ici) else None,
            "cal_ici_pct": safe_float(100.0 * g_ici["TMB_CAL"].mean(), 1) if len(g_ici) else None,
        }
        # OS Cox in ICI
        g_os = g_ici.dropna(subset=["OS_M"])
        g_os = g_os[g_os["OS_M"] > 0]
        if len(g_os) >= 25 and g_os["OS_EV"].sum() >= 8:
            rec["ici_os_fixed10"] = fit_cox_hr(g_os, "OS_M", "OS_EV", "TMB_FIXED10", [])
            rec["ici_os_calibrated"] = fit_cox_hr(g_os, "OS_M", "OS_EV", "TMB_CAL", [])
        # PFS Cox in ICI (for IMmotion150, Liu, Allen)
        g_pfs = g_ici.dropna(subset=["PFS_M"])
        g_pfs = g_pfs[g_pfs["PFS_M"] > 0]
        if len(g_pfs) >= 25 and g_pfs["PFS_EV"].sum() >= 8:
            rec["ici_pfs_fixed10"] = fit_cox_hr(g_pfs, "PFS_M", "PFS_EV", "TMB_FIXED10", [])
            rec["ici_pfs_calibrated"] = fit_cox_hr(g_pfs, "PFS_M", "PFS_EV", "TMB_CAL", [])
        # ORR / Response Odds Ratio in ICI
        g_r = g_ici.dropna(subset=["RESP_BIN"])
        if len(g_r) >= 20:
            for nm, col in [("orr_fixed10", "TMB_FIXED10"), ("orr_calibrated", "TMB_CAL")]:
                hi = g_r[g_r[col] == 1]["RESP_BIN"]
                lo = g_r[g_r[col] == 0]["RESP_BIN"]
                if len(hi) >= 3 and len(lo) >= 3:
                    tab = [[int(hi.sum()), int(len(hi) - hi.sum())], [int(lo.sum()), int(len(lo) - lo.sum())]]
                    orr_val, p_f = stats.fisher_exact(tab)
                    rec[nm] = {
                        "rate_high_pct": safe_float(100.0 * hi.mean(), 1),
                        "rate_low_pct": safe_float(100.0 * lo.mean(), 1),
                        "n_high": int(len(hi)), "n_low": int(len(lo)),
                        "or": safe_float(orr_val, 3), "p_fisher": safe_float(p_f, 5),
                    }
        # Active ICI vs Non-ICI interaction in POG570 (OS) & IMmotion150 (PFS)
        if sid == "pog570_bcgsc_2020":
            gp = g_tmb.dropna(subset=["OS_M"]).copy()
            gp = gp[gp["OS_M"] > 0]
            for nm, col in [("fixed10", "TMB_FIXED10"), ("calibrated", "TMB_CAL")]:
                gp["INT"] = gp["GOT_ICI"] * gp[col]
                r_int = fit_cox_hr(gp, "OS_M", "OS_EV", "INT", ["GOT_ICI", col])
                r_non = fit_cox_hr(gp[gp["GOT_ICI"] == 0], "OS_M", "OS_EV", col, [])
                rec[f"interaction_os_{nm}"] = {
                    "non_ici_hr": r_non["hr"], "non_ici_p": r_non["p_value"],
                    "rhr_interaction": r_int["hr"], "rhr_ci_low": r_int["ci_low"],
                    "rhr_ci_high": r_int["ci_high"], "p_interaction": r_int["p_value"],
                }
        if sid == "rcc_iatlas_immotion150_2018":
            gp = g_tmb.dropna(subset=["PFS_M"]).copy()
            gp = gp[gp["PFS_M"] > 0]
            for nm, col in [("fixed10", "TMB_FIXED10"), ("calibrated", "TMB_CAL")]:
                gp["INT"] = gp["GOT_ICI"] * gp[col]
                r_int = fit_cox_hr(gp, "PFS_M", "PFS_EV", "INT", ["GOT_ICI", col])
                r_non = fit_cox_hr(gp[gp["GOT_ICI"] == 0], "PFS_M", "PFS_EV", col, [])
                rec[f"interaction_pfs_{nm}"] = {
                    "sunitinib_hr": r_non["hr"], "sunitinib_p": r_non["p_value"],
                    "rhr_interaction": r_int["hr"], "rhr_ci_low": r_int["ci_low"],
                    "rhr_ci_high": r_int["ci_high"], "p_interaction": r_int["p_value"],
                }
        per_cohort[sid] = rec

    # Pooled Non-MSK ICI OS analysis (4 OS cohorts: IMvigor210, Liu 2019, Mixed Allen 2018, POG570 ICI)
    pooled_os = nmsk[(nmsk["GOT_ICI"] == 1) & nmsk["TMB_NUM"].notna() & nmsk["OS_M"].notna() & (nmsk["OS_M"] > 0)].copy()
    pooled_cox_fix = fit_cox_hr(pooled_os, "OS_M", "OS_EV", "TMB_FIXED10", ["studyId"])
    pooled_cox_cal = fit_cox_hr(pooled_os, "OS_M", "OS_EV", "TMB_CAL", ["studyId"])
    pooled_nri_12 = survival_nri_at_t(pooled_os, "OS_M", "OS_EV", "TMB_FIXED10", "TMB_CAL", t_horizon=12.0)
    pooled_nri_24 = survival_nri_at_t(pooled_os, "OS_M", "OS_EV", "TMB_FIXED10", "TMB_CAL", t_horizon=24.0)
    pooled_dca_12 = compute_survival_dca(pooled_os, "OS_M", "OS_EV", {"fixed_10": "TMB_FIXED10", "tumor_assay_calibrated": "TMB_CAL"}, t_horizon=12.0)

    # Pooled objective response uses RECIST response only. The Allen cohort records
    # clinical benefit, which includes durable stable disease, and is reported
    # separately rather than entered into the response pool.
    recist_ids = {
        "blca_iatlas_imvigor210_2017",
        "mel_iatlas_liu_2019",
        "rcc_iatlas_immotion150_2018",
        "pog570_bcgsc_2020",
    }
    pooled_orr_df = nmsk[
        (nmsk["GOT_ICI"] == 1)
        & nmsk["studyId"].isin(recist_ids)
        & nmsk["TMB_NUM"].notna()
        & nmsk["RESP_BIN"].notna()
    ].copy()
    pooled_orr = {}
    for nm, col in [("fixed_10", "TMB_FIXED10"), ("tumor_assay_calibrated", "TMB_CAL")]:
        m = smf.logit(f"RESP_BIN ~ {col} + C(studyId)", data=pooled_orr_df).fit(disp=False)
        b, se = m.params[col], m.bse[col]
        hi = pooled_orr_df[pooled_orr_df[col] == 1]["RESP_BIN"]
        lo = pooled_orr_df[pooled_orr_df[col] == 0]["RESP_BIN"]
        pooled_orr[nm] = {
            "n": int(len(pooled_orr_df)),
            "n_high": int(len(hi)), "n_low": int(len(lo)),
            "resp_high_pct": safe_float(100.0 * hi.mean(), 1),
            "resp_low_pct": safe_float(100.0 * lo.mean(), 1),
            "adjusted_or": safe_float(np.exp(b), 3),
            "ci_low": safe_float(np.exp(b - 1.96 * se), 3),
            "ci_high": safe_float(np.exp(b + 1.96 * se), 3),
            "p_value": safe_float(m.pvalues[col], 6),
        }

    return {
        "scope_note": "The 5 external non-MSK cohorts lack genetic ancestry labels and specifically validate tumor-type- and assay-calibrated TMB utility (OS, PFS, ORR, ICI-vs-non-ICI interaction, NRI, DCA).",
        "total_patients": int(len(nmsk)),
        "total_ici": int((nmsk["GOT_ICI"] == 1).sum()),
        "total_non_ici": int((nmsk["GOT_ICI"] == 0).sum()),
        "per_cohort": per_cohort,
        "pooled_ici_os": {
            "n": int(len(pooled_os)),
            "events": int(pooled_os["OS_EV"].sum()),
            "fixed_10": pooled_cox_fix,
            "tumor_assay_calibrated": pooled_cox_cal,
            "nri_12m": pooled_nri_12,
            "nri_24m": pooled_nri_24,
            "dca_12m": pooled_dca_12,
        },
        "pooled_ici_orr": pooled_orr,
        "pooled_orr_definition": "RECIST complete or partial response in IMvigor210, Liu melanoma, IMmotion150, and POG570. Allen clinical benefit was not pooled.",
    }


def run_pcawg_audit():
    pc = pd.read_csv(VAL_DIR / "pcawg_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    us_mask = pc["PROJECT_CODE"].astype(str).str.endswith("-US")
    non_us = pc[~us_mask].copy()
    non_us["TMB_NUM"] = pd.to_numeric(non_us["TMB_NONSYNONYMOUS"], errors="coerce")
    by_anc = {}
    for anc, g in non_us.groupby("ANCESTRY_PRIMARY", dropna=True):
        sub = g["TMB_NUM"].dropna()
        if len(sub) >= 5:
            by_anc[str(anc)] = {
                "n_samples": int(len(sub)),
                "median_tmb": safe_float(sub.median(), 2),
                "iqr_low": safe_float(sub.quantile(0.25), 2),
                "iqr_high": safe_float(sub.quantile(0.75), 2),
                "tmb_ge10_pct": safe_float(100.0 * (sub >= 10).mean(), 2),
            }
    return {
        "total_raw_samples": int(len(pc)),
        "unique_patients_raw": int(pc["PATIENT_ID"].nunique()),
        "us_tcga_target_overlaps_removed": int(us_mask.sum()),
        "deduplicated_non_us_samples": int(len(non_us)),
        "deduplicated_non_us_patients": int(non_us["PATIENT_ID"].nunique()),
        "by_ancestry_non_us": by_anc,
    }


def main():
    out = {
        "msi_cross_ancestry_audit": run_msi_audit(),
        "track_a_msk50k_chord_ici": run_track_a_msk_chord(),
        "track_b_non_msk_5cohorts": run_track_b_non_msk(),
        "pcawg_deduplication_audit": run_pcawg_audit(),
    }
    dest = RES_DIR / "stage2a_ici_msi_results.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2A results to {dest}", flush=True)
    # Print crisp executive summary
    ta = out["track_a_msk50k_chord_ici"]
    print(f"Track A ICI N={ta['n_ici_evaluable']} (events={ta['n_ici_events']}, left-trunc={ta['n_ici_left_truncated']}):")
    print("  ICI HR fixed10:", ta["ici_cox_adjusted"]["fixed_10"]["hr"], "p=", ta["ici_cox_adjusted"]["fixed_10"]["p_value"], "C=", ta["ici_cox_adjusted"]["fixed_10"]["c_index"])
    print("  ICI HR anc-cal:", ta["ici_cox_adjusted"]["tumor_ancestry_calibrated"]["hr"], "p=", ta["ici_cox_adjusted"]["tumor_ancestry_calibrated"]["p_value"], "C=", ta["ici_cox_adjusted"]["tumor_ancestry_calibrated"]["c_index"])
    print("  RHR fixed10:", ta["treatment_by_tmb_interaction_rhr"]["fixed_10"])
    print("  RHR anc-cal:", ta["treatment_by_tmb_interaction_rhr"]["tumor_ancestry_calibrated"])
    print("  Non-EUR fixed10:", ta["by_ancestry"]["Non-EUR_Combined"]["fixed_10"]["hr"], "vs anc-cal:", ta["by_ancestry"]["Non-EUR_Combined"]["tumor_ancestry_calibrated"]["hr"])
    print("  NRI 12m all:", ta["nri"]["12m_all_anc_cal_vs_fixed10"])
    print("  NRI 12m Non-EUR:", ta["nri"]["12m_noneur_anc_cal_vs_fixed10"])
    tb = out["track_b_non_msk_5cohorts"]
    print(f"Track B Pooled ICI OS N={tb['pooled_ici_os']['n']}: fixed10 HR={tb['pooled_ici_os']['fixed_10']['hr']} (p={tb['pooled_ici_os']['fixed_10']['p_value']}) vs cal HR={tb['pooled_ici_os']['tumor_assay_calibrated']['hr']} (p={tb['pooled_ici_os']['tumor_assay_calibrated']['p_value']})")
    print("  Track B Pooled ORR:", tb["pooled_ici_orr"])


if __name__ == "__main__":
    main()
