"""Reconcile cohort sizes with TMB availability and patient-level MSI analyses."""
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path

import pandas as pd


def display(value, places=2):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


@lru_cache(maxsize=1)
def _msk_records():
    path = Path(__file__).resolve().parents[1] / "03_results" / "msk50k_sample_tmb_oncokb.tsv"
    return pd.read_csv(path, sep="\t", usecols=["PATIENT_ID", "SAMPLE_ID", "MSI_TYPE", "ANCESTRY", "TMB_NUM"])


def msk_counts(master):
    """Only the tumor estimates drop missing TMB. Figure 1D counts documented high results per MSI-evaluable patient."""
    tumors = _msk_records()
    assert len(tumors) == master["cohort_totals_exact"]["msk50k_samples"]
    pan = master["four_layer_and_actionability"]["pan_cancer_summary"]
    summary = {}
    for group, key in (("nonASJ-EUR", "US_EUR_nonASJ_MSK50K"), ("EAS", "US_EAS_MSK50K")):
        t = tumors.loc[tumors.ANCESTRY.eq(group), "TMB_NUM"]
        assert t.size == pan[key]["n_tumors"]
        n, pos = int(t.count()), int(t.ge(10).sum())
        assert display(100 * pos/n) == display(pan[key]["tmb_ge10_pct"])
        summary[group] = (pos, n)

    patients = (tumors[tumors.MSI_TYPE.isin(["Instable", "Stable"])]
                .sort_values(["PATIENT_ID", "SAMPLE_ID"]).drop_duplicates("PATIENT_ID"))
    audit = master["msi_cross_ancestry_audit"]["msk50k"]
    assert len(patients) == audit["n_evaluable"]
    partition = {}
    for group, rec in audit["by_ancestry"].items():
        if group == "Unknown":
            continue
        g = patients.loc[patients.ANCESTRY.eq(group)]
        high = g.TMB_NUM.ge(10)
        unstable = g.MSI_TYPE.eq("Instable")
        assert len(g) == rec["n_evaluable"] and unstable.sum() == rec["n_msi_h"]
        partition[group] = (int((high & unstable).sum()), int((high & ~unstable).sum()), len(g))
    assert sum(v[2] for v in partition.values()) == len(patients) - audit["by_ancestry"]["Unknown"]["n_evaluable"]
    return summary, partition

def eas7_counts(master):
    """Published TMB, excluding missing values exactly as in stage2b."""
    path = Path(__file__).resolve().parents[1] / "03_results" / "eas7_sample_tmb_oncokb.tsv"
    sample = pd.read_csv(path, sep="\t", usecols=["STUDY_ID", "TMB_PUBLISHED_WES"])
    sizes = master["cohort_totals_exact"]
    assert sample.STUDY_ID.value_counts().to_dict() == sizes["eas7_breakdown"]
    assert len(sample) == sizes["eas7_wes_wgs_samples"]
    values = sample.TMB_PUBLISHED_WES.dropna()
    pos = int(values.ge(10).sum())
    pan = master["four_layer_and_actionability"]["pan_cancer_summary"]
    assert display(100 * pos / len(values)) == display(pan["PanEAS_7Cohorts_WES_WGS"]["tmb_ge10_pct"])
    return pos, len(values)
