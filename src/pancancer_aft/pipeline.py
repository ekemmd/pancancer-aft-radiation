from __future__ import annotations

import gc
import inspect
import pickle
import shutil
import json
import logging
import re
from pathlib import Path
from typing import Optional

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import nutpie
import pandas as pd
from scipy import stats
from tableone import TableOne

from pancancer_aft.arviz_compat import (
    compare_models,
    compute_bfmi,
    compute_loo,
    extract_metric_arrays,
    move_var_to_group,
    save_az_plot,
    summary_95,
)
from pancancer_aft.representations import (
    FeatureSpec,
    OrthogonalRCS,
    build_all_representations,
    run_single_gene_aft_screen,
)


PANCAN_URLS = {
    "cdr": "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
    "clinical_fup": "https://api.gdc.cancer.gov/data/0fc78496-818b-4896-bd83-52db1f533c5c",
    "sample_qc": "https://api.gdc.cancer.gov/data/1a7d7be8-675d-4e60-a105-19d4121bdebf",
}

CDR_ENDPOINT_EXCLUDED_CANCERS: dict[str, set[str]] = {
    "PFI": {"LAML"},
    "OS": {"PRAD", "THCA", "TGCT", "PCPG", "THYM", "KICH"},
    "DSS": {"LAML", "PRAD", "THCA", "TGCT", "PCPG", "THYM", "KICH"},
}

IMMUNE_CHECKPOINT_PANEL: list[tuple[str, tuple[str, ...], str]] = [
    ("PDCD1", ("PDCD1",), "B7 / CD28"),
    ("CD274", ("CD274",), "B7 / CD28"),
    ("PDCD1LG2", ("PDCD1LG2",), "B7 / CD28"),
    ("CTLA4", ("CTLA4",), "B7 / CD28"),
    ("CD80", ("CD80",), "B7 / CD28"),
    ("CD86", ("CD86",), "B7 / CD28"),
    ("CD28", ("CD28",), "B7 / CD28"),
    ("ICOS", ("ICOS",), "B7 / CD28"),
    ("ICOSLG", ("ICOSLG", "B7H2"), "B7 / CD28"),
    ("CD276", ("CD276",), "B7 / CD28"),
    ("VTCN1", ("VTCN1",), "B7 / CD28"),
    ("VSIR", ("VSIR", "C10orf54"), "B7 / CD28"),
    ("HHLA2", ("HHLA2",), "B7 / CD28"),
    ("TMIGD2", ("TMIGD2",), "B7 / CD28"),
    ("NCR3LG1", ("NCR3LG1", "DKFZp686O24166"), "B7 / CD28"),
    ("LAG3", ("LAG3",), "IgSF / TIGIT"),
    ("FGL1", ("FGL1",), "IgSF / TIGIT"),
    ("HAVCR2", ("HAVCR2",), "IgSF / TIGIT"),
    ("LGALS9", ("LGALS9",), "IgSF / TIGIT"),
    ("CEACAM1", ("CEACAM1",), "IgSF / TIGIT"),
    ("HMGB1", ("HMGB1",), "IgSF / TIGIT"),
    ("TIGIT", ("TIGIT",), "IgSF / TIGIT"),
    ("PVR", ("PVR",), "IgSF / TIGIT"),
    ("NECTIN2", ("NECTIN2", "PVRL2"), "IgSF / TIGIT"),
    ("CD226", ("CD226",), "IgSF / TIGIT"),
    ("CD96", ("CD96",), "IgSF / TIGIT"),
    ("PVRIG", ("PVRIG", "C7orf15"), "IgSF / TIGIT"),
    ("BTLA", ("BTLA",), "IgSF / TIGIT"),
    ("CD160", ("CD160",), "IgSF / TIGIT"),
    ("TNFRSF14", ("TNFRSF14",), "TNF / TNFR"),
    ("TNFSF14", ("TNFSF14",), "TNF / TNFR"),
    ("TNFRSF4", ("TNFRSF4",), "TNF / TNFR"),
    ("TNFSF4", ("TNFSF4",), "TNF / TNFR"),
    ("TNFRSF9", ("TNFRSF9",), "TNF / TNFR"),
    ("TNFSF9", ("TNFSF9",), "TNF / TNFR"),
    ("TNFRSF18", ("TNFRSF18",), "TNF / TNFR"),
    ("TNFSF18", ("TNFSF18",), "TNF / TNFR"),
    ("CD27", ("CD27",), "TNF / TNFR"),
    ("CD70", ("CD70",), "TNF / TNFR"),
    ("CD40", ("CD40",), "TNF / TNFR"),
    ("CD40LG", ("CD40LG",), "TNF / TNFR"),
    ("TNFRSF25", ("TNFRSF25",), "TNF / TNFR"),
    ("TNFSF15", ("TNFSF15",), "TNF / TNFR"),
    ("TNFRSF8", ("TNFRSF8",), "TNF / TNFR"),
    ("TNFSF8", ("TNFSF8",), "TNF / TNFR"),
    ("TNFRSF13B", ("TNFRSF13B",), "TNF / TNFR"),
    ("TNFRSF13C", ("TNFRSF13C",), "TNF / TNFR"),
    ("TNFRSF17", ("TNFRSF17",), "TNF / TNFR"),
    ("TNFSF13B", ("TNFSF13B",), "TNF / TNFR"),
    ("FASLG", ("FASLG",), "TNF / TNFR"),
    ("CD47", ("CD47",), "Myeloid / LILR"),
    ("SIRPA", ("SIRPA",), "Myeloid / LILR"),
    ("CD24", ("CD24",), "Myeloid / LILR"),
    ("SIGLEC10", ("SIGLEC10",), "Myeloid / LILR"),
    ("SIGLEC15", ("SIGLEC15",), "Myeloid / LILR"),
    ("CD200", ("CD200",), "Myeloid / LILR"),
    ("CD200R1", ("CD200R1",), "Myeloid / LILR"),
    ("LILRB1", ("LILRB1",), "Myeloid / LILR"),
    ("LILRB2", ("LILRB2",), "Myeloid / LILR"),
    ("LILRB4", ("LILRB4",), "Myeloid / LILR"),
    ("LAIR1", ("LAIR1",), "Myeloid / LILR"),
    ("CD244", ("CD244",), "Myeloid / LILR"),
    ("CD48", ("CD48",), "Myeloid / LILR"),
    ("KLRC1", ("KLRC1",), "NK / HLA-KIR"),
    ("KLRD1", ("KLRD1",), "NK / HLA-KIR"),
    ("HLA-E", ("HLA-E",), "NK / HLA-KIR"),
    ("HLA-G", ("HLA-G",), "NK / HLA-KIR"),
    ("KLRK1", ("KLRK1",), "NK / HLA-KIR"),
    ("KIR2DL1", ("KIR2DL1",), "NK / HLA-KIR"),
    ("KIR2DL3", ("KIR2DL3",), "NK / HLA-KIR"),
    ("KIR3DL1", ("KIR3DL1",), "NK / HLA-KIR"),
    ("KIR3DL2", ("KIR3DL2",), "NK / HLA-KIR"),
    ("BTN2A1", ("BTN2A1",), "Butyrophilin / TIM"),
    ("BTN2A2", ("BTN2A2",), "Butyrophilin / TIM"),
    ("BTN3A1", ("BTN3A1",), "Butyrophilin / TIM"),
    ("BTNL2", ("BTNL2",), "Butyrophilin / TIM"),
    ("TIMD4", ("TIMD4",), "Butyrophilin / TIM"),
    ("HAVCR1", ("HAVCR1",), "Butyrophilin / TIM"),
    ("IDO1", ("IDO1",), "Metabolic / Adenos."),
    ("IDO2", ("IDO2",), "Metabolic / Adenos."),
    ("TDO2", ("TDO2",), "Metabolic / Adenos."),
    ("ENTPD1", ("ENTPD1",), "Metabolic / Adenos."),
    ("NT5E", ("NT5E",), "Metabolic / Adenos."),
    ("ADORA2A", ("ADORA2A",), "Metabolic / Adenos."),
    ("ADORA2B", ("ADORA2B",), "Metabolic / Adenos."),
    ("ARG1", ("ARG1",), "Metabolic / Adenos."),
    ("TGFB1", ("TGFB1",), "Metabolic / Adenos."),
    ("AREG", ("AREG",), "AREG / EGFR Axis"),
    ("EREG", ("EREG",), "AREG / EGFR Axis"),
    ("HBEGF", ("HBEGF",), "AREG / EGFR Axis"),
    ("TGFA", ("TGFA",), "AREG / EGFR Axis"),
    ("EGFR", ("EGFR",), "AREG / EGFR Axis"),
    ("ERBB2", ("ERBB2",), "AREG / EGFR Axis"),
    ("ERBB3", ("ERBB3",), "AREG / EGFR Axis"),
    ("ADAM17", ("ADAM17",), "AREG / EGFR Axis"),
    ("STING1", ("STING1", "TMEM173"), "STING / IFN / CTL"),
    ("CGAS", ("CGAS", "C6orf150", "MB21D1"), "STING / IFN / CTL"),
    ("TREX1", ("TREX1",), "STING / IFN / CTL"),
    ("IFNG", ("IFNG",), "STING / IFN / CTL"),
    ("IFNB1", ("IFNB1",), "STING / IFN / CTL"),
    ("STAT1", ("STAT1",), "STING / IFN / CTL"),
    ("IRF3", ("IRF3",), "STING / IFN / CTL"),
    ("CXCL9", ("CXCL9",), "STING / IFN / CTL"),
    ("CXCL10", ("CXCL10",), "STING / IFN / CTL"),
    ("CD8A", ("CD8A",), "STING / IFN / CTL"),
    ("GZMB", ("GZMB",), "STING / IFN / CTL"),
    ("PRF1", ("PRF1",), "STING / IFN / CTL"),
    ("HLA-A", ("HLA-A",), "STING / IFN / CTL"),
    ("HLA-B", ("HLA-B",), "STING / IFN / CTL"),
    ("B2M", ("B2M",), "STING / IFN / CTL"),
    ("CSF1R", ("CSF1R",), "MDSC / DDR / Hypox."),
    ("CSF1", ("CSF1",), "MDSC / DDR / Hypox."),
    ("CCL2", ("CCL2",), "MDSC / DDR / Hypox."),
    ("CCR2", ("CCR2",), "MDSC / DDR / Hypox."),
    ("IL6", ("IL6",), "MDSC / DDR / Hypox."),
    ("IL10", ("IL10",), "MDSC / DDR / Hypox."),
    ("CXCL8", ("CXCL8", "IL8"), "MDSC / DDR / Hypox."),
    ("CD68", ("CD68",), "MDSC / DDR / Hypox."),
    ("CD163", ("CD163",), "MDSC / DDR / Hypox."),
    ("FOXP3", ("FOXP3",), "MDSC / DDR / Hypox."),
    ("VEGFA", ("VEGFA",), "MDSC / DDR / Hypox."),
    ("HIF1A", ("HIF1A",), "MDSC / DDR / Hypox."),
    ("CA9", ("CA9",), "MDSC / DDR / Hypox."),
    ("ATM", ("ATM",), "MDSC / DDR / Hypox."),
    ("RAD51", ("RAD51",), "MDSC / DDR / Hypox."),
    ("PARP1", ("PARP1",), "MDSC / DDR / Hypox."),
]

AFT_FAMILIES: dict[str, int] = {"lognormal": 1, "weibull": 2, "loglogistic": 3}


def kaplan_meier(times: np.ndarray, events: np.ndarray):
    times, events = np.asarray(times, float), np.asarray(events, int)
    u = np.sort(np.unique(times[events == 1]))
    n_risk = np.array([(times >= t).sum() for t in u], float)
    n_ev = np.array([((times == t) & (events == 1)).sum() for t in u], float)
    surv = np.cumprod(1.0 - n_ev / n_risk)
    denom = n_risk * (n_risk - n_ev)
    se = surv * np.sqrt(np.cumsum(np.where(denom > 0, n_ev / np.where(denom > 0, denom, 1.0), 0.0)))
    return (
        np.concatenate(([0.0], u)),
        np.concatenate(([1.0], surv)),
        np.concatenate(([1.0], np.clip(surv - 1.96 * se, 0.0, 1.0))),
        np.concatenate(([1.0], np.clip(surv + 1.96 * se, 0.0, 1.0))),
    )


def logrank_test(times: np.ndarray, events: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    times, events = np.asarray(times, float), np.asarray(events, int)
    g1 = np.asarray(group, int) == 1
    g0 = ~g1
    diff_sum, var_sum = 0.0, 0.0
    for t in np.sort(np.unique(times[events == 1])):
        n1, n0 = (times[g1] >= t).sum(), (times[g0] >= t).sum()
        n = n1 + n0
        if n <= 1:
            continue
        d1 = ((times[g1] == t) & (events[g1] == 1)).sum()
        d = d1 + ((times[g0] == t) & (events[g0] == 1)).sum()
        diff_sum += d1 - n1 * (d / n)
        var_sum += (n1 * n0 * d * (n - d)) / (n * n * (n - 1))
    if var_sum <= 0:
        return np.nan, np.nan
    chi2 = (diff_sum**2) / var_sum
    return float(chi2), float(stats.chi2.sf(chi2, df=1))


def harrell_c_index(times: np.ndarray, events: np.ndarray, pred_log_time: np.ndarray) -> float:
    order = np.argsort(times)
    t, e, s = np.asarray(times, float)[order], np.asarray(events, int)[order], np.asarray(pred_log_time, float)[order]
    concordant, permissible = 0.0, 0.0
    for i in np.where(e == 1)[0]:
        mask = t[i + 1 :] > t[i]
        if not np.any(mask):
            continue
        s_j = s[i + 1 :][mask]
        permissible += len(s_j)
        concordant += np.sum(s_j > s[i]) + 0.5 * np.sum(s_j == s[i])
    return float(concordant / permissible) if permissible > 0 else np.nan


class PanCancerRadiationAnalysis:
    XENA_HUB = "https://pancanatlas.xenahubs.net"
    XENA_DATASET = "EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena"
    STAGE_REGEX = re.compile(r"\bStage\s+(IV|III|II|I)(?:[A-C0-9]*)\b", re.IGNORECASE)
    STAGE_MAP = {"I": 1, "II": 2, "III": 3, "IV": 4}

    def __init__(self, output_dir: str | Path = "results", seed: int = 42):
        self.output_dir = Path(output_dir)
        self.cache_dir = self.output_dir / "cache"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stan_dir = Path(__file__).resolve().parents[2] / "stan"
        self.stan_file = self.stan_dir / "pan_cancer_aft.stan"
        self.cox_stan_file = self.stan_dir / "pan_cancer_cox_ph.stan"
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.endpoint = "PFI"
        self.pathway_map: dict[str, str] = {}
        self.genes: list[str] = []
        self.cancer_types: list[str] = []
        self.cov_names: list[str] = []
        self.age_rcs: Optional[OrthogonalRCS] = None
        self.X_age: Optional[np.ndarray] = None
        self.X_cov: Optional[np.ndarray] = None
        self.specs: dict[str, FeatureSpec] = {}
        self.kpca_corr_df: Optional[pd.DataFrame] = None
        self.kpca_loadings_mat: Optional[pd.DataFrame] = None
        self.logger = self._setup_logging()

    def _setup_logging(self) -> logging.Logger:
        logger = logging.getLogger("PanCancerAFT")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            logger.addHandler(ch)
        return logger

    def _fetch_tcga_cdr(self) -> pd.DataFrame:
        cache = self.cache_dir / "TCGA-CDR.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
        df = pd.read_excel(PANCAN_URLS["cdr"], sheet_name="TCGA-CDR")
        df.to_parquet(cache, index=False)
        return df

    def _fetch_pancan_followup(self) -> pd.DataFrame:
        cache = self.cache_dir / "clinical_PANCAN_followup_parsed.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
        raw = pd.read_csv(PANCAN_URLS["clinical_fup"], sep="\t", low_memory=False, encoding="latin1", dtype=str)
        raw = raw.drop_duplicates(subset=["bcr_patient_barcode"]).copy()

        def _collapse_yn(cols: list[str]) -> pd.Series:
            present = [c for c in cols if c in raw.columns]
            res = pd.Series(np.nan, index=raw.index, dtype="object")
            if not present:
                return res
            vals = raw[present].apply(lambda s: s.fillna("").str.strip().str.upper())
            res.loc[vals.eq("NO").any(axis=1)] = "NO"
            res.loc[vals.eq("YES").any(axis=1)] = "YES"
            return res

        out = pd.DataFrame({"bcr_patient_barcode": raw["bcr_patient_barcode"]})
        out["radiation_therapy"] = _collapse_yn(["radiation_therapy", "radiation_treatment_adjuvant"])
        out["pharma_therapy"] = _collapse_yn(
            ["postoperative_rx_tx", "targeted_molecular_therapy", "pharmaceutical_tx_adjuvant", "chemo_therapy"]
        ).fillna("UNKNOWN")
        out["neoadjuvant_yes"] = (
            raw["history_of_neoadjuvant_treatment"].fillna("").str.strip().str.upper().str.startswith("YES")
            if "history_of_neoadjuvant_treatment" in raw.columns else False
        )
        res = raw["residual_tumor"].fillna("").str.strip().str.upper() if "residual_tumor" in raw.columns else pd.Series("", index=raw.index)
        mrg = raw["margin_status"].fillna("").str.strip().str.upper() if "margin_status" in raw.columns else pd.Series("", index=raw.index)
        out["margin_group"] = np.where(res.isin({"R1", "R2"}) | mrg.isin({"POSITIVE", "CLOSE"}), "Positive (R1/R2)", np.where((res == "R0") | (mrg == "NEGATIVE"), "Negative (R0)", "NA/Unknown"))
        out.to_parquet(cache, index=False)
        return out

    def _fetch_sample_qc_exclusions(self) -> tuple[set[str], set[str]]:
        cache = self.cache_dir / "pancan_sample_qc.parquet"
        qc = pd.read_parquet(cache) if cache.exists() else pd.read_csv(PANCAN_URLS["sample_qc"], sep="\t", low_memory=False, dtype=str)
        if not cache.exists():
            qc.to_parquet(cache, index=False)
        qc_bad = qc[qc["Do_not_use"].fillna("").str.strip().str.upper() == "TRUE"].copy()
        plat = qc_bad["platform"].fillna("").str.upper() if "platform" in qc_bad.columns else pd.Series("", index=qc_bad.index)
        aliquot = qc_bad["aliquot_barcode"].fillna("") if "aliquot_barcode" in qc_bad.columns else pd.Series("", index=qc_bad.index)
        bad_patients = set(qc_bad.loc[aliquot.eq(""), "patient_barcode"].dropna()) if "patient_barcode" in qc_bad.columns else set()
        bad_rna_samples = set(aliquot[plat.str.contains("RNA") | plat.eq("")].str.slice(0, 15))
        return bad_patients, bad_rna_samples

    def _fetch_xena_panel(self, bad_rna_samples: set[str]) -> pd.DataFrame:
        cache = self.cache_dir / "tcga_pancan_rnaseq_radioimmune_126gene_qc.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
        import xenaPython as xena

        self.logger.info("Querying UCSC Xena PanCanAtlas Hub for 126-gene AREG + Radio-Immunobiology panel (with QC)...")
        all_samples = xena.dataset_samples(self.XENA_HUB, self.XENA_DATASET, None)
        available_fields = set(xena.dataset_field(self.XENA_HUB, self.XENA_DATASET))

        priority = {"01": 1, "03": 2, "06": 3}
        sample_meta = [
            {"sample_id": s, "bcr_patient_barcode": "-".join(s.split("-")[:3]), "prio": priority[s.split("-")[3][:2]]}
            for s in all_samples
            if len(s.split("-")) >= 4 and s.split("-")[3][:2] in priority and s[:15] not in bad_rna_samples
        ]
        s_df = pd.DataFrame(sample_meta)
        s_df = s_df[s_df["prio"] == s_df.groupby("bcr_patient_barcode")["prio"].transform("min")].reset_index(drop=True)

        resolved_probes, display_names = [], []
        for display_sym, aliases, _ in IMMUNE_CHECKPOINT_PANEL:
            hit = next((a for a in aliases if a in available_fields), None)
            if hit is not None:
                resolved_probes.append(hit)
                display_names.append(display_sym)

        _, values = xena.dataset_probe_values(self.XENA_HUB, self.XENA_DATASET, s_df["sample_id"].tolist(), resolved_probes)
        expr_mat = np.array([[np.nan if (v is None or v == "NaN") else float(v) for v in row] for row in values], np.float64).T
        expr_df = pd.DataFrame(expr_mat, columns=display_names)
        expr_df["bcr_patient_barcode"] = s_df["bcr_patient_barcode"].values
        expr_df = expr_df.groupby("bcr_patient_barcode", as_index=True).mean()
        expr_df.to_parquet(cache)
        return expr_df

    @classmethod
    def _parse_stage(cls, series: pd.Series) -> pd.Series:
        return series.map(lambda v: cls.STAGE_MAP[m.group(1).upper()] if isinstance(v, str) and (m := cls.STAGE_REGEX.search(v)) else np.nan)

    def fetch_and_process(
        self, endpoint: str = "PFI", expr_mode: str = "xena", expr_path: Optional[str | Path] = None,
        landmark_days: float = 30.0, curative_rt_only: bool = False, min_cancer_n: int = 20,
    ) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
        endpoint = endpoint.upper()
        self.endpoint = endpoint
        ev_col, tm_col = endpoint, f"{endpoint}.time"

        clin = self._fetch_tcga_cdr()
        fup = self._fetch_pancan_followup()
        bad_patients, bad_rna_samples = self._fetch_sample_qc_exclusions()
        attrition = []

        def _rec(step: str, frame: pd.DataFrame) -> None:
            attrition.append({
                "step": step, "n_patients": int(len(frame)),
                "n_events": int(pd.to_numeric(frame[ev_col], errors="coerce").dropna().sum()) if ev_col in frame else 0,
                "n_cancers": int(frame["type"].nunique()) if "type" in frame else 0,
            })

        _rec("1. Raw PanCanAtlas TCGA-CDR cohort", clin)
        if "Redaction" in clin.columns:
            clin = clin[clin["Redaction"].fillna("") != "Redacted"].copy()
        clin = clin[~clin["bcr_patient_barcode"].isin(bad_patients)].copy()
        _rec("2. Exclude redacted & PanCanAtlas QC-blacklisted patients", clin)

        clin = clin[~clin["type"].isin(CDR_ENDPOINT_EXCLUDED_CANCERS[endpoint])].copy()
        _rec(f"3. TCGA-CDR recommended cancers for {endpoint}", clin)

        clin[ev_col] = pd.to_numeric(clin[ev_col], errors="coerce")
        clin[tm_col] = pd.to_numeric(clin[tm_col], errors="coerce")
        clin = clin.dropna(subset=[ev_col, tm_col, "type"]).copy()
        clin["event"] = clin[ev_col].astype(int)
        clin["time_days"] = clin[tm_col].astype(float)
        clin = clin[clin["time_days"] > landmark_days].copy()
        _rec(f"4. Valid {endpoint} & >{int(landmark_days)}-day landmark", clin)

        clin = clin.merge(fup, on="bcr_patient_barcode", how="left")
        clin = clin[~clin["neoadjuvant_yes"].fillna(False).astype(bool)].copy()
        _rec("5. Exclude neoadjuvant-treated patients (pre-treatment RNA baseline)", clin)

        clin = clin.dropna(subset=["radiation_therapy"]).copy()
        clin["radiation"] = (clin["radiation_therapy"] == "YES").astype(int)
        clin["pharma_therapy"] = clin["pharma_therapy"].fillna("UNKNOWN")
        clin["margin_group"] = clin["margin_group"].fillna("NA/Unknown")
        _rec("6. Documented radiation therapy in clinical_PANCAN_followup (YES/NO)", clin)

        clin = clin[clin["gender"].isin(["MALE", "FEMALE"])].copy()
        clin["sex_male"] = (clin["gender"] == "MALE").astype(float)

        self.pathway_map = {sym: pway for sym, _, pway in IMMUNE_CHECKPOINT_PANEL}
        if expr_mode == "file":
            expr_path = Path(expr_path)
            sep = "\t" if expr_path.suffix.lower() in {".tsv", ".txt"} else ","
            expr_df = pd.read_csv(expr_path, sep=sep, index_col=0)
            expr_df.index = expr_df.index.astype(str).str.slice(0, 12)
            expr_df = expr_df.groupby(level=0).mean()
            genes = list(expr_df.columns)
            for g in genes:
                self.pathway_map.setdefault(g, "Custom Panel")
            clin = clin.set_index("bcr_patient_barcode").join(expr_df, how="inner").reset_index()
        elif expr_mode == "xena":
            expr_df = self._fetch_xena_panel(bad_rna_samples)
            genes = expr_df.isna().mean().loc[lambda s: s <= 0.05].index.tolist()
            clin = clin.set_index("bcr_patient_barcode").join(expr_df[genes], how="inner").reset_index()
        else:
            genes = [f"NullGene_{i:02d}" for i in range(100)]
            self.pathway_map = {g: "Synthetic Null" for g in genes}
            raw = self.rng.gamma(2.0, 2.0, size=(len(clin), len(genes)))
            clin = pd.concat([clin, pd.DataFrame(np.log2(raw + 1.0), columns=genes, index=clin.index)], axis=1)
        _rec(f"7. Matched QC-passing primary tumor RNA-seq ({len(genes)} genes)", clin)

        c_stats = clin.groupby("type").agg(n=("event", "size"), events=("event", "sum"), rt_rate=("radiation", "mean"))
        mask_c = (c_stats["n"] >= min_cancer_n) & (c_stats["events"] >= 5)
        if curative_rt_only:
            mask_c = mask_c & (c_stats["rt_rate"] >= 0.15) & (c_stats["rt_rate"] <= 0.85)
        clin = clin[clin["type"].isin(c_stats[mask_c].index)].copy()
        _rec("8. Curative-RT cancers (15-85% RT)" if curative_rt_only else f"8. Cancers with N>={min_cancer_n} & >=5 {endpoint} events", clin)

        clin["time_years"] = clin["time_days"] / 365.25
        clin["y"] = np.log(clin["time_years"])

        ajcc = self._parse_stage(clin["ajcc_pathologic_tumor_stage"])
        clin_stg = self._parse_stage(clin["clinical_stage"]) if "clinical_stage" in clin.columns else pd.Series(np.nan, index=clin.index)
        clin["stage"] = ajcc.combine_first(clin_stg)
        staged_cancers = set(clin.groupby("type")["stage"].apply(lambda s: s.notna().mean()).loc[lambda s: s >= 0.05].index)
        clin["stage_cat"] = np.where(~clin["type"].isin(staged_cancers), 0, np.where(clin["stage"].notna(), 1, 2))
        clin.loc[clin["stage_cat"] == 0, "stage"] = np.nan

        clin["age_raw"] = pd.to_numeric(clin["age_at_initial_pathologic_diagnosis"], errors="coerce")
        clin["age_raw"] = clin["age_raw"].fillna(clin.groupby("type")["age_raw"].transform("median")).fillna(clin["age_raw"].median())

        grade_raw = clin["histological_grade"].fillna("").astype(str).str.strip().str.upper() if "histological_grade" in clin.columns else pd.Series("", index=clin.index)
        clin["grade_group"] = np.where(grade_raw.isin({"G3", "G4", "HIGH GRADE"}), "High (G3/G4)", np.where(grade_raw.isin({"G1", "G2", "GB", "LOW GRADE"}), "Low/Int (G1/G2)", "NA/Unknown"))
        race_raw = clin["race"].fillna("").astype(str).str.strip().str.upper() if "race" in clin.columns else pd.Series("", index=clin.index)
        clin["race_group"] = np.where(race_raw == "WHITE", "White", np.where(race_raw == "BLACK OR AFRICAN AMERICAN", "Black/AA", np.where(race_raw == "ASIAN", "Asian", "Other/Unknown")))
        dx_yr = pd.to_numeric(clin["initial_pathologic_dx_year"], errors="coerce") if "initial_pathologic_dx_year" in clin.columns else pd.Series(np.nan, index=clin.index)
        dx_yr = dx_yr.fillna(dx_yr.median() if dx_yr.notna().any() else 2010.0)
        clin["dx_year_raw"] = dx_yr
        clin["dx_year_z"] = np.clip((dx_yr - dx_yr.mean()) / (dx_yr.std() or 1.0), -4.0, 4.0)

        for g in genes:
            clin[g] = clin[g].fillna(clin.groupby("type")[g].transform("median")).fillna(clin[g].median())
        global_sd = clin[genes].std()
        grp_mean = clin.groupby("type")[genes].transform("mean")
        grp_sd = clin.groupby("type")[genes].transform("std")
        for g in genes:
            safe_sd = np.where(grp_sd[g] > 1e-3, grp_sd[g], max(global_sd[g], 1e-3))
            clin[g] = np.clip((clin[g] - grp_mean[g]) / safe_sd, -5.0, 5.0)

        clin = clin.reset_index(drop=True)
        attrition_df = pd.DataFrame(attrition)
        attrition_df["dropped"] = -attrition_df["n_patients"].diff().fillna(0).astype(int)
        attrition_df.to_csv(self.output_dir / "cohort_attrition.csv", index=False)
        self.logger.info(
            f"[{endpoint}] Cohort Ready: N={len(clin):,} | Events={clin['event'].sum():,} ({clin['event'].mean():.1%}) | "
            f"Irradiated={clin['radiation'].sum():,} ({clin['radiation'].mean():.1%}) | Cancers={clin['type'].nunique()} | Genes={len(genes)}"
        )
        return clin, genes, attrition_df

    def run_eda(self, df: pd.DataFrame) -> None:
        eda_df = df.copy()
        eda_df["stage_str"] = (
            eda_df["stage"].map({1.0: "Stage I", 2.0: "Stage II", 3.0: "Stage III", 4.0: "Stage IV"})
            .fillna(pd.Series(np.where(eda_df["stage_cat"] == 0, "Not Applicable", "Missing"), index=eda_df.index))
        )
        ev_lbl, tm_lbl = f"{self.endpoint}_event", f"{self.endpoint}_years"
        eda_df[ev_lbl], eda_df[tm_lbl] = eda_df["event"], eda_df["time_years"]
        TableOne(
            eda_df,
            columns=["age_raw", "gender", "race_group", "dx_year_raw", "stage_str", "grade_group", "margin_group", "pharma_therapy", ev_lbl, tm_lbl, "radiation"],
            categorical=["gender", "race_group", "stage_str", "grade_group", "margin_group", "pharma_therapy", ev_lbl, "radiation"],
            nonnormal=["age_raw", "dx_year_raw", tm_lbl], groupby="radiation", pval=False, smd=True,
        ).to_csv(self.output_dir / "table_one.csv")

        fig, ax = plt.subplots(figsize=(9, 5.8), dpi=120)
        for rval, lbl, col in [(0, "No Radiation", "#2b5c8f"), (1, "Radiation Therapy", "#c0392b")]:
            sub = df[df["radiation"] == rval]
            t, s, lo, hi = kaplan_meier(sub["time_years"].values, sub["event"].values)
            ax.step(t, s, where="post", color=col, lw=2.1, label=f"{lbl} (n={len(sub):,})")
            ax.fill_between(t, lo, hi, step="post", color=col, alpha=0.16)
        ax.set_xlim(0, 10); ax.set_ylim(0, 1.02); ax.set_xlabel(f"{self.endpoint} Time (Years)")
        ax.set_ylabel(f"Kaplan–Meier {self.endpoint} Probability")
        ax.set_title(f"Descriptive Pan-Cancer {self.endpoint} Curves by Radiation Status (Unadjusted KM)", fontsize=11.5)
        ax.legend(frameon=True); ax.grid(alpha=0.25); plt.tight_layout()
        plt.savefig(self.output_dir / "eda_kaplan_meier.png", dpi=150); plt.close()

    def _build_clinical_matrices(self, df: pd.DataFrame) -> dict:
        cancer_types = sorted(df["type"].unique())
        self.cancer_types = cancer_types
        cancer_idx = df["type"].map({c: i + 1 for i, c in enumerate(cancer_types)}).to_numpy(np.int64)

        staged_cancers = sorted(df.loc[df["stage_cat"] > 0, "type"].unique())
        staged_map_name = {c: i + 1 for i, c in enumerate(staged_cancers)}
        staged_cancer_map = np.array([staged_map_name.get(c, 0) for c in cancer_types], np.int64)

        stage_counts = np.zeros((len(staged_cancers), 4), np.int64)
        for c_name, grp in df[df["stage_cat"] == 1].groupby("type"):
            js = staged_map_name[c_name] - 1
            for s in (1, 2, 3, 4):
                stage_counts[js, s - 1] = int((grp["stage"] == s).sum())

        stage_cat = df["stage_cat"].to_numpy(np.int64)
        event = df["event"].to_numpy(np.int64)
        radiation = df["radiation"].to_numpy(np.float64)
        det_mask = stage_cat != 2

        self.age_rcs = OrthogonalRCS(knot_probs=(0.05, 0.35, 0.65, 0.95))
        X_age = self.age_rcs.fit_transform(df["age_raw"].to_numpy(np.float64))
        self.X_age = X_age

        sex_male = df["sex_male"].to_numpy(np.float64)
        pharma_yes = (df["pharma_therapy"] == "YES").to_numpy(np.float64)
        pharma_unk = (df["pharma_therapy"] == "UNKNOWN").to_numpy(np.float64)
        grade_high = (df["grade_group"] == "High (G3/G4)").to_numpy(np.float64)
        grade_na = (df["grade_group"] == "NA/Unknown").to_numpy(np.float64)
        margin_pos = (df["margin_group"] == "Positive (R1/R2)").to_numpy(np.float64)
        margin_na = (df["margin_group"] == "NA/Unknown").to_numpy(np.float64)
        race_black = (df["race_group"] == "Black/AA").to_numpy(np.float64)
        race_asian = (df["race_group"] == "Asian").to_numpy(np.float64)
        race_other = (df["race_group"] == "Other/Unknown").to_numpy(np.float64)
        dx_year_z = df["dx_year_z"].to_numpy(np.float64)

        cov_dict = {
            "Male (vs. Female)": sex_male, "Systemic Tx: YES (vs. NO)": pharma_yes, "Systemic Tx: Unknown": pharma_unk,
            "Grade: High G3/G4 (vs. G1/G2)": grade_high, "Grade: NA/Unknown": grade_na,
            "Margin: Positive R1/R2 (vs. R0)": margin_pos, "Margin: NA/Unknown": margin_na,
            "Race: Black/AA (vs. White)": race_black, "Race: Asian (vs. White)": race_asian, "Race: Other/Unknown": race_other,
            "Diagnosis Year (+1 SD)": dx_year_z,
            "Age × Radiation": X_age[:, 0] * radiation, "Male × Radiation": sex_male * radiation,
            "Systemic Tx × Radiation (ChemoRT)": pharma_yes * radiation, "High Grade × Radiation": grade_high * radiation,
            "Positive Margin × Radiation": margin_pos * radiation, "Diagnosis Year × Radiation": dx_year_z * radiation,
        }
        valid_cov = [(k, v) for k, v in cov_dict.items() if np.std(v) > 1e-6]
        self.cov_names = [k for k, _ in valid_cov]
        X_cov = np.column_stack([v for _, v in valid_cov])
        self.X_cov = X_cov

        idx_det_obs = np.where(det_mask & (event == 1))[0] + 1
        idx_det_cens = np.where(det_mask & (event == 0))[0] + 1
        idx_latent = np.where(stage_cat == 2)[0] + 1

        return {
            "N": int(len(df)), "J": int(len(cancer_types)), "J_staged": int(len(staged_cancers)),
            "P_age": int(X_age.shape[1]), "P_cov": int(X_cov.shape[1]),
            "radiation": radiation, "X_age": X_age, "X_cov": X_cov,
            "cov_prior_sd": np.full(len(self.cov_names), 0.50, dtype=np.float64),
            "y": df["y"].to_numpy(np.float64), "event": event, "cancer_idx": cancer_idx,
            "stage_cat": stage_cat, "stage": df["stage"].fillna(0).to_numpy(np.int64),
            "staged_cancer_map": staged_cancer_map, "stage_counts": stage_counts,
            "N_det_obs": int(len(idx_det_obs)), "idx_det_obs": idx_det_obs.astype(np.int64),
            "N_det_cens": int(len(idx_det_cens)), "idx_det_cens": idx_det_cens.astype(np.int64),
            "N_latent": int(len(idx_latent)), "idx_latent": idx_latent.astype(np.int64),
            "slab_scale": 2.0, "slab_df": 4.0,
            "N_eff_inter": float(max(1, int(((event == 1) & (radiation == 1)).sum()))),
        }

    def _export_single_model(
        self, label: str, fam: str, rep_name: str, idata, loo_obj, df: pd.DataFrame, ckpt_dir: Path, maxdepth: int
    ) -> tuple[pd.DataFrame, dict]:
        from pancancer_aft.arviz_compat import save_chain_trace_plot

        ckpt_dir.mkdir(parents=True, exist_ok=True)
        is_cox = fam == "cox_ph"
        spec = self.specs[rep_name]

        if loo_obj is not None:
            with (ckpt_dir / "loo.pkl").open("wb") as fh:
                pickle.dump(loo_obj, fh)

        sum_df = self._summarize_interactions(idata, spec.feature_names, is_gene_model=rep_name.startswith("genes_"))
        sum_df.to_csv(ckpt_dir / "summary.csv", index=False)

        diag_vars = (
            ["mu_log_h0", "tau_rw", "tau_h0_shape", "mu_rad", "tau_cancer", "rho_alpha_rad",
             "beta_age", "beta_cov", "beta_stage", "beta_stage_rad", "delta_stage",
             "tau_feat", "tau_inter", "m_eff_inter", "alpha_j", "beta_rad_j", "beta_feat", "beta_inter"]
            if is_cox else
            ["mu_alpha", "mu_rad", "tau_cancer", "rho_alpha_rad", "mu_log_sigma", "tau_log_sigma",
             "beta_age", "beta_cov", "beta_stage", "beta_stage_rad", "delta_stage",
             "tau_feat", "tau_inter", "m_eff_inter", "alpha_j", "beta_rad_j", "sigma_j", "beta_feat", "beta_inter"]
        )
        max_rhat = float(max(np.nanmax(a) for a in extract_metric_arrays(az.rhat(idata, var_names=diag_vars))))
        min_ess_bulk = float(min(np.nanmin(a) for a in extract_metric_arrays(az.ess(idata, var_names=diag_vars, method="bulk"))))
        min_ess_tail = float(min(np.nanmin(a) for a in extract_metric_arrays(az.ess(idata, var_names=diag_vars, method="tail"))))

        ss = idata.sample_stats
        n_div = int(ss["diverging"].sum().item()) if "diverging" in ss else 0
        n_maxdepth = int(ss["reached_max_treedepth"].sum().item()) if "reached_max_treedepth" in ss else (
            int((ss["depth"] >= maxdepth).sum().item()) if "depth" in ss else 0
        )
        bfmi_vals = compute_bfmi(idata)
        min_bfmi = min(bfmi_vals) if bfmi_vals else np.nan

        if loo_obj is not None:
            elpd_loo = float(getattr(loo_obj, "elpd_loo", getattr(loo_obj, "elpd")))
            elpd_loo_se = float(loo_obj.se)
            p_loo = float(getattr(loo_obj, "p_loo", getattr(loo_obj, "p")))
            pk = getattr(loo_obj, "pareto_k", None)
            n_high_k = int((np.asarray(pk.values) > 0.7).sum()) if pk is not None else 0
        else:
            elpd_loo, elpd_loo_se, p_loo, n_high_k = np.nan, np.nan, np.nan, 0

        mu_mean = idata.posterior["mu_pred"].mean(dim=("chain", "draw")).values
        c_overall = harrell_c_index(df["time_years"].values, df["event"].values, mu_mean)
        wc, ww = [], []
        for _, grp in df.groupby("type"):
            if grp["event"].sum() >= 10:
                ci = harrell_c_index(grp["time_years"].values, grp["event"].values, mu_mean[grp.index.to_numpy()])
                if not np.isnan(ci):
                    wc.append(ci); ww.append(grp["event"].sum())
        c_within = float(np.average(wc, weights=ww)) if wc else np.nan

        report = {
            "endpoint": self.endpoint,
            "selected_model": label, "selected_family": fam, "selected_representation": rep_name,
            "n_divergences": n_div, "n_maxdepth_hits": n_maxdepth,
            "max_rhat": max_rhat, "min_ess_bulk": min_ess_bulk, "min_ess_tail": min_ess_tail,
            "bfmi_per_chain": bfmi_vals, "min_bfmi": min_bfmi,
            "elpd_loo": elpd_loo, "elpd_loo_se": elpd_loo_se, "p_loo": p_loo, "n_pareto_k_gt_0.7": n_high_k,
            "c_index_overall": c_overall, "c_index_within_cancer": c_within,
            "passed_strict_gates": bool(
                n_div == 0 and max_rhat < 1.01 and min_ess_bulk > 400
                and min_ess_tail > 400 and (np.isnan(min_bfmi) or min_bfmi > 0.3)
            ),
        }
        (ckpt_dir / "diagnostics_report.json").write_text(json.dumps(report, indent=2))

        global_vars = (
            ["mu_log_h0", "tau_rw", "tau_h0_shape", "mu_rad", "tau_cancer", "rho_alpha_rad",
             "beta_age", "beta_cov", "beta_stage", "beta_stage_rad", "delta_stage", "tau_feat", "tau_inter", "m_eff_inter"]
            if is_cox else
            ["mu_alpha", "mu_rad", "tau_cancer", "rho_alpha_rad", "mu_log_sigma", "tau_log_sigma",
             "beta_age", "beta_cov", "beta_stage", "beta_stage_rad", "delta_stage", "tau_feat", "tau_inter", "m_eff_inter"]
        )
        glob_sum = summary_95(idata, global_vars)
        rename_idx = {
            idx: f"cov: {self.cov_names[int(m.group(1))]}"
            for idx in glob_sum.index
            if (m := re.match(r"^beta_cov\[(\d+)\]$", str(idx))) and int(m.group(1)) < len(self.cov_names)
        }
        glob_sum.rename(index=rename_idx).to_csv(ckpt_dir / "summary_global.csv")

        orig_out = self.output_dir
        self.output_dir = ckpt_dir
        try:
            rank_vars = ["mu_log_h0", "mu_rad", "beta_stage", "beta_stage_rad", "tau_rw", "m_eff_inter"] if is_cox else ["mu_alpha", "mu_rad", "beta_stage", "beta_stage_rad", "mu_log_sigma", "m_eff_inter"]
            save_az_plot(az.plot_rank(idata, var_names=rank_vars), ckpt_dir / "diag_rank_plots.png")
            if "energy" in ss:
                save_az_plot(az.plot_energy(idata), ckpt_dir / "diag_energy.png")

            g_items = [
                (v, idata.posterior[v].values, float(glob_sum.loc[v, "r_hat"]), float(glob_sum.loc[v, "ess_bulk"]))
                for v in rank_vars if v in idata.posterior and v in glob_sum.index
            ]
            save_chain_trace_plot(g_items, f"MCMC Chain Mixing — Global Parameters ({label})", ckpt_dir / "diag_trace_global.png")

            bi_vals = idata.posterior["beta_inter"].values
            f_items = [
                (r["feature"], bi_vals[:, :, spec.feature_names.index(r["feature"])], float(r["r_hat"]), float(r["ess_bulk"]))
                for _, r in sum_df.head(6).iterrows()
            ]
            save_chain_trace_plot(f_items, f"MCMC Chain Mixing — Top 6 × Radiation Interactions ({label})", ckpt_dir / "diag_trace_top_features.png")

            self._plot_survival_ppc(idata, df, label)
            self._plot_clinical_and_cancer(idata, df, is_cox=is_cox)
            if rep_name == "pathways_rcs":
                self._plot_rcs_curves(idata, spec, f"10 Mechanistic Radio-Immune Pathway Axes × Radiation Curves ({self.endpoint})", "plot_pathway_splines.png")
        finally:
            self.output_dir = orig_out

        (ckpt_dir / "done.flag").write_text("ok")
        return sum_df, report

    def run_suite(
        self,
        df: pd.DataFrame,
        genes: list[str],
        representations: tuple[str, ...] = ("genes_skeptical", "genes_student_t", "genes_ridge", "genes_horseshoe", "pathways_rcs", "pca_rcs", "kpca_rbf"),
        families: tuple[str, ...] = ("lognormal", "cox_ph"),
        prior_sensitivity_sds: tuple[float, ...] = (),
        chains: int = 4, tune: int = 1000, draws: int = 1000,
        target_accept: float = 0.95, maxdepth: int = 12,
        p0_hs: float = 15.0, inter_prior_sd: float = 0.10,
    ):
        self.genes = list(genes)
        base_data = self._build_clinical_matrices(df)

        self.logger.info(f"Running 100% Bayesian single-gene posterior screen ({len(genes)} genes)...")
        single_df = run_single_gene_aft_screen(df, genes, self.pathway_map, self.X_age, self.X_cov, inter_prior_sd=inter_prior_sd)
        single_df.to_csv(self.output_dir / "single_gene_screen.csv", index=False)

        self.logger.info("Building 10-Pathway PC1+RCS, Linear PCA+RCS, and RBF Kernel PCA representations...")
        res_rep = build_all_representations(df, genes, self.pathway_map, n_pcs=10, n_kpcs=10, p0_hs=p0_hs, seed=self.seed)
        if len(res_rep) == 5:
            specs, pw_info, pca_load, kpca_corr, kpca_mat = res_rep
            self.kpca_loadings_mat = kpca_mat
            kpca_mat.to_csv(self.output_dir / "kpca_gene_loadings_full.csv", index=False)
        else:
            specs, pw_info, pca_load, kpca_corr = res_rep
        self.specs = specs
        self.kpca_corr_df = kpca_corr
        pw_info.to_csv(self.output_dir / "pathway_definitions.csv", index=False)
        pca_load.to_csv(self.output_dir / "pca_loadings.csv", index=False)
        kpca_corr.to_csv(self.output_dir / "kpca_gene_correlations.csv", index=False)

        compiled_aft, compiled_cox, cox_grid = None, None, None
        extra_kwargs = {"low_rank_modified_mass_matrix": True} if "low_rank_modified_mass_matrix" in inspect.signature(nutpie.sample).parameters else {}
        loo_objs, summaries, diag_reports, ckpt_dirs, meta_lookup = {}, {}, {}, {}, {}

        for fam in families:
            for rep_name in representations:
                spec = specs[rep_name]
                label = f"{fam}__{rep_name}"
                ckpt_dir = self.cache_dir / "models" / f"{self.endpoint}_{label}_c{chains}d{draws}_s{inter_prior_sd:.2f}"
                meta_lookup[label] = (fam, rep_name)
                ckpt_dirs[label] = ckpt_dir

                if (ckpt_dir / "done.flag").exists() and (ckpt_dir / "summary.csv").exists():
                    self.logger.info(f"Loaded cached checkpoint [{label.upper()}] — skipping MCMC.")
                    if (ckpt_dir / "loo.pkl").exists():
                        with (ckpt_dir / "loo.pkl").open("rb") as fh:
                            loo_objs[label] = pickle.load(fh)
                    summaries[label] = pd.read_csv(ckpt_dir / "summary.csv")
                    diag_reports[label] = json.loads((ckpt_dir / "diagnostics_report.json").read_text())
                    continue

                if fam == "cox_ph" and compiled_cox is None:
                    self.logger.info(f"Compiling Stratified Bayesian Cox PH Stan model: {self.cox_stan_file.name}")
                    compiled_cox = nutpie.compile_stan_model(code=self.cox_stan_file.read_text(), extra_stanc_args=["--O1"])
                    T_obs = df["time_years"].to_numpy(dtype=np.float64)
                    ev_times = T_obs[df["event"].to_numpy() == 1]
                    B = 8
                    cutpoints = np.concatenate(([0.0], np.unique(np.quantile(ev_times, np.linspace(1.0 / B, (B - 1.0) / B, B - 1)))))
                    B_eff = len(cutpoints)
                    widths = np.diff(cutpoints)
                    interval_idx = np.searchsorted(cutpoints[1:], T_obs, side="left") + 1
                    exposure = np.zeros((len(df), B_eff), dtype=np.float64)
                    for b in range(B_eff - 1):
                        exposure[:, b] = np.maximum(0.0, np.minimum(T_obs, cutpoints[b + 1]) - cutpoints[b])
                    exposure[:, B_eff - 1] = np.maximum(0.0, T_obs - cutpoints[B_eff - 1])
                    cox_grid = {"B": int(B_eff), "cutpoints": cutpoints, "widths": widths, "interval_idx": interval_idx.astype(np.int64), "exposure": exposure}
                elif fam != "cox_ph" and compiled_aft is None:
                    self.logger.info(f"Compiling AFT Stan model via nutpie/BridgeStan: {self.stan_file.name}")
                    compiled_aft = nutpie.compile_stan_model(code=self.stan_file.read_text(), extra_stanc_args=["--O1"])

                common = {
                    **base_data, "inter_prior": int(spec.inter_prior), "M": int(spec.X.shape[1]),
                    "X_feat": spec.X, "prior_scale_mult": spec.prior_scale_mult,
                    "p0": float(spec.p0), "inter_prior_sd": float(inter_prior_sd),
                }
                model_inst = compiled_cox.with_data(**common, **cox_grid) if fam == "cox_ph" else compiled_aft.with_data(**common, family=int(AFT_FAMILIES[fam]))
                self.logger.info(f"Sampling [{self.endpoint} | {label.upper()}] (M={spec.X.shape[1]}, s={inter_prior_sd:.2f}, {chains}x{draws})...")
                idata = nutpie.sample(
                    model_inst, chains=chains, tune=tune, draws=draws,
                    target_accept=target_accept, maxdepth=maxdepth, seed=self.seed, **extra_kwargs,
                )
                move_var_to_group(idata, "log_lik", "log_likelihood", "y")
                move_var_to_group(idata, "y_rep", "posterior_predictive", "y")

                try:
                    loo_obj = az.loo(idata, var_name="y", pointwise=True)
                    loo_objs[label] = loo_obj
                except Exception as exc:
                    self.logger.warning(f"PSIS-LOO failed for {label}: {exc}")
                    loo_obj = None

                sum_df, rep_diag = self._export_single_model(label, fam, rep_name, idata, loo_obj, df, ckpt_dir, maxdepth)
                summaries[label] = sum_df
                diag_reports[label] = rep_diag

                del idata
                gc.collect()

        comp_df = compare_models(loo_objs, var_name="y")
        comp_df.to_csv(self.output_dir / "model_comparison_loo.csv")
        best_label = str(comp_df.index[0])
        best_fam, best_rep = meta_lookup[best_label]
        self.logger.info(f"Top-ranked model by PSIS-LOO: {best_label.upper()}")

        bundle = {"summaries": summaries, "diags": diag_reports, "ckpt_dirs": ckpt_dirs}
        return best_label, best_fam, best_rep, bundle, comp_df, single_df

    def _summarize_interactions(self, idata, feature_names: list[str], is_gene_model: bool, rope: float = 0.05) -> pd.DataFrame:
        beta_flat = idata.posterior["beta_inter"].stack(sample=("chain", "draw")).values
        kappa_flat = idata.posterior["kappa_inter"].stack(sample=("chain", "draw")).values
        az_inter = summary_95(idata, ["beta_inter"])
        rows = []
        for i, fname in enumerate(feature_names):
            d = beta_flat[i]
            pd_val = float(max((d > 0).mean(), (d < 0).mean()))
            q025, q25, q50, q75, q975 = np.percentile(d, [2.5, 25, 50, 75, 97.5])
            rows.append({
                "feature": fname, "gene": fname if is_gene_model else "",
                "pathway": self.pathway_map.get(fname, "Axis / Component") if is_gene_model else "Axis / Component",
                "mean_logTR": float(d.mean()), "sd_logTR": float(d.std()),
                "q025": float(q025), "q25": float(q25), "median_logTR": float(q50), "q75": float(q75), "q975": float(q975),
                "time_ratio_median": float(np.exp(q50)), "time_ratio_q025": float(np.exp(q025)), "time_ratio_q975": float(np.exp(q975)),
                "pd": pd_val, "lfsr": 1.0 - pd_val, "rope_prob": float((np.abs(d) < rope).mean()),
                "mean_shrinkage_kappa": float(kappa_flat[i].mean()),
                "r_hat": float(az_inter["r_hat"].iloc[i]), "ess_bulk": float(az_inter["ess_bulk"].iloc[i]),
            })
        return pd.DataFrame(rows).sort_values(by=["lfsr", "mean_shrinkage_kappa"]).reset_index(drop=True)

    def _plot_kpca_loadings_and_heatmap(self, kpca_sum_df: pd.DataFrame) -> None:
        if getattr(self, "kpca_loadings_mat", None) is None or self.kpca_corr_df is None:
            return
        lmat = self.kpca_loadings_mat.set_index("gene")
        corr_meta = self.kpca_corr_df.set_index("component")
        top4_kpcs = kpca_sum_df.head(4)["feature"].tolist()
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=120)
        for ax, kname in zip(axes.ravel(), top4_kpcs):
            row_sum = kpca_sum_df[kpca_sum_df["feature"] == kname].iloc[0]
            s_load = lmat[kname]
            combined = pd.concat([s_load.nsmallest(6), s_load.nlargest(6)]).sort_values()
            cols = ["#1e8449" if v > 0 else "#b03a2e" for v in combined.values]
            y_pos = np.arange(len(combined))
            ax.barh(y_pos, combined.values, color=cols, alpha=0.85, edgecolor="white")
            ax.axvline(0, color="black", lw=1.0)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([f"{g} [{lmat.loc[g, 'pathway']}]" for g in combined.index], fontsize=8.0)
            nl_idx = corr_meta.loc[kname, "nonlinearity_index"] if "nonlinearity_index" in corr_meta.columns else float("nan")
            ax.set_xlabel("Spearman Loading with kPC")
            ax.set_title(f"{kname} × RT: log-TR={row_sum['median_logTR']:+.3f} (lfsr={row_sum['lfsr']:.3f}) | NL={nl_idx:.2f}", fontsize=10.0, fontweight="bold")
            ax.grid(axis="x", alpha=0.25)
        fig.suptitle(f"RBF Kernel PCA Gene Loadings for Top 4 Radiation-Interacting kPCs ({self.endpoint})", fontsize=13, fontweight="bold")
        plt.tight_layout(); plt.savefig(self.output_dir / "plot_kpca_loadings.png", dpi=150); plt.close()

        kpc_cols = [c for c in lmat.columns if c.startswith("kPC")]
        top30_genes = lmat[kpc_cols].abs().max(axis=1).nlargest(30).index.tolist()
        sub_mat = lmat.loc[top30_genes, kpc_cols]
        fig, ax = plt.subplots(figsize=(10.5, 9.5), dpi=120)
        im = ax.imshow(sub_mat.values, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
        ax.set_xticks(range(len(kpc_cols))); ax.set_xticklabels(kpc_cols, fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(top30_genes))); ax.set_yticklabels([f"{g} [{lmat.loc[g, 'pathway']}]" for g in top30_genes], fontsize=8.2)
        cbar = plt.colorbar(im, ax=ax, shrink=0.75); cbar.set_label("Spearman Gene Loading (ρ)")
        ax.set_title("RBF Kernel PCA Gene-Loading Heatmap (Top 30 Manifold-Driving Genes)", fontsize=12, fontweight="bold")
        plt.tight_layout(); plt.savefig(self.output_dir / "plot_kpca_heatmap.png", dpi=150); plt.close()

    def run_diagnostics_and_reports(
        self, best_label: str, best_fam: str, best_rep: str, bundle: dict, single_df: pd.DataFrame, df: pd.DataFrame, maxdepth: int = 12
    ) -> dict:
        summaries = bundle["summaries"]
        ckpt_dirs = bundle["ckpt_dirs"]
        report = dict(bundle["diags"][best_label])
        best_dir = ckpt_dirs[best_label]

        for fname in (
            "diagnostics_report.json", "summary_global.csv", "diag_rank_plots.png",
            "diag_energy.png", "diag_trace_global.png", "diag_trace_top_features.png",
            "ppc_survival.png", "plot_clinical_effects.png", "plot_age_spline.png",
            "plot_cancer_radiation_slopes.png",
        ):
            src = best_dir / fname
            if src.exists():
                shutil.copy2(src, self.output_dir / fname)

        is_best_cox = best_fam == "cox_ph"
        aft_fams = [k.split("__")[0] for k in summaries if not k.startswith("cox_ph__")]
        aft_fam_primary = best_fam if not is_best_cox else (aft_fams[0] if aft_fams else best_fam)

        primary_gene_df, st_df, ridge_df, hs_df = None, None, None, None
        for rep_name in ("genes_skeptical", "genes_student_t", "genes_ridge", "genes_horseshoe", "pathways_rcs", "pca_rcs", "kpca_rbf"):
            key = f"{aft_fam_primary}__{rep_name}"
            if key not in summaries:
                continue
            sum_df = summaries[key].copy()

            if rep_name == "kpca_rbf" and self.kpca_corr_df is not None:
                sum_df = sum_df.merge(self.kpca_corr_df, left_on="feature", right_on="component", how="left")
                sum_df.to_csv(self.output_dir / "summary_kpca_rbf.csv", index=False)
                self._plot_forest(sum_df, f"RBF Kernel PCA Components × Radiation ({self.endpoint})", "plot_kpca_effects.png", is_gene=False, is_cox=(aft_fam_primary == "cox_ph"))
                self._plot_kpca_loadings_and_heatmap(sum_df)
                continue

            sum_df.to_csv(self.output_dir / f"summary_{rep_name}.csv", index=False)
            if rep_name == "genes_skeptical":
                primary_gene_df = sum_df
                sum_df.to_csv(self.output_dir / "summary_interactions.csv", index=False)
                self._plot_forest(sum_df.head(25), f"Top 25 Radio-Immune × Radiation — {aft_fam_primary.upper()} Skeptical Prior ({self.endpoint})", "plot_interactions.png", is_gene=True, is_cox=(aft_fam_primary == "cox_ph"))
            elif rep_name == "genes_student_t":
                st_df = sum_df
                if primary_gene_df is None:
                    primary_gene_df = sum_df
                    sum_df.to_csv(self.output_dir / "summary_interactions.csv", index=False)
                    self._plot_forest(sum_df.head(25), f"Top 25 Radio-Immune × Radiation — {aft_fam_primary.upper()} Student-t4 ({self.endpoint})", "plot_interactions.png", is_gene=True, is_cox=(aft_fam_primary == "cox_ph"))
            elif rep_name == "genes_ridge":
                ridge_df = sum_df
                if primary_gene_df is None:
                    primary_gene_df = sum_df
                    sum_df.to_csv(self.output_dir / "summary_interactions.csv", index=False)
                    self._plot_forest(sum_df.head(25), f"Top 25 Radio-Immune × Radiation — {aft_fam_primary.upper()} Ridge ({self.endpoint})", "plot_interactions.png", is_gene=True, is_cox=(aft_fam_primary == "cox_ph"))
            elif rep_name == "genes_horseshoe":
                hs_df = sum_df
                if primary_gene_df is None:
                    primary_gene_df = sum_df
                    sum_df.to_csv(self.output_dir / "summary_interactions.csv", index=False)
                    self._plot_forest(sum_df.head(25), f"Top 25 Radio-Immune × Radiation — {aft_fam_primary.upper()} Cauchy HS ({self.endpoint})", "plot_interactions.png", is_gene=True, is_cox=(aft_fam_primary == "cox_ph"))
            elif rep_name == "pathways_rcs":
                self._plot_forest(sum_df, f"10 Radio-Immune Pathway Axes × Radiation (3-Knot Harrell RCS, {self.endpoint})", "plot_pathways.png", is_gene=False, is_cox=(aft_fam_primary == "cox_ph"))
                pw_plot = ckpt_dirs[key] / "plot_pathway_splines.png"
                if pw_plot.exists():
                    shutil.copy2(pw_plot, self.output_dir / "plot_pathway_splines.png")
            elif rep_name == "pca_rcs":
                self._plot_forest(sum_df, f"Top Linear PCs × Radiation (3-Knot Harrell RCS, {self.endpoint})", "plot_pca_effects.png", is_gene=False, is_cox=(aft_fam_primary == "cox_ph"))

        self._plot_method_comparison(single_df, primary_gene_df, ridge_df if ridge_df is not None else st_df, hs_df)

        cox_key = next((k for k in ("cox_ph__genes_skeptical", "cox_ph__genes_student_t", "cox_ph__genes_ridge", "cox_ph__genes_horseshoe") if k in summaries), None)
        if cox_key is not None:
            cox_df = summaries[cox_key].copy().rename(columns={
                "mean_logTR": "mean_logHR", "sd_logTR": "sd_logHR", "median_logTR": "median_logHR",
                "time_ratio_median": "hazard_ratio_median", "time_ratio_q025": "hazard_ratio_q025", "time_ratio_q975": "hazard_ratio_q975",
            })
            cox_df.to_csv(self.output_dir / "summary_cox_ph_genes.csv", index=False)

            top25 = cox_df.head(25).iloc[::-1]
            fig, ax = plt.subplots(figsize=(10.5, 9.8), dpi=120)
            ax.axvspan(-0.05, 0.05, color="#dddddd", alpha=0.5, label="ROPE (±0.05)")
            ax.axvline(0, color="black", lw=1.2, alpha=0.7)
            for yi, (_, r) in enumerate(top25.iterrows()):
                col = "#1e8449" if r["median_logHR"] < 0 else "#b03a2e"
                ax.plot([r["q025"], r["q975"]], [yi, yi], color=col, lw=1.5, alpha=0.75)
                ax.plot([r["q25"], r["q75"]], [yi, yi], color=col, lw=4.2)
                ax.scatter([r["median_logHR"]], [yi], color="white", edgecolor=col, s=40, zorder=5)
            ax.set_yticks(range(len(top25)))
            ax.set_yticklabels([f"{r['gene']} [{r['pathway']}] (HR={r['hazard_ratio_median']:.2f}, lfsr={r['lfsr']:.3f})" for _, r in top25.iterrows()], fontsize=8.3)
            ax.set_xlabel(f"Stratified Bayesian Cox PH × Radiation Log Hazard Ratio (<0 = Radiosensitizing, {self.endpoint})")
            ax.set_title(f"Top 25 Radio-Immune × Radiation Interactions — Stratified Bayesian Cox PH ({self.endpoint})", fontsize=11.5, fontweight="bold")
            ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.25)
            plt.tight_layout(); plt.savefig(self.output_dir / "plot_cox_ph_interactions.png", dpi=150); plt.close()

            if primary_gene_df is not None and aft_fam_primary != "cox_ph":
                m = cox_df[["gene", "pathway", "median_logHR", "lfsr"]].merge(
                    primary_gene_df[["gene", "median_logTR", "lfsr"]], on="gene", suffixes=("_cox", "_aft")
                )
                rho = float(stats.spearmanr(-m["median_logHR"], m["median_logTR"]).statistic)
                report["cox_aft_spearman_rho"] = rho
                (self.output_dir / "diagnostics_report.json").write_text(json.dumps(report, indent=2))
                fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=120)
                ax.axhline(0, color="gray", ls=":", lw=1.0); ax.axvline(0, color="gray", ls=":", lw=1.0)
                ax.scatter(-m["median_logHR"], m["median_logTR"], c="#1f618d", alpha=0.75, s=42, edgecolor="white")
                top_lbl = m.assign(score=(-m["median_logHR"]).abs() + m["median_logTR"].abs()).nlargest(14, "score")
                for _, r in top_lbl.iterrows():
                    ax.annotate(r["gene"], (-r["median_logHR"], r["median_logTR"]), xytext=(4, 3), textcoords="offset points", fontsize=8)
                ax.set_xlabel("Stratified Bayesian Cox PH (−log HR; >0 = Radiosensitizing)")
                ax.set_ylabel(f"{aft_fam_primary.upper()} AFT (+log TR; >0 = Radiosensitizing)")
                ax.set_title(f"Bayesian Cox PH vs. AFT Concordance Across {len(m)} Genes (Spearman ρ = {rho:.3f})", fontweight="bold")
                ax.grid(alpha=0.25); plt.tight_layout()
                plt.savefig(self.output_dir / "plot_cox_vs_aft.png", dpi=150); plt.close()

        return report

    def _plot_survival_ppc(self, idata, df: pd.DataFrame, label: str) -> None:
        y_rep = idata.posterior_predictive["y"].stack(sample=("chain", "draw")).values
        draw_idx = self.rng.choice(y_rep.shape[1], size=min(150, y_rep.shape[1]), replace=False)
        t_rep = np.exp(np.clip(y_rep[:, draw_idx], -20, 20))
        t_grid = np.linspace(0.0, 10.0, 200)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, dpi=120)
        for ax, rad_val, ttl in [(axes[0], 0, f"No Radiation ({label})"), (axes[1], 1, f"Radiation Therapy ({label})")]:
            mask = (df["radiation"] == rad_val).to_numpy()
            t_km, s_km, lo_km, hi_km = kaplan_meier(df.loc[mask, "time_years"].values, df.loc[mask, "event"].values)
            s_pred = np.array([(t_rep[mask, :] > t).mean(axis=0) for t in t_grid])
            ax.fill_between(t_grid, np.percentile(s_pred, 5, axis=1), np.percentile(s_pred, 95, axis=1), color="#3498db", alpha=0.25, label="Posterior Predictive 90% Band")
            ax.plot(t_grid, np.median(s_pred, axis=1), color="#1f618d", lw=2.0, ls="--", label="Posterior Predictive Median")
            ax.step(t_km, s_km, where="post", color="black", lw=2.2, label=f"Observed {self.endpoint} KM")
            ax.fill_between(t_km, lo_km, hi_km, step="post", color="black", alpha=0.12)
            ax.set_xlim(0, 10); ax.set_ylim(0, 1.02); ax.set_xlabel("Time (Years)"); ax.set_title(ttl, fontsize=10.5, fontweight="bold"); ax.grid(alpha=0.25); ax.legend(fontsize=8.5)
        axes[0].set_ylabel(f"{self.endpoint} Probability $S(t)$")
        plt.tight_layout(); plt.savefig(self.output_dir / "ppc_survival.png", dpi=150); plt.close()

    def _plot_clinical_and_cancer(self, idata, df: pd.DataFrame, is_cox: bool = False) -> None:
        scale_lbl = f"Log {self.endpoint} Hazard Ratio (<0 = Better)" if is_cox else f"Log {self.endpoint} Time Ratio (>0 = Better)"
        beta_age_flat = idata.posterior["beta_age"].stack(sample=("chain", "draw")).values
        beta_cov_flat = idata.posterior["beta_cov"].stack(sample=("chain", "draw")).values
        clin_items = [
            ("Global Radiation (μ_rad)", idata.posterior["mu_rad"].values.ravel()),
            ("Stage IV vs. I (Main)", idata.posterior["beta_stage"].values.ravel()),
            ("Stage × Radiation (Keller)", idata.posterior["beta_stage_rad"].values.ravel()),
            ("Age — Linear RCS (+1 SD)", beta_age_flat[0]),
        ] + [(n, beta_cov_flat[i]) for i, n in enumerate(self.cov_names)]
        clin_items = clin_items[::-1]

        fig, ax = plt.subplots(figsize=(10, max(6.8, 0.42 * len(clin_items))), dpi=120)
        for i, (lbl, d) in enumerate(clin_items):
            lo95, lo50, med, hi50, hi95 = np.percentile(d, [2.5, 25, 50, 75, 97.5])
            col = "#8e44ad" if ("×" in lbl or "Keller" in lbl) else "#1f618d"
            ax.plot([lo95, hi95], [i, i], color="#555555", lw=1.6); ax.plot([lo50, hi50], [i, i], color=col, lw=4.5)
            ax.scatter([med], [i], color="white", edgecolor=col, s=45, zorder=5)
        ax.axvline(0, color="#c0392b", ls="--", lw=1.4)
        ax.set_yticks(range(len(clin_items))); ax.set_yticklabels([c[0] for c in clin_items], fontsize=9.0)
        ax.set_xlabel(scale_lbl); ax.set_title(f"{self.endpoint}: Clinical Covariates (Blue) & Covariate × Radiation Controls (Purple)", fontweight="bold")
        ax.grid(axis="x", alpha=0.25); plt.tight_layout(); plt.savefig(self.output_dir / "plot_clinical_effects.png", dpi=150); plt.close()

        age_ref = float(np.median(df["age_raw"]))
        age_grid = np.linspace(float(np.quantile(df["age_raw"], 0.02)), float(np.quantile(df["age_raw"], 0.98)), 120)
        eff_age = (self.age_rcs.transform(age_grid) - self.age_rcs.transform(np.array([age_ref]))) @ beta_age_flat
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=120)
        ax.fill_between(age_grid, np.percentile(eff_age, 2.5, axis=1), np.percentile(eff_age, 97.5, axis=1), color="#2980b9", alpha=0.2, label="95% CrI")
        ax.fill_between(age_grid, np.percentile(eff_age, 25, axis=1), np.percentile(eff_age, 75, axis=1), color="#2980b9", alpha=0.4, label="50% CrI")
        ax.plot(age_grid, np.median(eff_age, axis=1), color="#154360", lw=2.2, label="Posterior Median")
        ax.axhline(0, color="black", ls=":", lw=1.1); ax.axvline(age_ref, color="#c0392b", ls="--", lw=1.1, label=f"Median ({age_ref:.0f} yrs)")
        ax.set_xlabel("Age at Diagnosis (Years)"); ax.set_ylabel(f"Partial {scale_lbl}"); ax.set_title(f"Nonlinear Age Effect on {self.endpoint} (4-Knot Harrell RCS)", fontweight="bold")
        ax.legend(); ax.grid(alpha=0.25); plt.tight_layout(); plt.savefig(self.output_dir / "plot_age_spline.png", dpi=150); plt.close()

        rad_j = idata.posterior["beta_rad_j"].stack(sample=("chain", "draw")).values
        cancers = np.asarray(self.cancer_types)
        order = np.argsort(np.median(rad_j, axis=1))
        fig, ax = plt.subplots(figsize=(9, max(6.5, 0.3 * len(cancers))), dpi=120)
        for pi, ci in enumerate(order):
            lo95, lo50, med, hi50, hi95 = np.percentile(rad_j[ci], [2.5, 25, 50, 75, 97.5])
            ax.plot([lo95, hi95], [pi, pi], color="#666666", lw=1.4); ax.plot([lo50, hi50], [pi, pi], color="#2e86c1", lw=3.8)
            ax.scatter([med], [pi], color="white", edgecolor="#1b4f72", s=28, zorder=5)
        mu_rad_med = float(np.median(idata.posterior["mu_rad"].values))
        ax.axvline(0, color="black", ls=":", lw=1.2); ax.axvline(mu_rad_med, color="#c0392b", ls="--", lw=1.4, label=f"Global Mean ({mu_rad_med:.2f})")
        ax.set_yticks(range(len(cancers))); ax.set_yticklabels(cancers[order], fontsize=8.5)
        ax.set_xlabel(f"Cancer-Specific Radiation {scale_lbl}"); ax.set_title(f"Covariate-Adjusted Radiation Effect Across TCGA Cancers ({self.endpoint})", fontweight="bold")
        ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.25); plt.tight_layout(); plt.savefig(self.output_dir / "plot_cancer_radiation_slopes.png", dpi=150); plt.close()

    def _plot_forest(self, sub_df: pd.DataFrame, title: str, filename: str, is_gene: bool, is_cox: bool = False, rope: float = 0.05) -> None:
        plot_df = sub_df.iloc[::-1]
        fig, ax = plt.subplots(figsize=(10.5, max(5.2, 0.42 * len(plot_df))), dpi=120)
        ax.axvspan(-rope, rope, color="#dddddd", alpha=0.5, label=f"ROPE (±{rope})")
        ax.axvline(0, color="black", lw=1.2, alpha=0.7)
        for y_i, (_, r) in enumerate(plot_df.iterrows()):
            sensitizing = (r["median_logTR"] < 0) if is_cox else (r["median_logTR"] > 0)
            col = "#1e8449" if sensitizing else "#b03a2e"
            ax.plot([r["q025"], r["q975"]], [y_i, y_i], color=col, lw=1.5, alpha=0.75)
            ax.plot([r["q25"], r["q75"]], [y_i, y_i], color=col, lw=4.2)
            ax.scatter([r["median_logTR"]], [y_i], color="white", edgecolor=col, s=40, zorder=5)
        labels = [
            f"{r['feature']} [{r['pathway']}] (lfsr={r['lfsr']:.3f}, κ={r['mean_shrinkage_kappa']:.2f})"
            if is_gene else f"{r['feature']} (lfsr={r['lfsr']:.3f}, κ={r['mean_shrinkage_kappa']:.2f})"
            for _, r in plot_df.iterrows()
        ]
        ax.set_yticks(range(len(plot_df))); ax.set_yticklabels(labels, fontsize=8.4)
        ax.set_xlabel(f"Covariate-Adjusted × Radiation ({'Log HR' if is_cox else 'Log TR'}, {self.endpoint})")
        ax.set_title(title, fontsize=11.5, fontweight="bold"); ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.25)
        plt.tight_layout(); plt.savefig(self.output_dir / filename, dpi=150); plt.close()

    def _plot_rcs_curves(self, idata, spec: FeatureSpec, title: str, filename: str) -> None:
        beta_flat = idata.posterior["beta_inter"].stack(sample=("chain", "draw")).values
        bases = spec.base_names
        ncols = 5 if len(bases) >= 9 else 4
        nrows = int(np.ceil(len(bases) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.2 * nrows), dpi=120)
        axes_flat = np.atleast_1d(axes).ravel()
        z_grid = np.linspace(-2.2, 2.2, 100)
        for ax, bname in zip(axes_flat, bases):
            rcs = spec.rcs_map[bname]
            i_lin, i_nl = spec.feature_names.index(f"{bname} [lin]"), spec.feature_names.index(f"{bname} [nl]")
            x_grid = rcs.mean_x + z_grid * rcs.sd_x
            Bg, B0 = rcs.transform(x_grid), rcs.transform(np.array([rcs.mean_x]))
            curve = (Bg[:, 0:1] - B0[:, 0:1]) * beta_flat[i_lin : i_lin + 1, :] + (Bg[:, 1:2] - B0[:, 1:2]) * beta_flat[i_nl : i_nl + 1, :]
            med = np.median(curve, axis=1)
            col = "#1e8449" if med[-1] > 0 else "#b03a2e"
            ax.fill_between(z_grid, np.percentile(curve, 2.5, axis=1), np.percentile(curve, 97.5, axis=1), color=col, alpha=0.18)
            ax.fill_between(z_grid, np.percentile(curve, 25, axis=1), np.percentile(curve, 75, axis=1), color=col, alpha=0.35)
            ax.plot(z_grid, med, color=col, lw=2.0)
            ax.axhline(0, color="black", ls=":", lw=1.0); ax.axvline(0, color="gray", ls="--", lw=0.8, alpha=0.5)
            ax.set_title(bname, fontsize=9.2, fontweight="bold"); ax.set_xlabel("Axis Score (SD)", fontsize=8.2); ax.set_ylabel("Δ RT Effect", fontsize=8.2); ax.grid(alpha=0.25)
        for ax in axes_flat[len(bases):]:
            ax.axis("off")
        fig.suptitle(title, fontsize=12.5, fontweight="bold")
        plt.tight_layout(); plt.savefig(self.output_dir / filename, dpi=150); plt.close()

    def _plot_method_comparison(
        self, single_df: pd.DataFrame, sk_df: Optional[pd.DataFrame], ridge_df: Optional[pd.DataFrame], hs_df: Optional[pd.DataFrame]
    ) -> None:
        top_genes = single_df.head(20)["gene"].tolist()[::-1]
        s_map = single_df.set_index("gene")
        sk_map = sk_df.set_index("gene") if sk_df is not None else None
        r_map = ridge_df.set_index("gene") if ridge_df is not None else None
        h_map = hs_df.set_index("gene") if hs_df is not None else None

        fig, ax = plt.subplots(figsize=(10.5, 9.6), dpi=120)
        ax.axvline(0, color="black", ls="--", lw=1.2, alpha=0.7)
        for i, g in enumerate(top_genes):
            sr = s_map.loc[g]
            ax.errorbar(sr["single_post_mean"], i + 0.27, xerr=[[sr["single_post_mean"] - sr["single_q025"]], [sr["single_q975"] - sr["single_post_mean"]]], fmt="o", color="#7f8c8d", alpha=0.75, capsize=2, ms=4.8, label="Single-Gene Bayesian Posterior (95% CrI)" if i == 0 else "")
            if sk_map is not None and g in sk_map.index:
                kr = sk_map.loc[g]
                ax.errorbar(kr["median_logTR"], i + 0.09, xerr=[[kr["median_logTR"] - kr["q025"]], [kr["q975"] - kr["median_logTR"]]], fmt="D", color="#1e8449", capsize=2, ms=5.0, label="Joint Skeptical Gene×RT Prior (95% CrI)" if i == 0 else "")
            if r_map is not None and g in r_map.index and r_map is not sk_map:
                rr = r_map.loc[g]
                ax.errorbar(rr["median_logTR"], i - 0.09, xerr=[[rr["median_logTR"] - rr["q025"]], [rr["q975"] - rr["median_logTR"]]], fmt="s", color="#1f618d", capsize=2, ms=5.0, label="Joint Hierarchical Ridge / Student-t4 (95% CrI)" if i == 0 else "")
            if h_map is not None and g in h_map.index:
                hr = h_map.loc[g]
                ax.errorbar(hr["median_logTR"], i - 0.27, xerr=[[hr["median_logTR"] - hr["q025"]], [hr["q975"] - hr["median_logTR"]]], fmt="^", color="#c0392b", capsize=2, ms=5.0, label="Joint True Cauchy Horseshoe (95% CrI)" if i == 0 else "")
        ax.set_yticks(range(len(top_genes)))
        ax.set_yticklabels([f"{g} (pd={s_map.loc[g, 'single_pd']:.2f}, BF10={s_map.loc[g, 'single_bf10']:.1f})" for g in top_genes], fontsize=8.5)
        ax.set_xlabel(f"Gene × Radiation Interaction (Log {self.endpoint} TR)")
        ax.set_title("Bayesian Shrinkage & Collinearity Audit: Single-Gene vs. Joint Skeptical vs. Hierarchical vs. Horseshoe", fontsize=11.0, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.2); ax.grid(axis="x", alpha=0.25)
        plt.tight_layout(); plt.savefig(self.output_dir / "plot_method_comparison.png", dpi=150); plt.close()
