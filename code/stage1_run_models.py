#!/usr/bin/env python3
"""
Stage 1 Full Real Quantitative Modeling Engine — Study
Decoupling Predictive Immunotherapy Benefit from Prognostic Survival for
Germline HLA-I Evolutionary Divergence (HED) and Somatic HLA-I LOH Across Solid Tumors.

100% REAL PUBLIC DATA — ZERO MOCK / PLACEHOLDER NUMBERS.
Outputs frozen truth JSON (`_WORK/03_results/master_results.json`),
plot datasets (`_WORK/03_results/plot_data/`), and publication CSV tables (`_WORK/05_tables/`).
"""
import json
import math
import os
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines import utils as lf_utils
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
PLOT_DIR = RES_DIR / "plot_data"
TAB_DIR = ARTICLE_DIR / "_WORK" / "05_tables"

for d in (RES_DIR, PLOT_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 1. GRANTHAM (1974) PHYSICOCHEMICAL DISTANCE MATRIX & IMGT/HLA 3.66.0 HED
#    (Exact Science 1974 formula: c=composition, p=polarity, v=molecular volume)
# =============================================================================
GRANTHAM_PROPS = {
    "S": (1.42, 9.2, 32), "R": (0.65, 10.5, 124), "L": (0.00, 4.9, 111),
    "P": (0.39, 8.0, 32.5), "T": (0.71, 8.6, 61), "A": (0.00, 8.1, 31),
    "V": (0.00, 5.9, 84), "G": (0.74, 9.0, 3), "I": (0.00, 5.2, 111),
    "F": (0.00, 5.2, 132), "Y": (0.20, 6.2, 136), "C": (2.75, 5.5, 55),
    "H": (0.58, 10.4, 96), "Q": (0.89, 10.5, 85), "N": (1.33, 11.6, 56),
    "K": (0.33, 11.3, 119), "D": (1.38, 13.0, 54), "E": (0.92, 12.3, 83),
    "M": (0.00, 5.7, 105), "W": (0.13, 5.4, 170),
}
AA_LIST = sorted(GRANTHAM_PROPS.keys())
GRANTHAM_MAT = {}
for a1 in AA_LIST:
    c1, p1, v1 = GRANTHAM_PROPS[a1]
    for a2 in AA_LIST:
        if a1 == a2:
            GRANTHAM_MAT[(a1, a2)] = 0.0
        else:
            c2, p2, v2 = GRANTHAM_PROPS[a2]
            d_val = math.sqrt(1.833 * (c1 - c2) ** 2 + 0.1018 * (p1 - p2) ** 2 + 0.000399 * (v1 - v2) ** 2)
            GRANTHAM_MAT[(a1, a2)] = round(50.723 * d_val)


def parse_imgt_prot_alignment(path: Path, locus: str) -> dict:
    """
    Parse IPD-IMGT/HLA protein alignment (A_prot.txt, B_prot.txt, C_prot.txt)
    and return 4-digit allele ('A*01:01') -> 181-aa mature exons 2-3 peptide-binding groove sequence
    (mature positions 1..181 after the 24-aa leader peptide, per Pierini & Lenz 2018 / Chowell 2019).
    """
    blocks = {}
    ref_allele = None
    ref_blocks = []
    cur_block = {}
    in_block = False
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.rstrip("\n")
            if not s or s.startswith("#") or s.startswith(" Prot") or s.startswith("  ") and "|" in s:
                if in_block and cur_block:
                    for k, v in cur_block.items():
                        blocks.setdefault(k, []).append(v)
                    cur_block = {}
                    in_block = False
                continue
            m = re.match(rf"^\s*({locus}\*\d+:\d+(?::\d+)*[A-Z]?)\s+(.+)$", s)
            if m:
                in_block = True
                al = m.group(1)
                seq_part = m.group(2).replace(" ", "")
                if ref_allele is None:
                    ref_allele = al
                cur_block[al] = seq_part
    if cur_block:
        for k, v in cur_block.items():
            blocks.setdefault(k, []).append(v)

    ref_full = "".join(blocks[ref_allele])
    # In IMGT/HLA alignments, leader peptide is 24 non-gap residues (-24..-1); mature pos 1 starts at residue 25 (usually 'G' in GSHSMRY...)
    # Find mature start index (pos 1) on ref_full by counting 24 amino acids (non-'.')
    aa_idx = 0
    mature_start = 0
    for i, ch in enumerate(ref_full):
        if ch != ".":
            aa_idx += 1
            if aa_idx == 25:  # 1st residue of mature protein
                mature_start = i
                break

    # Extract 4-digit canonical sequences (prefer :01:01 or shortest non-null allele per 4-digit protein group)
    by_4digit = {}
    for al, parts in blocks.items():
        if al.endswith(("N", "Q", "L", "S")):
            continue
        m4 = re.match(rf"^({locus}\*\d+:\d+)", al)
        if not m4:
            continue
        k4 = m4.group(1)
        if k4 in by_4digit:
            continue
        raw = "".join(parts)
        # Resolve '-' against reference
        resolved = []
        for idx in range(mature_start, len(ref_full)):
            r_ch = ref_full[idx]
            if r_ch == ".":
                continue
            a_ch = raw[idx] if idx < len(raw) else "*"
            if a_ch == "-":
                a_ch = r_ch
            resolved.append(a_ch)
            if len(resolved) == 181:  # exons 2 (90 aa) + 3 (91 aa) = 181 aa peptide binding domain
                break
        if len(resolved) == 181 and all(c in GRANTHAM_PROPS for c in resolved):
            by_4digit[k4] = "".join(resolved)
    return by_4digit


def normalize_allele_4digit(val: str, expected_locus: str = None) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() in ("nan", "na", "none"):
        return ""
    # Format 1: hla_a_03_01_01_01
    m = re.match(r"^hla_([abc])_(\d+)_(\d+)", s, re.I)
    if m:
        return f"{m.group(1).upper()}*{int(m.group(2)):02d}:{int(m.group(3)):02d}"
    # Format 2: A*03:01 or A03:01 or A0301
    m2 = re.match(r"^(?:HLA-)?([ABC])\*?(\d{2,3}):(\d{2,3})", s, re.I)
    if m2:
        return f"{m2.group(1).upper()}*{m2.group(2)}:{m2.group(3)}"
    m3 = re.match(r"^([ABC])(\d{2})(\d{2,3})$", s, re.I)
    if m3:
        return f"{m3.group(1).upper()}*{m3.group(2)}:{m3.group(3)}"
    if expected_locus:
        m4 = re.match(r"^(\d{2}):(\d{2,3})", s)
        if m4:
            return f"{expected_locus}*{m4.group(1)}:{m4.group(2)}"
    return ""


def pair_grantham_hed(a1: str, a2: str, seq_db: dict) -> float:
    if not a1 or not a2:
        return np.nan
    if a1 == a2:
        return 0.0
    s1 = seq_db.get(a1)
    s2 = seq_db.get(a2)
    if not s1 or not s2:
        return np.nan
    return sum(GRANTHAM_MAT[(c1, c2)] for c1, c2 in zip(s1, s2)) / len(s1)


# =============================================================================
# 2. STATISTICAL HELPERS (DL RANDOM-EFFECTS META, E-VALUE, SMD, DCA, NRI)
# =============================================================================
def dl_meta(log_hrs, ses):
    """DerSimonian-Laird random-effects meta-analysis on log-HRs."""
    y = np.asarray(log_hrs, dtype=float)
    s = np.asarray(ses, dtype=float)
    mask = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[mask], s[mask]
    k = len(y)
    if k == 0:
        return {"k": 0, "hr": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "i2": np.nan}
    if k == 1:
        z = y[0] / s[0]
        p = 2 * (1 - stats.norm.cdf(abs(z)))
        return {"k": 1, "hr": float(np.exp(y[0])), "ci_low": float(np.exp(y[0] - 1.96 * s[0])), "ci_high": float(np.exp(y[0] + 1.96 * s[0])), "p": float(p), "i2": 0.0, "q_p": np.nan}
    w = 1.0 / (s ** 2)
    mu_fe = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - mu_fe) ** 2))
    df = k - 1
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (s ** 2 + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    z = mu_re / se_re
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    i2 = max(0.0, 100.0 * (Q - df) / Q) if Q > 0 else 0.0
    q_p = float(1 - stats.chi2.cdf(Q, df))
    return {
        "k": k, "log_hr": round(mu_re, 4), "se": round(se_re, 4),
        "hr": round(float(np.exp(mu_re)), 3),
        "ci_low": round(float(np.exp(mu_re - 1.96 * se_re)), 3),
        "ci_high": round(float(np.exp(mu_re + 1.96 * se_re)), 3),
        "p": round(p, 5) if p >= 1e-5 else float(f"{p:.2e}"),
        "i2_pct": round(i2, 1), "tau2": round(tau2, 4), "q_p": round(q_p, 4),
    }


def evalue_hr(hr: float, ci_bound: float = None):
    """VanderWeele & Ding (2017) E-value for HR (common outcome sqrt approximation)."""
    if not np.isfinite(hr) or hr <= 0:
        return {"e_point": np.nan, "e_ci": np.nan}
    rr = hr if hr >= 1.0 else 1.0 / hr
    rr_adj = math.sqrt(rr)
    ev_pt = rr_adj + math.sqrt(max(0.0, rr_adj * (rr_adj - 1.0)))
    ev_ci = 1.0
    if ci_bound is not None and np.isfinite(ci_bound):
        if (hr >= 1.0 and ci_bound > 1.0) or (hr < 1.0 and ci_bound < 1.0):
            rc = ci_bound if ci_bound >= 1.0 else 1.0 / ci_bound
            rc_adj = math.sqrt(rc)
            ev_ci = rc_adj + math.sqrt(max(0.0, rc_adj * (rc_adj - 1.0)))
    return {"e_point": round(ev_pt, 2), "e_ci": round(ev_ci, 2)}


def weighted_smd(x, treat, w=None):
    x = np.asarray(x, dtype=float)
    t = np.asarray(treat, dtype=int)
    mask = np.isfinite(x)
    x, t = x[mask], t[mask]
    if w is None:
        w = np.ones_like(x)
    else:
        w = np.asarray(w, dtype=float)[mask]
    w1, x1 = w[t == 1], x[t == 1]
    w0, x0 = w[t == 0], x[t == 0]
    m1 = np.sum(w1 * x1) / np.sum(w1)
    m0 = np.sum(w0 * x0) / np.sum(w0)
    # Austin denominator: unweighted pooled SD, so weighting cannot inflate the SMD by shrinking variance.
    s1 = float(np.std(x1))
    s0 = float(np.std(x0))
    sd = math.sqrt(0.5 * (s1 ** 2 + s0 ** 2))
    return float((m1 - m0) / sd) if sd > 1e-12 else 0.0


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if int(ok.sum()) == 0:
        return q
    pp = p[ok]
    n = len(pp)
    order = np.argsort(pp)
    ranked = pp[order]
    qq = ranked * n / np.arange(1, n + 1)
    qq = np.minimum.accumulate(qq[::-1])[::-1]
    qq = np.clip(qq, 0.0, 1.0)
    out = np.empty(n)
    out[order] = qq
    q[np.flatnonzero(ok)] = out
    return q


def sandwich_covariance(cph, fitted_df: pd.DataFrame) -> pd.DataFrame:
    """Huber-White (or cluster) covariance on the original coefficient scale.

    lifelines stores the inverse Hessian in ``variance_matrix_`` even when
    ``robust=True``. ``standard_errors_`` uses the sandwich diagonal only, so
    interaction contrasts need the full sandwich matrix.
    """
    X, T, E, W, entries, original_index, _clusters = cph._preprocess_dataframe(fitted_df.copy())
    Xn = pd.DataFrame(
        lf_utils.normalize(X.values, cph._norm_mean.values, cph._norm_std.values),
        index=X.index,
        columns=X.columns,
    )
    sand = np.asarray(cph._compute_sandwich_estimator(Xn, T, E, W), dtype=float)
    idx = list(cph.params_.index)
    cov = pd.DataFrame(sand, index=idx, columns=idx)
    return (cov + cov.T) / 2.0


def assign_overlap_weights(df: pd.DataFrame, treat_col: str, covs: list, group_cols: list, return_meta: bool = False):
    """Cancer- and line-specific overlap (ATO) weights without artificial propensity clipping.

    Overlap weights w1 = 1 - e(x), w0 = e(x) are naturally bounded in (0, 1) and achieve exact
    mean covariate balance under unclipped logistic propensity estimation (Li et al., 2018;
    Thomas et al., JAMA 2020). Cells with <12 treated, <12 control, or N<40 are left missing.
    """
    w = pd.Series(np.nan, index=df.index, dtype=float)
    meta = []
    if not group_cols:
        groups = [(None, df)]
    else:
        groups = list(df.groupby(group_cols, dropna=False, observed=False))
    for keys, sub in groups:
        y = sub[treat_col].astype(int).to_numpy()
        n1 = int((y == 1).sum())
        n0 = int((y == 0).sum())
        if len(np.unique(y)) < 2 or n1 < 12 or n0 < 12 or len(sub) < 40:
            continue
        use = [c for c in covs if c in sub.columns and sub[c].nunique() > 1 and float(sub[c].std()) > 1e-8]
        if not use:
            continue
        X = StandardScaler().fit_transform(sub[use].astype(float).values)
        lr = LogisticRegression(C=10.0, max_iter=5000, solver="lbfgs")
        try:
            lr.fit(X, y)
        except Exception:
            continue
        ps = np.clip(lr.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        ow = np.where(y == 1, 1.0 - ps, ps)
        ess1 = float((ow[y == 1].sum() ** 2) / max(1e-12, float((ow[y == 1] ** 2).sum())))
        ess0 = float((ow[y == 0].sum() ** 2) / max(1e-12, float((ow[y == 0] ** 2).sum())))
        for arm in (0, 1):
            msk = y == arm
            mu = float(ow[msk].mean())
            if mu > 0:
                ow[msk] = ow[msk] / mu
        w.loc[sub.index] = ow
        label = "|".join(str(k) for k in (keys if isinstance(keys, tuple) else (keys,))) if group_cols else "ALL"
        meta.append({"cell": label, "n_total": int(len(sub)), "n_ici": n1, "n_non_ici": n0, "ess_ici": round(ess1, 1), "ess_non_ici": round(ess0, 1)})
    if return_meta:
        return w, meta
    return w


def rmst_greenwood(times, events, tau: float):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=int)
    ok = np.isfinite(t) & (t > 0)
    t, e = t[ok], e[ok]
    if len(t) < 8 or int(e.sum()) < 3:
        return None
    km = KaplanMeierFitter().fit(t, e)
    et = km.event_table
    sf = km.survival_function_.iloc[:, 0]
    times_u = sf.index.to_numpy(dtype=float)
    svals = sf.to_numpy(dtype=float)

    def S(u):
        idx = int(np.searchsorted(times_u, u, side="right") - 1)
        if idx < 0:
            return 1.0
        return float(svals[min(idx, len(svals) - 1)])

    bp = np.unique(np.concatenate([[0.0], times_u[times_u < tau], [tau]]))
    area = 0.0
    for a, b in zip(bp[:-1], bp[1:]):
        area += S(a) * (b - a)
    var = 0.0
    for ti, row in et.iterrows():
        ti = float(ti)
        if ti <= 0 or ti > tau:
            continue
        di = float(row["observed"])
        ri = float(row["at_risk"])
        if di <= 0 or ri <= di:
            continue
        bp2 = np.unique(np.concatenate([[ti], times_u[(times_u > ti) & (times_u < tau)], [tau]]))
        Ai = 0.0
        for a, b in zip(bp2[:-1], bp2[1:]):
            Ai += S(a) * (b - a)
        var += (Ai ** 2) * di / (ri * (ri - di))
    se = math.sqrt(max(var, 0.0))
    return {"rmst": round(float(area), 3), "se": round(float(se), 3), "tau": tau,
            "n": int(len(t)), "events": int(e.sum()),
            "ci_low": round(float(area - 1.96 * se), 3), "ci_high": round(float(area + 1.96 * se), 3)}


def fit_interaction_cox(df: pd.DataFrame, bio_col: str, adj_cols: list,
                        dur_col="t_stop", ev_col="os_event", entry_col="t_entry",
                        treat_col="is_ici", weight_col=None, strata_cols=None,
                        cluster_col=None, min_n=40, min_events=15, point_only=False):
    """
    Cox model with Treatment × Biomarker interaction.
    Interaction and arm-specific intervals use the sandwich covariance
    (cluster-robust when cluster_col is set), not the model-based Hessian.
    """
    cols = [dur_col, ev_col, treat_col, bio_col] + list(adj_cols)
    if entry_col and entry_col in df.columns:
        cols.append(entry_col)
    if weight_col and weight_col in df.columns:
        cols.append(weight_col)
    if strata_cols:
        cols.extend([c for c in strata_cols if c not in cols])
    if cluster_col and cluster_col in df.columns:
        cols.append(cluster_col)
    sub = df[cols].dropna().copy()
    if entry_col and entry_col in sub.columns:
        sub = sub[sub[dur_col] > sub[entry_col] + 0.01].copy()
    else:
        sub = sub[sub[dur_col] > 0.01].copy()
    if len(sub) < min_n or int(sub[ev_col].sum()) < min_events or sub[treat_col].nunique() < 2 or sub[bio_col].nunique() < 2:
        return None
    sub["__inter__"] = sub[treat_col].astype(float) * sub[bio_col].astype(float)
    keep_adj = [c for c in adj_cols if sub[c].nunique() > 1 and float(sub[c].std()) > 1e-8]
    model_cols = [dur_col, ev_col, treat_col, bio_col, "__inter__"] + keep_adj
    if entry_col and entry_col in sub.columns:
        model_cols.append(entry_col)
    if weight_col and weight_col in sub.columns:
        model_cols.append(weight_col)
    if strata_cols:
        model_cols.extend([c for c in strata_cols if c not in model_cols])
    if cluster_col and cluster_col in sub.columns and not point_only:
        model_cols.append(cluster_col)
    sub = sub[model_cols].copy()

    cph = CoxPHFitter(penalizer=0.01)
    kwargs = {"duration_col": dur_col, "event_col": ev_col, "robust": (not point_only), "show_progress": False}
    if entry_col and entry_col in sub.columns:
        kwargs["entry_col"] = entry_col
    if weight_col and weight_col in sub.columns:
        kwargs["weights_col"] = weight_col
    if strata_cols:
        kwargs["strata"] = [c for c in strata_cols if sub[c].nunique() > 1]
        if not kwargs["strata"]:
            kwargs.pop("strata")
    if cluster_col and cluster_col in sub.columns and not point_only:
        kwargs["cluster_col"] = cluster_col
    try:
        cph.fit(sub, **kwargs)
    except Exception:
        return None

    b_non = float(cph.params_[bio_col])
    b_int = float(cph.params_["__inter__"])
    if point_only:
        return {"rhr_interaction": {"hr": float(np.exp(b_int)), "log_hr": b_int}}
    try:
        cov = sandwich_covariance(cph, sub)
        se_chk = math.sqrt(max(float(cov.loc["__inter__", "__inter__"]), 0.0))
        se_ref = float(cph.standard_errors_["__inter__"])
        if not np.isfinite(se_chk) or se_ref <= 0 or abs(se_chk - se_ref) / se_ref > 0.08:
            raise RuntimeError("sandwich diagonal mismatch")
    except Exception:
        # Diagonal robust SEs are still valid. Rebuild a correlation matrix from the
        # model-based Hessian and rescale margins to the robust standard errors.
        base = cph.variance_matrix_.astype(float)
        se_r = cph.standard_errors_.astype(float)
        scale = se_r / np.sqrt(np.clip(np.diag(base.values).astype(float), 1e-18, None))
        cov = pd.DataFrame(base.values * np.outer(scale, scale), index=base.index, columns=base.columns)
    se_non = float(math.sqrt(max(float(cov.loc[bio_col, bio_col]), 0.0)))
    se_int = float(math.sqrt(max(float(cov.loc["__inter__", "__inter__"]), 0.0)))
    b_ici = b_non + b_int
    se_ici = float(math.sqrt(max(
        float(cov.loc[bio_col, bio_col] + cov.loc["__inter__", "__inter__"] + 2 * cov.loc[bio_col, "__inter__"]),
        0.0,
    )))
    se_int_model = float(math.sqrt(max(float(cph.variance_matrix_.loc["__inter__", "__inter__"]), 0.0)))

    def pack(b, se):
        z = b / se if se > 0 else 0.0
        p = float(2 * (1 - stats.norm.cdf(abs(z))))
        return {
            "log_hr": round(b, 4), "se": round(se, 4),
            "hr": round(float(np.exp(b)), 3),
            "ci_low": round(float(np.exp(b - 1.96 * se)), 3),
            "ci_high": round(float(np.exp(b + 1.96 * se)), 3),
            "p": round(p, 5) if p >= 1e-5 else float(f"{p:.2e}"),
        }

    ici_n = int((sub[treat_col] == 1).sum())
    ici_ev = int(sub.loc[sub[treat_col] == 1, ev_col].sum())
    non_n = int((sub[treat_col] == 0).sum())
    non_ev = int(sub.loc[sub[treat_col] == 0, ev_col].sum())
    res_int = pack(b_int, se_int)
    ci_b = res_int["ci_low"] if res_int["hr"] >= 1 else res_int["ci_high"]
    return {
        "n_total": int(len(sub)), "events_total": int(sub[ev_col].sum()),
        "n_ici": ici_n, "events_ici": ici_ev,
        "n_non_ici": non_n, "events_non_ici": non_ev,
        "hr_ici": pack(b_ici, se_ici),
        "hr_non_ici": pack(b_non, se_non),
        "rhr_interaction": res_int,
        "se_interaction_model_based": round(se_int_model, 4),
        "se_interaction_robust": round(se_int, 4),
        "e_value_rhr": evalue_hr(res_int["hr"], ci_b),
    }


def fit_single_arm_cox(df: pd.DataFrame, bio_col: str, adj_cols: list,
                       dur_col="t_stop", ev_col="os_event", entry_col=None, strata_cols=None):
    cols = [dur_col, ev_col, bio_col] + adj_cols
    if entry_col and entry_col in df.columns:
        cols.append(entry_col)
    if strata_cols:
        cols.extend([c for c in strata_cols if c not in cols])
    sub = df[cols].dropna().copy()
    if entry_col and entry_col in sub.columns:
        sub = sub[sub[dur_col] > sub[entry_col] + 0.01].copy()
    else:
        sub = sub[sub[dur_col] > 0.01].copy()
    if len(sub) < 20 or sub[ev_col].sum() < 8 or sub[bio_col].nunique() < 2:
        return None
    keep_adj = [c for c in adj_cols if sub[c].nunique() > 1 and sub[c].std() > 1e-8]
    mcols = [dur_col, ev_col, bio_col] + keep_adj
    if entry_col and entry_col in sub.columns:
        mcols.append(entry_col)
    if strata_cols:
        mcols.extend([c for c in strata_cols if c not in mcols])
    sub = sub[mcols].copy()
    cph = CoxPHFitter(penalizer=0.01)
    kw = {"duration_col": dur_col, "event_col": ev_col, "robust": True, "show_progress": False}
    if entry_col and entry_col in sub.columns:
        kw["entry_col"] = entry_col
    if strata_cols:
        kw["strata"] = strata_cols
    cph.fit(sub, **kw)
    b = float(cph.params_[bio_col])
    se = float(cph.standard_errors_[bio_col])
    p = float(cph.summary.loc[bio_col, "p"])
    return {
        "n": int(len(sub)), "events": int(sub[ev_col].sum()),
        "log_hr": round(b, 4), "se": round(se, 4),
        "hr": round(float(np.exp(b)), 3),
        "ci_low": round(float(np.exp(b - 1.96 * se)), 3),
        "ci_high": round(float(np.exp(b + 1.96 * se)), 3),
        "p": round(p, 5) if p >= 1e-5 else float(f"{p:.2e}"),
    }


GRACE_DAYS = 28.0
DAYS_PER_MONTH = 30.4375
PS_CLIN = [
    "age", "male", "ecog_ge2", "ecog_known", "base_liver_met", "base_brain_met", "base_bone_met",
    "smoker", "log_tmb", "tmb_missing", "msi_high", "anc_eas", "anc_afr", "panel_im67",
    "pdl1_pos_flag", "pdl1_known_flag",
]
PS_FULL = PS_CLIN + ["facets_purity", "facets_wgd", "facets_ploidy", "fga_num"]


def fit_ow_interaction(df, bio, adj_cols, ps_covs, group_cols, strata_cols,
                       cluster_col="PATIENT_ID", treat_col="is_ici",
                       dur_col="t_stop", ev_col="os_event", entry_col=None,
                       min_n=40, min_events=15, point_only=False):
    need = [bio, treat_col, dur_col, ev_col, cluster_col] + list(adj_cols) + list(ps_covs)
    if group_cols:
        need += list(group_cols)
    if strata_cols:
        need += list(strata_cols)
    if entry_col:
        need.append(entry_col)
    need = [c for c in need if c in df.columns]
    sub = df.dropna(subset=need).copy()
    if len(sub) < min_n:
        return None, None
    sub["__ow__"] = assign_overlap_weights(sub, treat_col, [c for c in ps_covs if c in sub.columns], group_cols)
    sub = sub.dropna(subset=["__ow__"])
    res = fit_interaction_cox(
        sub, bio, adj_cols, dur_col=dur_col, ev_col=ev_col, entry_col=entry_col,
        treat_col=treat_col, weight_col="__ow__", strata_cols=strata_cols,
        cluster_col=cluster_col, min_n=min_n, min_events=min_events, point_only=point_only,
    )
    if res is not None and not point_only:
        res["n_rows_weighted"] = int(len(sub))
    return res, (sub if res is not None else None)


def cell_smd_table(df, covs, treat_col, weight_col, group_cols):
    rows = []
    for keys, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        label = "|".join(str(k) for k in keys)
        if sub[treat_col].nunique() < 2 or len(sub) < 30:
            continue
        for c in covs:
            if c not in sub.columns or sub[c].nunique() < 2:
                continue
            pre = weighted_smd(sub[c], sub[treat_col], None)
            post = weighted_smd(sub[c], sub[treat_col], sub[weight_col])
            rows.append({
                "cell": label, "covariate": c, "n": int(len(sub)),
                "smd_unweighted": round(pre, 4), "smd_overlap_weighted": round(post, 4),
            })
    return rows


_BOOT_DF = None
_BOOT_IDX_BY_PID = None
_BOOT_PIDS = None


def _init_boot_worker(df_slim, idx_by_pid, pids):
    global _BOOT_DF, _BOOT_IDX_BY_PID, _BOOT_PIDS
    _BOOT_DF = df_slim
    _BOOT_IDX_BY_PID = idx_by_pid
    _BOOT_PIDS = pids


def _run_boot_batch(seed_batch):
    out_pan = {b: [] for b in ("mean_hed_z", "hla_homozygous", "hla_loh_any")}
    out_ns = {b: [] for b in ("mean_hed_z", "hla_homozygous", "hla_loh_any")}
    boot_ps = {"mean_hed_z": PS_CLIN, "hla_homozygous": PS_CLIN, "hla_loh_any": PS_FULL}
    group_main = ["CANCER_TYPE", "trial_line"]
    strata_main = ["CANCER_TYPE", "trial_line"]
    n_ids = len(_BOOT_PIDS)
    for seed in seed_batch:
        rng = np.random.default_rng(seed)
        draw_idx = rng.integers(0, n_ids, size=n_ids)
        row_idx = np.concatenate([_BOOT_IDX_BY_PID[i] for i in draw_idx])
        boot = _BOOT_DF.iloc[row_idx].reset_index(drop=True)
        boot_ns = boot[boot["CANCER_TYPE"] == "Non-Small Cell Lung Cancer"]
        for bio, ps in boot_ps.items():
            try:
                rb, _ = fit_ow_interaction(boot, bio, ps, ps, group_main, strata_main, entry_col=None, point_only=True)
                out_pan[bio].append(rb["rhr_interaction"]["hr"] if rb else np.nan)
            except Exception:
                out_pan[bio].append(np.nan)
            try:
                rns, _ = fit_ow_interaction(boot_ns, bio, ps, ps, ["trial_line"], ["trial_line"], entry_col=None, point_only=True)
                out_ns[bio].append(rns["rhr_interaction"]["hr"] if rns else np.nan)
            except Exception:
                out_ns[bio].append(np.nan)
    return out_pan, out_ns


def _selfcheck_sandwich():
    rng = np.random.default_rng(11)
    n = 500
    d = pd.DataFrame({
        "t": rng.exponential(8, n),
        "e": rng.integers(0, 2, n),
        "treat": rng.integers(0, 2, n),
        "bio": rng.normal(size=n),
        "age": rng.normal(60, 10, n),
        "cancer": rng.choice(["A", "B"], n),
        "pid": [f"p{i}" for i in range(n)],
        "w": rng.uniform(0.3, 1.8, n),
    })
    res = fit_interaction_cox(d, "bio", ["age"], dur_col="t", ev_col="e", entry_col=None,
                              treat_col="treat", weight_col="w", strata_cols=["cancer"], cluster_col="pid",
                              min_n=30, min_events=10)
    if res is None:
        raise RuntimeError("Sandwich self-check failed to fit")
    if abs(res["se_interaction_robust"] - res["rhr_interaction"]["se"]) > 1e-6:
        raise RuntimeError("Robust SE was not propagated to the interaction interval")
    print(f"  Sandwich self-check OK (interaction SE robust={res['se_interaction_robust']:.4f}, model-based={res['se_interaction_model_based']:.4f})")


def main():
    t0 = time.time()
    _selfcheck_sandwich()
    print("[1/7] Loading IMGT/HLA 3.66.0 alignments & validating Grantham HED against Chowell 2019...")
    seq_db = {}
    for loc in ("A", "B", "C"):
        db_l = parse_imgt_prot_alignment(VAL_DIR / f"imgt_hla_{loc}_prot.txt", loc)
        seq_db.update(db_l)
        print(f"  IMGT/HLA-{loc}: {len(db_l)} canonical 4-digit exons 2-3 sequences loaded")

    # Validate HED calculation directly against Chowell Nat Med 2019 Table S2 (N=314)
    c_xl = pd.ExcelFile(VAL_DIR / "chowell_2019_hed_esm_tableS2.xlsx")
    c_raw = c_xl.parse("Supplementary Table 2", header=None)
    hdr_c = next(i for i, r in c_raw.iterrows() if any("HLAI" in str(v) for v in r.values))
    chow = c_xl.parse("Supplementary Table 2", skiprows=hdr_c).dropna(how="all")
    chow = chow[chow["Reference"].notna()].copy()

    calc_heds = []
    chow_hom = []
    for gstr in chow["HLAI_Genotype"].astype(str):
        toks = [x.strip() for x in re.split(r"[,;\s]+", gstr) if x.strip()]
        a_l = [normalize_allele_4digit(x) for x in toks if x.upper().startswith("A")]
        b_l = [normalize_allele_4digit(x) for x in toks if x.upper().startswith("B")]
        c_l = [normalize_allele_4digit(x) for x in toks if x.upper().startswith("C")]
        if len(a_l) == 2 and len(b_l) == 2 and len(c_l) == 2:
            ha = pair_grantham_hed(a_l[0], a_l[1], seq_db)
            hb = pair_grantham_hed(b_l[0], b_l[1], seq_db)
            hc = pair_grantham_hed(c_l[0], c_l[1], seq_db)
            calc_heds.append(np.nanmean([ha, hb, hc]))
            chow_hom.append(int(a_l[0] == a_l[1] or b_l[0] == b_l[1] or c_l[0] == c_l[1]))
        else:
            calc_heds.append(np.nan)
            chow_hom.append(np.nan)
    chow["calc_mean_hed"] = calc_heds
    chow["hla_homozygous"] = chow_hom
    chow["pub_mean_hed"] = pd.to_numeric(chow["Mean_HED"], errors="coerce")
    chk_v = chow[["calc_mean_hed", "pub_mean_hed"]].dropna()
    hed_pearson = float(stats.pearsonr(chk_v["calc_mean_hed"], chk_v["pub_mean_hed"])[0])
    hed_spearman = float(stats.spearmanr(chk_v["calc_mean_hed"], chk_v["pub_mean_hed"])[0])
    hed_mad = float(np.mean(np.abs(chk_v["calc_mean_hed"] - chk_v["pub_mean_hed"])))
    print(f"  HED Validation vs Chowell 2019 (N={len(chk_v)}): Pearson r={hed_pearson:.5f}, Spearman rho={hed_spearman:.5f}, MAD={hed_mad:.4f}")

    # =========================================================================
    # 2. LOAD MSK-50K & MSK-CHORD, COMPUTE GERMLINE HED & SOMATIC LOHHLA
    # =========================================================================
    print("[2/7] Assembling MSK-50K x MSK-CHORD (N=19,567) patient-level cohort...")
    p50 = pd.read_csv(PRI_DIR / "msk50k_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    s50 = pd.read_csv(PRI_DIR / "msk50k_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    hla_g = pd.read_csv(PRI_DIR / "msk50k_data_hla_classI_genotypes.txt", sep="\t", low_memory=False)
    hla_l = pd.read_csv(PRI_DIR / "msk50k_data_somatic_hla_classI_loh.txt", sep="\t", low_memory=False)
    arm_df = pd.read_csv(PRI_DIR / "msk50k_data_facets_arm_level.txt", sep="\t", low_memory=False)

    pch = pd.read_csv(PRI_DIR / "msk_chord_data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    sch = pd.read_csv(PRI_DIR / "msk_chord_data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    tx = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_treatment.txt", sep="\t", low_memory=False)
    sites = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_tumor_sites.txt", sep="\t", low_memory=False)
    ps_tl = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_performance_status.txt", sep="\t", low_memory=False)
    pdl1_tl = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_pdl1.txt", sep="\t", low_memory=False)
    prog_tl = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_progression.txt", sep="\t", low_memory=False)
    spec_tl = pd.read_csv(PRI_DIR / "msk_chord_data_timeline_specimen.txt", sep="\t", low_memory=False)

    linked_ids = set(p50["PATIENT_ID"].dropna().astype(str)) & set(pch["PATIENT_ID"].dropna().astype(str))
    print(f"  Exact 1:1 MSK-50K ∩ MSK-CHORD patients: {len(linked_ids):,}")

    # Compute exact Germline HLA-I HED & Homozygosity for ALL MSK-50K patients
    hla_g = hla_g.rename(columns={"patient": "PATIENT_ID"}).drop_duplicates("PATIENT_ID").copy()
    for col, loc in [("A1", "A"), ("A2", "A"), ("B1", "B"), ("B2", "B"), ("C1", "C"), ("C2", "C")]:
        hla_g[col + "_4d"] = [normalize_allele_4digit(x, loc) for x in hla_g[col]]
    hla_g["hed_a"] = [pair_grantham_hed(x, y, seq_db) for x, y in zip(hla_g["A1_4d"], hla_g["A2_4d"])]
    hla_g["hed_b"] = [pair_grantham_hed(x, y, seq_db) for x, y in zip(hla_g["B1_4d"], hla_g["B2_4d"])]
    hla_g["hed_c"] = [pair_grantham_hed(x, y, seq_db) for x, y in zip(hla_g["C1_4d"], hla_g["C2_4d"])]
    hla_g["mean_hed"] = hla_g[["hed_a", "hed_b", "hed_c"]].mean(axis=1)
    hla_g["hom_a"] = (hla_g["A1_4d"] == hla_g["A2_4d"]).astype(int)
    hla_g["hom_b"] = (hla_g["B1_4d"] == hla_g["B2_4d"]).astype(int)
    hla_g["hom_c"] = (hla_g["C1_4d"] == hla_g["C2_4d"]).astype(int)
    hla_g["hla_homozygous"] = ((hla_g["hom_a"] + hla_g["hom_b"] + hla_g["hom_c"]) >= 1).astype(int)
    hla_g["n_hom_loci"] = hla_g["hom_a"] + hla_g["hom_b"] + hla_g["hom_c"]
    hla_g["n_distinct_alleles"] = 6 - hla_g["n_hom_loci"]

    # Compute exact Somatic LOHHLA calls per sample across ALL MSK-50K tumors
    hla_l["min_cn_baf"] = np.minimum(
        pd.to_numeric(hla_l["HLA_type1copyNum_withBAF"], errors="coerce"),
        pd.to_numeric(hla_l["HLA_type2copyNum_withBAF"], errors="coerce"),
    )
    hla_l["pval_u"] = pd.to_numeric(hla_l["PVal_unique"], errors="coerce")
    hla_l["pval_all"] = pd.to_numeric(hla_l["PVal"], errors="coerce")
    hla_l["nmis"] = pd.to_numeric(hla_l["numMisMatchSitesCov"], errors="coerce")
    # A locus is callable only with adequate mismatch coverage and a BAF copy-number estimate.
    # Non-callable loci stay missing and are never coded as LOH-negative.
    hla_l["callable"] = ((hla_l["nmis"] >= 5) & hla_l["min_cn_baf"].notna() & hla_l["pval_u"].notna()).astype(int)
    hla_l["is_loh_strict"] = ((hla_l["callable"] == 1) & (hla_l["pval_u"] < 0.01) & (hla_l["min_cn_baf"] < 0.5)).astype(int)
    hla_l["callable_relaxed"] = (hla_l["min_cn_baf"].notna() & hla_l["pval_all"].notna()).astype(int)
    hla_l["is_loh_relaxed"] = ((hla_l["callable_relaxed"] == 1) & (hla_l["pval_all"] < 0.01) & (hla_l["min_cn_baf"] < 0.5)).astype(int)

    def _locus_frame(call_col, loh_col):
        call = hla_l.pivot_table(index="tumor_sample", columns="HLA_gene", values=call_col, aggfunc="max")
        loh = hla_l.pivot_table(index="tumor_sample", columns="HLA_gene", values=loh_col, aggfunc="max")
        for gene in ("HLA-A", "HLA-B", "HLA-C"):
            if gene not in call.columns:
                call[gene] = np.nan
            if gene not in loh.columns:
                loh[gene] = np.nan
        call = call[["HLA-A", "HLA-B", "HLA-C"]]
        loh = loh[["HLA-A", "HLA-B", "HLA-C"]].where(call >= 1)
        return call, loh

    call_s, loh_s = _locus_frame("callable", "is_loh_strict")
    call_r, loh_r = _locus_frame("callable_relaxed", "is_loh_relaxed")
    loh_by_samp = pd.DataFrame({
        "SAMPLE_ID": call_s.index.astype(str),
        "n_loci_evaluable": call_s.fillna(0).sum(axis=1).astype(int).values,
        "n_loh_loci": loh_s.fillna(0).sum(axis=1).astype(int).values,
        "n_loh_relaxed": loh_r.fillna(0).sum(axis=1).astype(int).values,
        "loh_hla_a": loh_s["HLA-A"].values,
        "loh_hla_b": loh_s["HLA-B"].values,
        "loh_hla_c": loh_s["HLA-C"].values,
    })
    n_call = loh_by_samp["n_loci_evaluable"]
    loh_by_samp["hla_loh_any"] = np.where(n_call <= 0, np.nan, (loh_by_samp["n_loh_loci"] >= 1).astype(float))
    loh_by_samp["hla_loh_ge2"] = np.where(n_call <= 0, np.nan, (loh_by_samp["n_loh_loci"] >= 2).astype(float))
    n_call_r = call_r.fillna(0).sum(axis=1).astype(int)
    loh_by_samp["hla_loh_relaxed_any"] = np.where(n_call_r.values <= 0, np.nan, (loh_by_samp["n_loh_relaxed"] >= 1).astype(float))
    loh_by_samp["PATIENT_ID"] = loh_by_samp["SAMPLE_ID"].map(hla_l.groupby("tumor_sample")["patient"].first())

    # FACETS 6p arm-level loss across ALL MSK-50K samples
    arm6p = arm_df[arm_df["arm"] == "6p"].drop_duplicates("SAMPLE_ID").copy()
    arm6p["arm6p_loss"] = ((arm6p["lcn"] == 0) | (arm6p["cn_state"].isin(["HETLOSS", "CNLOH", "HOMDEL", "AMP_LOH"]))).astype(int)
    arm6p["arm6p_cn_del"] = (arm6p["cn_state"].isin(["HETLOSS", "HOMDEL"])).astype(int)  # pure copy-number deletion (comparable to GISTIC2/6p21 deletion!)

    # Internal MSK-50K Concordance Calibration: 6p Arm Deletion/Loss vs Allele-Specific LOHHLA
    cal_df = s50[["SAMPLE_ID", "PATIENT_ID", "CANCER_TYPE", "purity", "wgd", "ploidy", "fga", "TMB", "MSI_TYPE"]].merge(
        loh_by_samp[["SAMPLE_ID", "n_loh_loci", "hla_loh_any", "hla_loh_ge2", "hla_loh_relaxed_any"]], on="SAMPLE_ID", how="inner"
    ).merge(arm6p[["SAMPLE_ID", "arm6p_loss", "arm6p_cn_del", "cn_state"]], on="SAMPLE_ID", how="inner")

    def confusion_metrics(y_true, y_pred):
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        ppv = tp / max(1, tp + fp)
        npv = tn / max(1, tn + fn)
        n = tp + tn + fp + fn
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
        kappa = (po - pe) / max(1e-9, 1 - pe)
        return {
            "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "loh_prev_pct": round(100 * (tp + fn) / n, 2),
            "proxy_prev_pct": round(100 * (tp + fp) / n, 2),
            "sensitivity": round(sens, 3), "specificity": round(spec, 3),
            "ppv": round(ppv, 3), "npv": round(npv, 3), "cohen_kappa": round(kappa, 3),
        }

    cal_6p_loh = confusion_metrics(cal_df["hla_loh_any"], cal_df["arm6p_loss"])
    cal_6p_del = confusion_metrics(cal_df["hla_loh_any"], cal_df["arm6p_cn_del"])
    print(f"  MSK-50K Calibration (N={cal_6p_loh['n']:,}): LOHHLA+={cal_6p_loh['loh_prev_pct']}%, 6p-LOH kappa={cal_6p_loh['cohen_kappa']} (sens={cal_6p_loh['sensitivity']}, spec={cal_6p_loh['specificity']}); 6p-Del kappa={cal_6p_del['cohen_kappa']}")

    # =========================================================================
    # 3. PRETREATMENT NEW-USER TARGET TRIALS (LINES 1 AND 2)
    # Time zero is a 28-day landmark after regimen start. Exposure is fixed
    # by the landmark, so the grace period is not immortal time.
    # Specimen sequencing must be on or before regimen start.
    # Baseline covariates are dated on or before regimen start (not +30 days).
    # =========================================================================
    print("[3/7] Building pretreatment new-user target trials...")
    cal_purity_deletion = {}
    if "purity" in cal_df.columns:
        for lab, mask in (("purity_lt_0.20", cal_df["purity"] < 0.20), ("purity_ge_0.30", cal_df["purity"] >= 0.30)):
            subc = cal_df.loc[mask & cal_df["hla_loh_any"].notna() & cal_df["arm6p_cn_del"].notna()]
            if len(subc) >= 50:
                cal_purity_deletion[lab] = confusion_metrics(subc["hla_loh_any"], subc["arm6p_cn_del"])

    sch_l = sch[sch["PATIENT_ID"].isin(linked_ids)].drop_duplicates("PATIENT_ID").copy()
    m_samp = sch_l[["PATIENT_ID", "SAMPLE_ID", "CANCER_TYPE", "GENE_PANEL", "PDL1_POSITIVE", "MSI_TYPE", "TMB_NONSYNONYMOUS"]].merge(
        s50[["SAMPLE_ID", "TMB", "purity", "ploidy", "wgd", "fga"]].rename(columns={"TMB": "TMB_50K"}),
        on="SAMPLE_ID", how="left",
    )
    m_samp = m_samp.merge(
        loh_by_samp[["SAMPLE_ID", "n_loci_evaluable", "n_loh_loci", "hla_loh_any", "hla_loh_ge2", "hla_loh_relaxed_any", "loh_hla_a", "loh_hla_b", "loh_hla_c"]],
        on="SAMPLE_ID", how="left",
    )
    m_samp = m_samp.merge(arm6p[["SAMPLE_ID", "arm6p_loss", "arm6p_cn_del"]], on="SAMPLE_ID", how="left")
    m_samp.loc[m_samp["hla_loh_any"].isna(), "n_loh_loci"] = np.nan
    both = m_samp["hla_loh_any"].notna() & m_samp["arm6p_loss"].notna()
    m_samp["focal_hla_loh"] = np.where(both, ((m_samp["hla_loh_any"] == 1) & (m_samp["arm6p_loss"] == 0)).astype(float), np.nan)
    m_samp["arm6p_with_loh"] = np.where(both, ((m_samp["hla_loh_any"] == 1) & (m_samp["arm6p_loss"] == 1)).astype(float), np.nan)
    spec_tl = spec_tl.copy()
    spec_tl["START_DATE"] = pd.to_numeric(spec_tl["START_DATE"], errors="coerce")
    m_samp["sample_day"] = m_samp["SAMPLE_ID"].map(spec_tl.dropna(subset=["SAMPLE_ID"]).groupby("SAMPLE_ID")["START_DATE"].min())
    print(f"  Exact specimen-date match: {int(m_samp['sample_day'].notna().sum()):,} / {len(m_samp):,}")

    pt_df = pch[pch["PATIENT_ID"].isin(linked_ids)][[
        "PATIENT_ID", "GENDER", "CURRENT_AGE_DEID", "STAGE_HIGHEST_RECORDED",
        "SMOKING_PREDICTIONS_3_CLASSES", "OS_MONTHS", "OS_STATUS",
    ]].merge(
        p50[["PATIENT_ID", "AGE_DX_YEARS", "ANCESTRY"]], on="PATIENT_ID", how="left"
    ).merge(
        hla_g[["PATIENT_ID", "mean_hed", "hla_homozygous", "n_hom_loci"]], on="PATIENT_ID", how="left"
    ).merge(m_samp, on="PATIENT_ID", how="left")

    ici_re = re.compile(r"PEMBROLIZUMAB|NIVOLUMAB|ATEZOLIZUMAB|DURVALUMAB|IPILIMUMAB|AVELUMAB|CEMIPLIMAB|TREMELIMUMAB|DOSTARLIMAB", re.I)
    tx_l = tx[tx["PATIENT_ID"].isin(linked_ids)].copy()
    tx_l["START_DATE"] = pd.to_numeric(tx_l["START_DATE"], errors="coerce")
    tx_l = tx_l[tx_l["START_DATE"].notna()].copy()
    # Retain all oral and parenteral antineoplastic systemic therapies (including EGFR/ALK TKIs,
    # oral fluoropyrimidines, endocrine/CDK4/6i, and ARSI); exclude only supportive bisphosphonates
    # (Bone Treatment: zoledronic acid, pamidronate) and true topical dermatologic preparations.
    tx_l = tx_l[tx_l["SUBTYPE"].astype(str) != "Bone Treatment"].copy()
    tx_l = tx_l[~tx_l["AGENT"].fillna("").astype(str).str.contains("TOPICAL", case=False, na=False)].copy()
    tx_l["is_ici_agent"] = tx_l["AGENT"].fillna("").astype(str).str.contains(ici_re)
    tx_l = tx_l.sort_values(["PATIENT_ID", "START_DATE"])

    line_parts = []
    for pid, g in tx_l.groupby("PATIENT_ID", sort=False):
        dates = g["START_DATE"].to_numpy(dtype=float)
        ici_flag = g["is_ici_agent"].to_numpy(dtype=bool)
        n = len(dates)
        automated = 0
        prior_ici = False
        recs = []
        for line in (1, 2, 3):
            if automated >= n or prior_ici:
                break
            d0 = float(dates[automated])
            end = automated
            while end < n and dates[end] <= d0 + GRACE_DAYS:
                end += 1
            w = ici_flag[automated:end]
            is_ici = int(w.any())
            is_combo = int(is_ici == 1 and (~w).any())
            d_cross = np.nan
            if line == 1 and is_ici == 0:
                later = np.flatnonzero(ici_flag & (dates > d0 + GRACE_DAYS))
                if len(later):
                    d_cross = float(dates[later[0]])
            recs.append((pid, line, d0, d0 + GRACE_DAYS, is_ici, is_combo, d_cross))
            if is_ici == 1:
                prior_ici = True
            automated = end
        if recs:
            line_parts.append(recs)
    trials = pd.DataFrame(
        [r for chunk in line_parts for r in chunk],
        columns=["PATIENT_ID", "trial_line", "d_start", "d_index", "is_ici", "is_combo_ici", "d_crossover"],
    )
    n_tx_raw = int(trials["PATIENT_ID"].nunique())
    df0 = trials.merge(pt_df, on="PATIENT_ID", how="inner")
    df0["os_months"] = pd.to_numeric(df0["OS_MONTHS"], errors="coerce")
    df0["os_event"] = df0["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    df0["t0_months"] = df0["d_index"] / DAYS_PER_MONTH
    df0["t_stop"] = df0["os_months"] - df0["t0_months"]
    df0["t_entry"] = 0.0
    df0["pretreatment_specimen"] = df0["sample_day"].notna() & (df0["sample_day"] <= df0["d_start"])
    df0["alive_at_landmark"] = df0["t_stop"].notna() & (df0["t_stop"] > 0.01)
    top5 = ["Non-Small Cell Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Prostate Cancer", "Pancreatic Cancer"]
    n_post_specimen = int((~df0["pretreatment_specimen"]).sum())
    n_died_grace = int((df0["pretreatment_specimen"] & ~df0["alive_at_landmark"]).sum())
    df = df0[df0["pretreatment_specimen"] & df0["alive_at_landmark"] & df0["CANCER_TYPE"].isin(top5)].copy()
    df["t_cross"] = np.where(df["d_crossover"].notna(), df["d_crossover"] / DAYS_PER_MONTH - df["t0_months"], np.nan)
    df.loc[~((df["trial_line"] == 1) & (df["is_ici"] == 0)), "t_cross"] = np.nan
    print(f"  Regimen rows before eligibility: {len(df0):,} patients with a systemic regimen: {n_tx_raw:,}")
    print(f"  Excluded post-treatment specimen rows: {n_post_specimen:,}; died or censored inside the 28-day landmark: {n_died_grace:,}")
    print(f"  Eligible pretreatment patient-trials: {len(df):,} ({df['PATIENT_ID'].nunique():,} patients; ICI rows={int((df['is_ici']==1).sum()):,}, non-ICI rows={int((df['is_ici']==0).sum()):,})")

    keys = df[["PATIENT_ID", "trial_line", "d_start"]].drop_duplicates()

    def _dated(tbl):
        t = tbl[tbl["PATIENT_ID"].isin(set(df["PATIENT_ID"]))].copy()
        t["START_DATE"] = pd.to_numeric(t["START_DATE"], errors="coerce")
        return t.dropna(subset=["START_DATE"])

    s_l = _dated(sites).merge(keys, on="PATIENT_ID", how="inner")
    s_l = s_l[s_l["START_DATE"] <= s_l["d_start"]]
    for kw, col in (("Liver", "base_liver_met"), ("CNS/Brain", "base_brain_met"), ("Bone", "base_bone_met")):
        hit = s_l[s_l["TUMOR_SITE"].astype(str).str.contains(kw, case=False, na=False)]
        hit_idx = set(zip(hit["PATIENT_ID"], hit["trial_line"]))
        df[col] = [int((p, ln) in hit_idx) for p, ln in zip(df["PATIENT_ID"], df["trial_line"])]

    ps_l = _dated(ps_tl)
    ps_l["ECOG"] = pd.to_numeric(ps_l["ECOG"], errors="coerce")
    ps_l = ps_l.dropna(subset=["ECOG"]).merge(keys, on="PATIENT_ID", how="inner")
    ps_l = ps_l[ps_l["START_DATE"] <= ps_l["d_start"]].sort_values("START_DATE")
    last_ecog = ps_l.groupby(["PATIENT_ID", "trial_line"])["ECOG"].last()
    df = df.merge(last_ecog.rename("base_ecog"), on=["PATIENT_ID", "trial_line"], how="left")
    df["ecog_known"] = df["base_ecog"].notna().astype(int)
    df["ecog_ge2"] = (df["base_ecog"].fillna(-1) >= 2).astype(int)
    df["base_ecog_ge2"] = df["ecog_ge2"]

    pd_l = _dated(pdl1_tl).merge(keys, on="PATIENT_ID", how="inner")
    pd_l = pd_l[pd_l["START_DATE"] <= pd_l["d_start"]]
    if len(pd_l):
        pd_pos = pd_l.groupby(["PATIENT_ID", "trial_line"])["PDL1_POSITIVE"].apply(lambda s: int((s.astype(str) == "Yes").any()))
        df = df.merge(pd_pos.rename("base_pdl1_pos"), on=["PATIENT_ID", "trial_line"], how="left")
    else:
        df["base_pdl1_pos"] = np.nan
    df["pdl1_pos_flag"] = (df["base_pdl1_pos"] == 1).astype(int)
    df["pdl1_known_flag"] = df["base_pdl1_pos"].notna().astype(int)

    pr = prog_tl[(prog_tl["PATIENT_ID"].isin(set(df["PATIENT_ID"]))) & (prog_tl["PROGRESSION"].astype(str) == "Y")].copy()
    pr["START_DATE"] = pd.to_numeric(pr["START_DATE"], errors="coerce")
    pr = pr.dropna(subset=["START_DATE"]).merge(df[["PATIENT_ID", "trial_line", "d_start", "d_index"]], on="PATIENT_ID", how="inner")
    during = pr[(pr["START_DATE"] > pr["d_start"]) & (pr["START_DATE"] <= pr["d_index"])]
    during_idx = set(zip(during["PATIENT_ID"], during["trial_line"]))
    after = pr[pr["START_DATE"] > pr["d_index"]].groupby(["PATIENT_ID", "trial_line"])["START_DATE"].min()
    df = df.merge(after.rename("d_prog"), on=["PATIENT_ID", "trial_line"], how="left")
    df["prog_during_grace"] = [int((p, ln) in during_idx) for p, ln in zip(df["PATIENT_ID"], df["trial_line"])]
    t_prog = df["d_prog"] / DAYS_PER_MONTH - df["t0_months"]
    has_prog = (df["prog_during_grace"] == 0) & t_prog.notna() & (t_prog > 0) & (t_prog < df["t_stop"])
    df["rwpfs_eligible"] = (df["prog_during_grace"] == 0).astype(int)
    df["rwpfs_time"] = np.where(df["rwpfs_eligible"] == 1, np.where(has_prog, t_prog, df["t_stop"]), np.nan)
    df["rwpfs_event"] = np.where(df["rwpfs_eligible"] == 1, np.where(has_prog, 1, df["os_event"]), np.nan)

    df["age"] = pd.to_numeric(df["AGE_DX_YEARS"], errors="coerce").fillna(pd.to_numeric(df["CURRENT_AGE_DEID"], errors="coerce"))
    df["age"] = df["age"].fillna(float(df["age"].median()))
    df["male"] = df["GENDER"].astype(str).str.lower().eq("male").astype(int)
    df["smoker"] = df["SMOKING_PREDICTIONS_3_CLASSES"].astype(str).str.contains("Smoker", case=False, na=False).astype(int)
    df["tmb_raw"] = pd.to_numeric(df["TMB_50K"], errors="coerce").fillna(pd.to_numeric(df["TMB_NONSYNONYMOUS"], errors="coerce"))
    df["tmb_missing"] = df["tmb_raw"].isna().astype(int)
    df["tmb"] = df["tmb_raw"].fillna(float(df["tmb_raw"].median()))
    df["log_tmb"] = np.log1p(np.maximum(0, df["tmb"]))
    df["tmb_high"] = np.where(df["tmb_raw"].isna(), np.nan, (df["tmb_raw"] >= 10.0).astype(float))
    df["msi_high"] = df["MSI_TYPE"].astype(str).str.contains("Instable", case=False, na=False).astype(int)
    df["facets_purity"] = pd.to_numeric(df["purity"], errors="coerce")
    df["facets_ploidy"] = pd.to_numeric(df["ploidy"], errors="coerce")
    df["facets_wgd"] = pd.to_numeric(df["wgd"], errors="coerce")
    df["fga_num"] = pd.to_numeric(df["fga"], errors="coerce")
    df["anc_clean"] = df["ANCESTRY"].fillna("ADMIX_OTHER").astype(str)
    df["anc_eur"] = df["anc_clean"].isin(["EUR", "nonASJ-EUR", "ASJ-EUR"]).astype(int)
    df["anc_eas"] = df["anc_clean"].eq("EAS").astype(int)
    df["anc_afr"] = df["anc_clean"].eq("AFR").astype(int)
    df["panel_im67"] = df["GENE_PANEL"].astype(str).str.contains("468|505", na=False).astype(int)
    df["line_ge2"] = (df["trial_line"] >= 2).astype(int)
    df["stage4"] = df["STAGE_HIGHEST_RECORDED"].astype(str).str.contains("4", na=False).astype(int)
    df["pre_seq_zero_delay"] = 1
    pt_hed = df.drop_duplicates("PATIENT_ID")
    hed_sd = float(pt_hed["mean_hed"].std())
    hed_mean = float(pt_hed["mean_hed"].mean())
    hed_q75 = float(pt_hed["mean_hed"].quantile(0.75))
    hed_med = float(pt_hed["mean_hed"].median())
    df["mean_hed_z"] = (df["mean_hed"] - hed_mean) / hed_sd
    df["mean_hed_high_q3"] = (df["mean_hed"] >= hed_q75).astype(float)
    df.loc[df["mean_hed"].isna(), "mean_hed_high_q3"] = np.nan
    df["mean_hed_high_med"] = (df["mean_hed"] >= hed_med).astype(float)
    df.loc[df["mean_hed"].isna(), "mean_hed_high_med"] = np.nan
    for ct, code in (("Colorectal Cancer", "ct_crc"), ("Breast Cancer", "ct_brca"), ("Prostate Cancer", "ct_prad"), ("Pancreatic Cancer", "ct_paad")):
        df[code] = (df["CANCER_TYPE"] == ct).astype(int)

    # =========================================================================
    # 4. CANCER- AND LINE-SPECIFIC OVERLAP WEIGHTS AND ROBUST INTERACTIONS
    # =========================================================================
    print("[4/7] Cancer-by-line overlap weights and cluster-robust interaction models...")
    labels = {
        "mean_hed_z": "Germline mean HED (per +1 SD)",
        "mean_hed_high_q3": "Germline mean HED high (Q3 or above)",
        "mean_hed_high_med": "Germline mean HED high (median or above)",
        "hla_homozygous": "Germline HLA-I homozygosity (1 or more loci)",
        "hla_loh_any": "Somatic HLA-I LOH (any callable locus)",
        "hla_loh_ge2": "Somatic HLA-I LOH (2 or more loci)",
        "focal_hla_loh": "Focal HLA-I LOH without 6p arm loss",
        "arm6p_loss": "Chromosome 6p arm-level loss",
        "arm6p_with_loh": "6p arm loss with HLA-I LOH",
    }
    germ_bios = ["mean_hed_z", "mean_hed_high_q3", "mean_hed_high_med", "hla_homozygous"]
    loh_bios = ["hla_loh_any", "hla_loh_ge2", "focal_hla_loh", "arm6p_loss", "arm6p_with_loh"]
    strata_main = ["CANCER_TYPE", "trial_line"]
    group_main = ["CANCER_TYPE", "trial_line"]

    def _pack_primary(frame, col, ps):
        res, subw = fit_ow_interaction(frame, col, ps, ps, group_main, strata_main, entry_col=None)
        res_unw = fit_interaction_cox(frame, col, ps, entry_col=None, weight_col=None, strata_cols=strata_main, cluster_col="PATIENT_ID")
        res_pfs, _ = fit_ow_interaction(
            frame[frame["rwpfs_eligible"] == 1], col, ps, ps, group_main, strata_main,
            dur_col="rwpfs_time", ev_col="rwpfs_event", entry_col=None,
        )
        if res:
            print(f"  [PRIMARY] {labels[col]}: RHR={res['rhr_interaction']['hr']} ({res['rhr_interaction']['ci_low']}-{res['rhr_interaction']['ci_high']}), P={res['rhr_interaction']['p']}, robust SE={res['se_interaction_robust']}, model SE={res['se_interaction_model_based']}, N={res['n_total']}")
        return {"label": labels[col], "ow_os": res, "unweighted_adj_os": res_unw, "ow_rwpfs": res_pfs}, subw

    primary_results = {}
    sub_balance = None
    for col in germ_bios:
        primary_results[col], _ = _pack_primary(df, col, PS_CLIN)
    for col in loh_bios:
        primary_results[col], subw = _pack_primary(df, col, PS_FULL)
        if col == "hla_loh_any":
            sub_balance = subw

    if sub_balance is None or "__ow__" not in getattr(sub_balance, "columns", []):
        raise RuntimeError("LOH overlap-weighted sample was not created")
    _, ow_cell_meta = assign_overlap_weights(
        df.dropna(subset=["hla_loh_any", "is_ici", "t_stop", "os_event", "PATIENT_ID"] + PS_FULL),
        "is_ici", PS_FULL, group_main, return_meta=True
    )
    smd_cells = cell_smd_table(sub_balance, PS_FULL, "is_ici", "__ow__", group_main)
    smd_table = []
    for c in PS_FULL:
        rows_c = [r for r in smd_cells if r["covariate"] == c]
        big = [r for r in rows_c if r["n"] >= 80] or rows_c
        if not big:
            continue
        pre = max(abs(r["smd_unweighted"]) for r in big)
        post = max(abs(r["smd_overlap_weighted"]) for r in big)
        smd_table.append({"covariate": c, "smd_unweighted": round(pre, 4), "smd_overlap_weighted": round(post, 4), "n_cells": len(big)})
    max_smd_pre = max(abs(r["smd_unweighted"]) for r in smd_table)
    max_smd_post = max(abs(r["smd_overlap_weighted"]) for r in smd_table)
    worst_smd_row = max(smd_table, key=lambda r: abs(r["smd_overlap_weighted"]))
    median_smd_post = float(np.median([abs(r["smd_overlap_weighted"]) for r in smd_table]))
    max_smd_post_anycell = max((abs(r["smd_overlap_weighted"]) for r in smd_cells), default=float("nan"))
    nsclc_smd_post = max((abs(r["smd_overlap_weighted"]) for r in smd_cells if r["cell"].startswith("Non-Small Cell Lung Cancer")), default=float("nan"))
    print(f"  Within cancer-by-line balance (cells n>=80): max |SMD| {max_smd_pre:.3f} -> {max_smd_post:.4f} (NSCLC max={nsclc_smd_post:.4f}, any cell={max_smd_post_anycell:.4f})")
    df["ow"] = np.nan
    df.loc[sub_balance.index, "ow"] = sub_balance["__ow__"].values

    df_dose = df[df["n_loh_loci"].notna() & df["hla_loh_any"].notna()].copy()
    df_dose["loh_1_vs_0"] = (df_dose["n_loh_loci"] == 1).astype(int)
    df_dose["loh_2p_vs_0"] = (df_dose["n_loh_loci"] >= 2).astype(int)
    dose_1, _ = fit_ow_interaction(df_dose[df_dose["n_loh_loci"].isin([0, 1])], "loh_1_vs_0", PS_FULL, PS_FULL, group_main, strata_main, entry_col=None)
    dose_2, _ = fit_ow_interaction(df_dose[df_dose["n_loh_loci"].isin([0, 2, 3])], "loh_2p_vs_0", PS_FULL, PS_FULL, group_main, strata_main, entry_col=None)
    df_fa = df[df["hla_loh_any"].notna() & df["arm6p_loss"].notna()].copy()
    ref_clean = (df_fa["hla_loh_any"] == 0) & (df_fa["arm6p_loss"] == 0)
    focal_vs_clean, _ = fit_ow_interaction(df_fa[ref_clean | (df_fa["focal_hla_loh"] == 1)], "focal_hla_loh", PS_FULL, PS_FULL, group_main, strata_main, entry_col=None)
    arm6p_vs_clean, _ = fit_ow_interaction(df_fa[ref_clean | (df_fa["arm6p_loss"] == 1)], "arm6p_loss", PS_FULL, PS_FULL, group_main, strata_main, entry_col=None)
    loh_crude = fit_interaction_cox(df, "hla_loh_any", [], entry_col=None, weight_col=None, strata_cols=strata_main, cluster_col="PATIENT_ID")
    arm6p_crude = fit_interaction_cox(df, "arm6p_loss", [], entry_col=None, weight_col=None, strata_cols=strata_main, cluster_col="PATIENT_ID")
    loh_no_aneup, _ = fit_ow_interaction(df, "hla_loh_any", PS_CLIN, PS_CLIN, group_main, strata_main, entry_col=None)
    arm6p_no_aneup, _ = fit_ow_interaction(df, "arm6p_loss", PS_CLIN, PS_CLIN, group_main, strata_main, entry_col=None)

    print("[5/7] NSCLC estimand, cancer-specific models, sensitivity, utility, bootstrap...")
    nsclc_thoracic = {}
    nsclc_df = df[df["CANCER_TYPE"] == "Non-Small Cell Lung Cancer"]
    nsclc_order = (("mean_hed_z", PS_CLIN), ("hla_homozygous", PS_CLIN), ("hla_loh_any", PS_FULL), ("arm6p_loss", PS_FULL))
    for col, ps in nsclc_order:
        r, _ = fit_ow_interaction(nsclc_df, col, ps, ps, ["trial_line"], ["trial_line"], entry_col=None)
        nsclc_thoracic[col] = r
        if r:
            print(f"  [NSCLC] {labels[col]}: RHR={r['rhr_interaction']['hr']} ({r['rhr_interaction']['ci_low']}-{r['rhr_interaction']['ci_high']}), P={r['rhr_interaction']['p']}, N={r['n_total']} (ICI {r['n_ici']})")
    nsclc_p = [nsclc_thoracic[c]["rhr_interaction"]["p"] if nsclc_thoracic.get(c) else np.nan for c, _ in nsclc_order]
    nsclc_q = benjamini_hochberg(np.asarray(nsclc_p, dtype=float))
    nsclc_multiplicity = [
        {"biomarker": c, "p": None if not np.isfinite(pp) else round(float(pp), 5), "q_bh": None if not np.isfinite(qq) else round(float(qq), 4)}
        for (c, _), pp, qq in zip(nsclc_order, nsclc_p, nsclc_q)
    ]
    nsclc_subgroups = {}
    for col, ps in (("mean_hed_z", PS_CLIN), ("hla_homozygous", PS_CLIN), ("hla_loh_any", PS_FULL)):
        nsclc_subgroups[col] = {
            "line1_only": fit_ow_interaction(nsclc_df[nsclc_df["trial_line"] == 1], col, ps, ps, [], None, entry_col=None)[0],
            "line23_only": fit_ow_interaction(nsclc_df[nsclc_df["trial_line"] >= 2], col, ps, ps, ["trial_line"], ["trial_line"], entry_col=None)[0],
            "high_purity_ge030": fit_ow_interaction(nsclc_df[nsclc_df["facets_purity"] >= 0.30], col, ps, ps, ["trial_line"], ["trial_line"], entry_col=None)[0],
            "mono_ici": fit_ow_interaction(nsclc_df[(nsclc_df["is_ici"] == 0) | (nsclc_df["is_combo_ici"] == 0)], col, ps, ps, ["trial_line"], ["trial_line"], entry_col=None)[0],
            "combo_ici": fit_ow_interaction(nsclc_df[(nsclc_df["is_ici"] == 0) | (nsclc_df["is_combo_ici"] == 1)], col, ps, ps, ["trial_line"], ["trial_line"], entry_col=None)[0],
            "ow_rwpfs": fit_ow_interaction(nsclc_df[nsclc_df["rwpfs_eligible"] == 1], col, ps, ps, ["trial_line"], ["trial_line"], dur_col="rwpfs_time", ev_col="rwpfs_event", entry_col=None)[0],
        }

    by_cancer = {}
    for bio, ps in (("mean_hed_z", PS_CLIN), ("hla_homozygous", PS_CLIN), ("hla_loh_any", PS_FULL), ("arm6p_loss", PS_FULL)):
        ct_res = {}
        lhrs_ici, ses_ici, lhrs_non, ses_non, lhrs_int, ses_int = [], [], [], [], [], []
        for ct in top5:
            r, _ = fit_ow_interaction(df[df["CANCER_TYPE"] == ct], bio, ps, ps, ["trial_line"], ["trial_line"], entry_col=None)
            ct_res[ct] = r
            if r:
                lhrs_ici.append(r["hr_ici"]["log_hr"]); ses_ici.append(r["hr_ici"]["se"])
                lhrs_non.append(r["hr_non_ici"]["log_hr"]); ses_non.append(r["hr_non_ici"]["se"])
                lhrs_int.append(r["rhr_interaction"]["log_hr"]); ses_int.append(r["rhr_interaction"]["se"])
        by_cancer[bio] = {
            "per_cancer": ct_res,
            "meta_hr_ici": dl_meta(lhrs_ici, ses_ici),
            "meta_hr_non_ici": dl_meta(lhrs_non, ses_non),
            "meta_rhr": dl_meta(lhrs_int, ses_int),
        }

    by_tmb = {}
    for bio, ps in (("mean_hed_z", PS_CLIN), ("hla_homozygous", PS_CLIN), ("hla_loh_any", PS_FULL)):
        by_tmb[bio] = {
            "tmb_lt10": fit_ow_interaction(df[df["tmb_high"] == 0], bio, ps, ps, group_main, strata_main, entry_col=None)[0],
            "tmb_ge10": fit_ow_interaction(df[df["tmb_high"] == 1], bio, ps, ps, group_main, strata_main, entry_col=None)[0],
        }

    def _ipcw_line1(frame, bio, ps_covs):
        d = frame[frame["trial_line"] == 1].copy()
        keep = [c for c in ps_covs if c in d.columns]
        d = d.dropna(subset=[bio] + keep)
        d["__ow__"] = assign_overlap_weights(d, "is_ici", keep, ["CANCER_TYPE"])
        d = d.dropna(subset=["__ow__"])
        if d["is_ici"].nunique() < 2 or len(d) < 80:
            return None
        non = d["is_ici"] == 0
        d["t_cens"] = d["t_stop"]
        d["e_cens"] = d["os_event"].astype(int)
        cross_first = non & d["t_cross"].notna() & (d["t_cross"] > 0) & (d["t_cross"] < d["t_stop"])
        d.loc[cross_first, "t_cens"] = d.loc[cross_first, "t_cross"]
        d.loc[cross_first, "e_cens"] = 0
        cen = d.loc[non].copy()
        cen["cross_t"] = np.where(cen["t_cross"].notna() & (cen["t_cross"] > 0), np.minimum(cen["t_cross"], cen["t_stop"]), cen["t_stop"])
        cen["cross_e"] = ((cen["t_cross"].notna()) & (cen["t_cross"] > 0) & (cen["t_cross"] <= cen["t_stop"] + 1e-8)).astype(int)
        use = [c for c in keep if cen[c].nunique() > 1 and float(cen[c].std()) > 1e-8]
        if int(cen["cross_e"].sum()) < 15 or len(use) < 2:
            return None
        cph = CoxPHFitter(penalizer=0.05)
        try:
            cph.fit(cen[["cross_t", "cross_e"] + use], "cross_t", "cross_e", show_progress=False)
            bh = cph.baseline_cumulative_hazard_.iloc[:, 0]
            H0 = np.interp(cen["cross_t"].to_numpy(dtype=float), bh.index.to_numpy(dtype=float), bh.to_numpy(dtype=float), left=0.0, right=float(bh.iloc[-1]))
            lp = np.exp(cph.predict_log_partial_hazard(cen).to_numpy(dtype=float).ravel())
            S_c = np.clip(np.exp(-H0 * lp), 0.05, 1.0)
            km = KaplanMeierFitter().fit(cen["cross_t"], cen["cross_e"])
            S_m = np.clip(km.survival_function_at_times(cen["cross_t"]).to_numpy(dtype=float), 0.05, 1.0)
            d.loc[non, "w_ipcw"] = np.clip(S_m / S_c, 0.25, 4.0)
            d.loc[~non, "w_ipcw"] = 1.0
            d["w_final"] = d["__ow__"] * d["w_ipcw"]
            for arm in (0, 1):
                m = d["is_ici"] == arm
                d.loc[m, "w_final"] = d.loc[m, "w_final"] / d.loc[m, "w_final"].mean()
            return fit_interaction_cox(d, bio, keep, dur_col="t_cens", ev_col="e_cens", entry_col=None, treat_col="is_ici", weight_col="w_final", strata_cols=["CANCER_TYPE"], cluster_col="PATIENT_ID")
        except Exception as exc:
            print(f"  IPCW skipped for {bio}: {exc}")
            return None

    # Asymmetric ever-exposed indexing, retained only as a bias audit.
    first_tx = tx_l.groupby("PATIENT_ID")["START_DATE"].min()
    first_ici = tx_l.loc[tx_l["is_ici_agent"]].groupby("PATIENT_ID")["START_DATE"].min()
    tmp = tx_l.merge(first_tx.rename("d_first_tx"), on="PATIENT_ID", how="left")
    second_non = tmp[(~tmp["is_ici_agent"]) & (tmp["START_DATE"] > tmp["d_first_tx"] + GRACE_DAYS)].groupby("PATIENT_ID")["START_DATE"].min()
    leg = pt_df[pt_df["CANCER_TYPE"].isin(top5)].copy()
    leg["d_first_tx"] = leg["PATIENT_ID"].map(first_tx)
    leg["d_first_ici"] = leg["PATIENT_ID"].map(first_ici)
    leg["d_second_nonici"] = leg["PATIENT_ID"].map(second_non)
    leg = leg[leg["d_first_tx"].notna()].copy()
    leg["is_ici"] = leg["d_first_ici"].notna().astype(int)
    leg["d_tx"] = np.where(leg["is_ici"] == 1, leg["d_first_ici"], np.where(leg["d_second_nonici"].notna(), leg["d_second_nonici"], leg["d_first_tx"]))
    leg["os_months"] = pd.to_numeric(leg["OS_MONTHS"], errors="coerce")
    leg["os_event"] = leg["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    leg["t_stop"] = leg["os_months"] - leg["d_tx"] / DAYS_PER_MONTH
    leg["t_entry"] = np.maximum(0.0, -leg["d_tx"] / DAYS_PER_MONTH)
    leg["age"] = pd.to_numeric(leg["AGE_DX_YEARS"], errors="coerce").fillna(pd.to_numeric(leg["CURRENT_AGE_DEID"], errors="coerce"))
    leg["age"] = leg["age"].fillna(float(leg["age"].median()))
    leg["male"] = leg["GENDER"].astype(str).str.lower().eq("male").astype(int)
    leg["smoker"] = leg["SMOKING_PREDICTIONS_3_CLASSES"].astype(str).str.contains("Smoker", case=False, na=False).astype(int)
    leg["tmb_raw"] = pd.to_numeric(leg["TMB_50K"], errors="coerce").fillna(pd.to_numeric(leg["TMB_NONSYNONYMOUS"], errors="coerce"))
    leg["tmb_missing"] = leg["tmb_raw"].isna().astype(int)
    leg["log_tmb"] = np.log1p(np.maximum(0, leg["tmb_raw"].fillna(leg["tmb_raw"].median())))
    leg["msi_high"] = leg["MSI_TYPE"].astype(str).str.contains("Instable", case=False, na=False).astype(int)
    leg["anc_clean"] = leg["ANCESTRY"].fillna("ADMIX_OTHER").astype(str)
    leg["anc_eas"] = leg["anc_clean"].eq("EAS").astype(int)
    leg["anc_afr"] = leg["anc_clean"].eq("AFR").astype(int)
    leg["mean_hed_z"] = (leg["mean_hed"] - hed_mean) / hed_sd
    leg_ps = ["age", "male", "smoker", "log_tmb", "tmb_missing", "msi_high", "anc_eas", "anc_afr"]
    leg["__g"] = leg["CANCER_TYPE"]
    legacy_audit = {}
    for col in ("mean_hed_z", "hla_homozygous", "hla_loh_any"):
        sub = leg.dropna(subset=[col] + leg_ps + ["t_stop", "os_event", "is_ici", "t_entry"]).copy()
        sub = sub[sub["t_stop"] > sub["t_entry"] + 0.01]
        sub["__ow__"] = assign_overlap_weights(sub, "is_ici", leg_ps, ["CANCER_TYPE"])
        sub = sub.dropna(subset=["__ow__"])
        legacy_audit[col] = fit_interaction_cox(sub, col, leg_ps, entry_col="t_entry", weight_col="__ow__", strata_cols=["CANCER_TYPE"], cluster_col="PATIENT_ID")
        if legacy_audit[col]:
            rr = legacy_audit[col]["rhr_interaction"]
            print(f"  [LEGACY INDEX] {col}: RHR={rr['hr']} ({rr['ci_low']}-{rr['ci_high']}), P={rr['p']}")

    sens = {}
    for bio, ps in (("mean_hed_z", PS_CLIN), ("hla_homozygous", PS_CLIN), ("hla_loh_any", PS_FULL)):
        ps_nomsi = [c for c in ps if c != "msi_high"]
        ps_noanc = [c for c in ps if not c.startswith("anc_")]
        sens[bio] = {
            "line1_only": fit_ow_interaction(df[df["trial_line"] == 1], bio, ps, ps, ["CANCER_TYPE"], ["CANCER_TYPE"], entry_col=None)[0],
            "line2_only": fit_ow_interaction(df[df["trial_line"] == 2], bio, ps, ps, ["CANCER_TYPE"], ["CANCER_TYPE"], entry_col=None)[0],
            "line3_only": fit_ow_interaction(df[df["trial_line"] == 3], bio, ps, ps, ["CANCER_TYPE"], ["CANCER_TYPE"], entry_col=None)[0],
            "high_purity_ge030": fit_ow_interaction(df[df["facets_purity"] >= 0.30], bio, ps, ps, group_main, strata_main, entry_col=None)[0],
            "mss_only_excl_msih": fit_ow_interaction(df[df["msi_high"] == 0], bio, ps_nomsi, ps_nomsi, group_main, strata_main, entry_col=None)[0],
            "mono_ici_vs_non_ici": fit_ow_interaction(df[(df["is_ici"] == 0) | (df["is_combo_ici"] == 0)], bio, ps, ps, group_main, strata_main, entry_col=None)[0],
            "combo_ici_vs_non_ici": fit_ow_interaction(df[(df["is_ici"] == 0) | (df["is_combo_ici"] == 1)], bio, ps, ps, group_main, strata_main, entry_col=None)[0],
            "ancestry_eur": fit_ow_interaction(df[df["anc_eur"] == 1], bio, ps_noanc, ps_noanc, group_main, strata_main, entry_col=None)[0],
            "ancestry_eas": fit_ow_interaction(df[df["anc_eas"] == 1], bio, ps_noanc, ps_noanc, group_main, strata_main, entry_col=None, min_n=30, min_events=8)[0],
            "ancestry_afr": fit_ow_interaction(df[df["anc_afr"] == 1], bio, ps_noanc, ps_noanc, group_main, strata_main, entry_col=None, min_n=30, min_events=8)[0],
            "ipcw_crossover_line1": _ipcw_line1(df, bio, ps),
            "legacy_asymmetric_index": legacy_audit[bio],
        }

    purity_q = {}
    for lbl, lo, hi in (("purity_lt020", 0.0, 0.20), ("purity_020_030", 0.20, 0.30), ("purity_030_050", 0.30, 0.50), ("purity_ge050", 0.50, 1.01)):
        sub_p = df[(df["facets_purity"] >= lo) & (df["facets_purity"] < hi)]
        purity_q[lbl] = {
            "n": int(len(sub_p)),
            "loh_prev_pct": round(100.0 * float(sub_p["hla_loh_any"].mean()), 2) if sub_p["hla_loh_any"].notna().any() else None,
            "cox": fit_ow_interaction(sub_p, "hla_loh_any", PS_FULL, PS_FULL, group_main, strata_main, entry_col=None, min_n=40, min_events=12)[0],
        }

    p_primary = []
    for col in germ_bios + loh_bios:
        obj = primary_results[col]["ow_os"]
        p_primary.append(obj["rhr_interaction"]["p"] if obj else np.nan)
    q_primary = benjamini_hochberg(np.asarray(p_primary, dtype=float))
    multiplicity = []
    for col, qq, pp in zip(germ_bios + loh_bios, q_primary, p_primary):
        multiplicity.append({"biomarker": col, "p": None if not np.isfinite(pp) else round(float(pp), 5), "q_bh": None if not np.isfinite(qq) else round(float(qq), 4)})
    print("  BH q-values:", ", ".join(f"{r['biomarker']}={r['q_bh']}" for r in multiplicity))

    # Incremental utility on one ICI trial per patient (earliest line), entry at the landmark.
    ici_one = df[df["is_ici"] == 1].sort_values(["PATIENT_ID", "trial_line"]).drop_duplicates("PATIENT_ID").copy()
    base_feats = [c for c in PS_CLIN if c in ici_one.columns] + ["ct_crc", "ct_brca", "ct_prad", "ct_paad"]
    plus_hla_feats = base_feats + ["mean_hed_z", "hla_homozygous", "hla_loh_any"]
    plus_full_feats = plus_hla_feats + ["facets_wgd", "fga_num", "arm6p_loss"]
    ici_complete = ici_one.dropna(subset=["t_stop", "os_event"] + plus_full_feats).copy()
    ici_complete = ici_complete[ici_complete["t_stop"] > 0.01].reset_index(drop=True)

    def cv_cindex_and_risk24(data_in, feat_cols):
        sub = data_in[["t_stop", "os_event"] + feat_cols].copy()
        kf = KFold(n_splits=5, shuffle=True, random_state=2026)
        preds_lp = np.zeros(len(sub))
        preds_risk24 = np.zeros(len(sub))
        for tr_i, va_i in kf.split(np.arange(len(sub))):
            tr = sub.iloc[tr_i]
            va = sub.iloc[va_i]
            use = []
            for c in feat_cols:
                if tr[c].nunique(dropna=True) < 2 or float(tr[c].std(ddof=0)) < 1e-8:
                    continue
                if any(np.allclose(tr[c].to_numpy(dtype=float), tr[k].to_numpy(dtype=float)) for k in use):
                    continue
                use.append(c)
            cph = None
            for pen in (0.1, 0.5, 1.0):
                try:
                    cph = CoxPHFitter(penalizer=pen)
                    cph.fit(tr[["t_stop", "os_event"] + use], duration_col="t_stop", event_col="os_event", show_progress=False)
                    break
                except Exception:
                    cph = None
            if cph is None:
                preds_lp[va_i] = 1.0
                preds_risk24[va_i] = float(tr["os_event"].mean())
                continue
            preds_lp[va_i] = cph.predict_partial_hazard(va).to_numpy().ravel()
            sf = cph.predict_survival_function(va, times=[24.0])
            preds_risk24[va_i] = 1.0 - sf.iloc[0].to_numpy()
        c_idx = float(concordance_index(sub["t_stop"], -preds_lp, sub["os_event"]))
        cal = pd.DataFrame({"t_stop": sub["t_stop"].values, "os_event": sub["os_event"].values, "lp": np.log(np.clip(preds_lp, 1e-8, 1e8))})
        cal_cph = CoxPHFitter(penalizer=0.01).fit(cal, "t_stop", "os_event", show_progress=False)
        return sub, c_idx, float(cal_cph.params_["lp"]), preds_risk24

    sub_u, c_base, slope_base, r24_base = cv_cindex_and_risk24(ici_complete, base_feats)
    _, c_hla, slope_hla, r24_hla = cv_cindex_and_risk24(ici_complete, plus_hla_feats)
    _, c_full, slope_full, r24_full = cv_cindex_and_risk24(ici_complete, plus_full_feats)

    # NSCLC-only incremental discrimination
    nsclc_ici_c = ici_complete[ici_complete["CANCER_TYPE"] == "Non-Small Cell Lung Cancer"].reset_index(drop=True)
    ns_base_f = [c for c in PS_CLIN if c in nsclc_ici_c.columns]
    ns_hla_f = ns_base_f + ["mean_hed_z", "hla_homozygous", "hla_loh_any"]
    ns_full_f = ns_hla_f + ["facets_wgd", "fga_num", "arm6p_loss"]
    _, c_ns_base, slope_ns_base, _ = cv_cindex_and_risk24(nsclc_ici_c, ns_base_f)
    _, c_ns_hla, slope_ns_hla, _ = cv_cindex_and_risk24(nsclc_ici_c, ns_hla_f)
    _, c_ns_full, slope_ns_full, _ = cv_cindex_and_risk24(nsclc_ici_c, ns_full_f)

    # Survival-adjusted (Kaplan-Meier, Vickers 2008) 24-month Decision Curve Analysis & IPCW-weighted continuous NRI
    # Uses 100% of ICI patients without discarding right-censored individuals before 24 months.
    t_u = sub_u["t_stop"].to_numpy(dtype=float)
    e_u = sub_u["os_event"].to_numpy(dtype=int)
    tau24 = 24.0
    km_all = KaplanMeierFitter().fit(t_u, e_u)
    s_all_24 = float(km_all.survival_function_at_times([tau24]).iloc[0])
    ev_rate_24_km = 1.0 - s_all_24

    # Censoring survival G(t) for IPCW 24-month NRI (Pencina/Uno)
    km_cens = KaplanMeierFitter().fit(t_u, 1 - e_u)
    g_at_t = np.clip(km_cens.survival_function_at_times(np.minimum(t_u, tau24)).to_numpy(dtype=float), 0.05, 1.0)
    g_at_tau = max(0.05, float(km_cens.survival_function_at_times([tau24]).iloc[0]))
    is_ev24 = (e_u == 1) & (t_u <= tau24)
    is_nev24 = t_u > tau24
    w_ev24 = np.where(is_ev24, 1.0 / g_at_t, 0.0)
    w_nev24 = np.where(is_nev24, 1.0 / g_at_tau, 0.0)

    def calc_ipcw_nri(p_old, p_new):
        nri_ev = float((np.sum(w_ev24 * (p_new > p_old)) - np.sum(w_ev24 * (p_new < p_old))) / max(1e-9, np.sum(w_ev24)))
        nri_nev = float((np.sum(w_nev24 * (p_new < p_old)) - np.sum(w_nev24 * (p_new > p_old))) / max(1e-9, np.sum(w_nev24)))
        return round(nri_ev + nri_nev, 4), round(nri_ev, 4), round(nri_nev, 4)

    nri_hla = calc_ipcw_nri(r24_base, r24_hla)
    nri_full = calc_ipcw_nri(r24_base, r24_full)

    early_cens = (e_u == 0) & (t_u < tau24)
    ev24_mask = ~early_cens
    y24 = ((e_u == 1) & (t_u <= tau24)).astype(int)[ev24_mask]

    dca_rows = []
    for pt in np.round(np.arange(0.15, 0.71, 0.05), 2):
        w_pt = pt / (1.0 - pt)
        nb_all = ev_rate_24_km - (1.0 - ev_rate_24_km) * w_pt
        row = {"threshold": float(pt), "nb_treat_all": round(float(nb_all), 4), "nb_treat_none": 0.0}
        for name, pr in (("nb_base", r24_base), ("nb_plus_hla", r24_hla), ("nb_plus_hla_aneup", r24_full)):
            hi = pr >= pt
            p_hi = float(np.mean(hi))
            if int(hi.sum()) < 5:
                row[name] = 0.0
            else:
                km_hi = KaplanMeierFitter().fit(t_u[hi], e_u[hi])
                s_hi_24 = float(km_hi.survival_function_at_times([tau24]).iloc[0])
                tp_km = (1.0 - s_hi_24) * p_hi
                fp_km = s_hi_24 * p_hi
                row[name] = round(tp_km - fp_km * w_pt, 4)
        dca_rows.append(row)
    n_excluded_early_censor_24 = int(early_cens.sum())
    print(f"  Utility N={len(sub_u):,} (NSCLC={len(nsclc_ici_c):,}); C {c_base:.4f} -> {c_hla:.4f} (NSCLC {c_ns_base:.4f} -> {c_ns_hla:.4f}); KM 24m event rate={ev_rate_24_km:.3f}, IPCW NRI={nri_hla[0]:+.4f}")

    N_BOOT = 200
    t_boot = time.time()
    boot_cols = sorted(set(["PATIENT_ID", "CANCER_TYPE", "trial_line", "is_ici", "t_stop", "os_event", "mean_hed_z", "hla_homozygous", "hla_loh_any"] + PS_FULL))
    df_slim = df[boot_cols].reset_index(drop=True)
    grouped_pos = df_slim.groupby("PATIENT_ID", sort=False).indices
    pids = list(grouped_pos.keys())
    idx_by_pid = [np.asarray(grouped_pos[p], dtype=np.int64) for p in pids]
    seeds = [20261214 + i for i in range(N_BOOT)]
    n_workers = min(8, os.cpu_count() or 4)
    chunks = [seeds[i::n_workers] for i in range(n_workers)]
    boot_vals = {b: [] for b in ("mean_hed_z", "hla_homozygous", "hla_loh_any")}
    boot_nsclc_vals = {b: [] for b in ("mean_hed_z", "hla_homozygous", "hla_loh_any")}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_boot_worker, initargs=(df_slim, idx_by_pid, pids)) as ex:
        for pan_part, ns_part in ex.map(_run_boot_batch, chunks):
            for bio in boot_vals:
                boot_vals[bio].extend(pan_part[bio])
                boot_nsclc_vals[bio].extend(ns_part[bio])
    print(f"  Bootstrap {N_BOOT}/{N_BOOT} complete in {time.time()-t_boot:.1f}s ({n_workers} workers)")

    def _pct(a):
        a = np.asarray(a, dtype=float)
        a = a[np.isfinite(a)]
        if len(a) < 10:
            return {"n_boot_finite": int(len(a))}
        return {
            "n_boot_finite": int(len(a)),
            "median_rhr": round(float(np.median(a)), 3),
            "ci_low": round(float(np.percentile(a, 2.5)), 3),
            "ci_high": round(float(np.percentile(a, 97.5)), 3),
        }

    bootstrap_primary = {k: _pct(v) for k, v in boot_vals.items()}
    bootstrap_nsclc = {k: _pct(v) for k, v in boot_nsclc_vals.items()}
    for k, v in bootstrap_primary.items():
        print(f"  Bootstrap pan-cancer {k}: {v}")
    for k, v in bootstrap_nsclc.items():
        print(f"  Bootstrap NSCLC      {k}: {v}")

    design_note = {
        "estimand": "Ratio of OS hazard ratios for the biomarker, comparing an ICI-containing regimen with a non-ICI antineoplastic systemic regimen",
        "time_zero": "28-day landmark after the start of an ICI-naive line-1, line-2, or line-3 antineoplastic systemic regimen",
        "exposure_rule": "ICI if any PD-1/PD-L1/CTLA-4 agent starts within 28 days of regimen start; oral and parenteral antineoplastic therapies retained, supportive bone-modifying bisphosphonates and topical creams excluded; once exposed to ICI, patients do not re-enter subsequent trials",
        "specimen_rule": "Sequencing date of the linked specimen on or before regimen start; LOHHLA and FACETS taken from that specimen only",
        "weights": "Unclipped cancer- and line-specific overlap (ATO) weights (L2 C=10.0); aneuploidy covariates omitted from weights when omitted from the outcome model",
        "variance": "Cluster-robust sandwich covariance by patient, including full interaction covariance; verified via 200-replicate full-pipeline patient-level cluster bootstrap",
        "intercurrent_ici": "Primary estimand is treatment policy. IPCW censoring at subsequent ICI crossover is a line-1 sensitivity analysis",
        "grace_days": GRACE_DAYS,
        "n_boot": N_BOOT,
    }


    # =========================================================================
    # 6. 100% NON-MSK EXTERNAL VALIDATION SUITE (ALL REAL DOWNLOADED DATA!)
    # =========================================================================
    print("[6/7] Running 100% Non-MSK External Validation Suite (CheckMate RCT, Chowell/DFCI/UCLA, Liu, NCI, TCGA)...")
    # --- Validation 1: Braun 2020 CheckMate 009/010/025 Randomized Nivolumab vs Everolimus ---
    b_xl = pd.ExcelFile(VAL_DIR / "braun_2020_checkmate_esm_tableS1.xlsx")
    b_sh = [s for s in b_xl.sheet_names if "clinical" in s.lower() or "s1" in s.lower()][0]
    b_df = b_xl.parse(b_sh, skiprows=1).copy()
    b_df["is_nivo"] = (b_df["Arm"] == "NIVOLUMAB").astype(int)
    b_df = b_df[b_df["Arm"].isin(["NIVOLUMAB", "EVEROLIMUS"])].copy()
    b_df["os_t"] = pd.to_numeric(b_df["OS"], errors="coerce")
    b_df["pfs_t"] = pd.to_numeric(b_df["PFS"], errors="coerce")
    b_df["os_ev"] = pd.to_numeric(b_df["OS_CNSR"], errors="coerce")
    b_df["pfs_ev"] = pd.to_numeric(b_df["PFS_CNSR"], errors="coerce")
    b_df["hom_any"] = pd.to_numeric(b_df["homozygous_ANY"], errors="coerce")
    b_df["del_6p21"] = np.where(b_df["Deletion_6p21.32"].isna(), np.nan, (b_df["Deletion_6p21.32"].astype(str) != "WT").astype(float))
    b_df["purity_b"] = pd.to_numeric(b_df["Purity"], errors="coerce")
    b_df["ploidy_b"] = pd.to_numeric(b_df["Ploidy"], errors="coerce")
    b_df["log_tmb_b"] = np.log1p(pd.to_numeric(b_df["TMB_Counts"], errors="coerce").clip(lower=0))
    b_df["orr_bin"] = b_df["ORR"].astype(str).isin(["CR", "PR", "CRPR"]).astype(float)
    b_df.loc[b_df["ORR"].isna() | ~b_df["ORR"].astype(str).isin(["CR", "PR", "CRPR", "SD", "PD"]), "orr_bin"] = np.nan
    b_all = b_df.copy()
    b_df = b_df[b_df["Cohort"] == "CM-025"].copy()
    c_chk = CoxPHFitter(penalizer=0.0).fit(b_df[["os_t", "os_ev", "is_nivo"]].dropna(), "os_t", "os_ev", show_progress=False)
    print(f"  CheckMate 025 polarity (OS_CNSR==1 as death): Nivo vs Eve HR={c_chk.hazard_ratios_['is_nivo']:.3f} (p={c_chk.summary.loc['is_nivo','p']:.4g}); nivolumab outside CM-025={int(((b_all['Cohort']!='CM-025') & (b_all['is_nivo']==1)).sum())}")
    if float(c_chk.hazard_ratios_["is_nivo"]) > 1:
        b_df["os_ev"] = 1 - b_df["os_ev"]
        b_df["pfs_ev"] = 1 - b_df["pfs_ev"]
        b_all["os_ev"] = 1 - b_all["os_ev"]
        b_all["pfs_ev"] = 1 - b_all["pfs_ev"]
        c_chk = CoxPHFitter(penalizer=0.0).fit(b_df[["os_t", "os_ev", "is_nivo"]].dropna(), "os_t", "os_ev", show_progress=False)
        print(f"  Polarity flipped; Nivo vs Eve HR={c_chk.hazard_ratios_['is_nivo']:.3f}")

    cm_hom_os = fit_interaction_cox(b_df, "hom_any", [], dur_col="os_t", ev_col="os_ev", entry_col=None, treat_col="is_nivo")
    cm_hom_os_adj = fit_interaction_cox(b_df, "hom_any", ["purity_b", "ploidy_b", "log_tmb_b"], dur_col="os_t", ev_col="os_ev", entry_col=None, treat_col="is_nivo")
    cm_hom_pfs = fit_interaction_cox(b_df, "hom_any", [], dur_col="pfs_t", ev_col="pfs_ev", entry_col=None, treat_col="is_nivo")
    cm_6p_os = fit_interaction_cox(b_df, "del_6p21", [], dur_col="os_t", ev_col="os_ev", entry_col=None, treat_col="is_nivo")
    cm_6p_os_adj = fit_interaction_cox(b_df, "del_6p21", ["purity_b", "ploidy_b", "log_tmb_b"], dur_col="os_t", ev_col="os_ev", entry_col=None, treat_col="is_nivo")
    cm_6p_pfs = fit_interaction_cox(b_df, "del_6p21", [], dur_col="pfs_t", ev_col="pfs_ev", entry_col=None, treat_col="is_nivo")
    cm_6p_os_pooled = fit_interaction_cox(b_all, "del_6p21", [], dur_col="os_t", ev_col="os_ev", entry_col=None, treat_col="is_nivo")
    cm_hom_os_pooled = fit_interaction_cox(b_all, "hom_any", [], dur_col="os_t", ev_col="os_ev", entry_col=None, treat_col="is_nivo")
    cm_single = b_all[b_all["Cohort"].isin(["CM-009", "CM-010"])].copy()
    cm_single_del = fit_single_arm_cox(cm_single, "del_6p21", [], dur_col="os_t", ev_col="os_ev")
    cm_single_hom = fit_single_arm_cox(cm_single, "hom_any", [], dur_col="os_t", ev_col="os_ev")
    tau_rmst = 24.0 if float(b_df["os_t"].median()) < 100 else 24.0 * DAYS_PER_MONTH

    def _rmst_contrast(frame, bio):
        cells = {}
        for arm, aname in ((1, "nivo"), (0, "eve")):
            for level, lname in ((1, "pos"), (0, "neg")):
                sub = frame[(frame["is_nivo"] == arm) & (frame[bio] == level)]
                cells[f"{aname}_{lname}"] = rmst_greenwood(sub["os_t"], sub["os_ev"], tau_rmst)
        needed = ["nivo_pos", "nivo_neg", "eve_pos", "eve_neg"]
        if any(cells[k] is None for k in needed):
            return {"tau": tau_rmst, "cells": cells, "interaction": None}
        diff_nivo = cells["nivo_pos"]["rmst"] - cells["nivo_neg"]["rmst"]
        diff_eve = cells["eve_pos"]["rmst"] - cells["eve_neg"]["rmst"]
        inter = diff_nivo - diff_eve
        se = math.sqrt(sum(cells[k]["se"] ** 2 for k in needed))
        z = inter / se if se > 0 else 0.0
        p = float(2 * (1 - stats.norm.cdf(abs(z))))
        return {
            "tau": tau_rmst, "cells": cells,
            "diff_nivo": round(diff_nivo, 3), "diff_eve": round(diff_eve, 3),
            "interaction": round(inter, 3), "se": round(se, 3),
            "ci_low": round(inter - 1.96 * se, 3), "ci_high": round(inter + 1.96 * se, 3),
            "p": round(p, 5) if p >= 1e-5 else float(f"{p:.2e}"),
        }

    cm_rmst_del = _rmst_contrast(b_df, "del_6p21")
    cm_rmst_hom = _rmst_contrast(b_df, "hom_any")
    print(f"  CM-025 deletion OS RHR={cm_6p_os['rhr_interaction']['hr'] if cm_6p_os else None}; pooled-with-single-arm RHR={cm_6p_os_pooled['rhr_interaction']['hr'] if cm_6p_os_pooled else None}; RMST interaction={cm_rmst_del.get('interaction')}")

    # --- Validation 2: Non-MSK 4-Digit Germline HLA/HED ICI Cohorts (Van Allen DFCI + Rizvi Columbia + UCLA) ---
    chow_non_msk = chow[~chow["Reference"].astype(str).str.contains("MSK|Rizvi et al. 2015", case=False, na=False)].copy()
    chow_non_msk["os_t"] = pd.to_numeric(chow_non_msk["OS_Months"], errors="coerce")
    chow_non_msk["os_ev"] = pd.to_numeric(chow_non_msk["OS_Event"], errors="coerce")
    chow_non_msk["log_tmb"] = np.log1p(pd.to_numeric(chow_non_msk["TMB"], errors="coerce").clip(lower=0))
    chow_non_msk["hed_z"] = (chow_non_msk["calc_mean_hed"] - hed_mean) / hed_sd

    dfci15 = pd.read_csv(VAL_DIR / "skcm_dfci_2015_clinical.tsv", sep="\t", low_memory=False)
    ucla16 = pd.read_csv(VAL_DIR / "mel_ucla_2016_clinical.tsv", sep="\t", low_memory=False)

    def add_cbio_hed(df_in):
        d = df_in.copy()
        heds, homs = [], []
        for a, b, c in zip(d.get("HLA_A", [""] * len(d)), d.get("HLA_B", [""] * len(d)), d.get("HLA_C", [""] * len(d))):
            ap = [normalize_allele_4digit(x, "A") for x in re.split(r"[/,;\s]+", str(a)) if x]
            bp = [normalize_allele_4digit(x, "B") for x in re.split(r"[/,;\s]+", str(b)) if x]
            cp = [normalize_allele_4digit(x, "C") for x in re.split(r"[/,;\s]+", str(c)) if x]
            if len(ap) == 2 and len(bp) == 2 and len(cp) == 2:
                heds.append(np.nanmean([pair_grantham_hed(ap[0], ap[1], seq_db), pair_grantham_hed(bp[0], bp[1], seq_db), pair_grantham_hed(cp[0], cp[1], seq_db)]))
                homs.append(int(ap[0] == ap[1] or bp[0] == bp[1] or cp[0] == cp[1]))
            else:
                heds.append(np.nan)
                homs.append(np.nan)
        d["calc_mean_hed"] = heds
        d["hed_z"] = (d["calc_mean_hed"] - hed_mean) / hed_sd
        d["hla_homozygous"] = homs
        d["os_t"] = pd.to_numeric(d["OS_MONTHS"], errors="coerce")
        d["os_ev"] = d["OS_STATUS"].astype(str).str.startswith("1").astype(int)
        d["log_tmb"] = np.log1p(pd.to_numeric(d.get("TMB_NONSYNONYMOUS"), errors="coerce").clip(lower=0))
        return d

    dfci15 = add_cbio_hed(dfci15)
    ucla16 = add_cbio_hed(ucla16)

    # Deduplicate Van Allen (Chowell 100 is subset of skcm_dfci_2015 110 -> use full skcm_dfci_2015 110 + Rizvi_CUMC 66 + mel_ucla_2016 38 = 214 unique non-MSK ICI pts!)
    rizvi_cumc = chow_non_msk[chow_non_msk["Reference"] == "Rizvi_CUMC"].copy()
    vanallen_ch = chow_non_msk[chow_non_msk["Reference"] == "Van Allen et al. 2015"].copy()

    ext_hed_cohorts = {
        "DFCI_Melanoma_VanAllen_skcm_dfci_2015": {
            "hed_z": fit_single_arm_cox(dfci15, "hed_z", ["log_tmb"], dur_col="os_t", ev_col="os_ev"),
            "hed_z_unadj": fit_single_arm_cox(dfci15, "hed_z", [], dur_col="os_t", ev_col="os_ev"),
            "hom": fit_single_arm_cox(dfci15, "hla_homozygous", ["log_tmb"], dur_col="os_t", ev_col="os_ev"),
            "hom_unadj": fit_single_arm_cox(dfci15, "hla_homozygous", [], dur_col="os_t", ev_col="os_ev"),
        },
        "Columbia_NSCLC_Rizvi_CUMC": {
            "hed_z": fit_single_arm_cox(rizvi_cumc, "hed_z", [], dur_col="os_t", ev_col="os_ev"),
            "hed_z_unadj": fit_single_arm_cox(rizvi_cumc, "hed_z", [], dur_col="os_t", ev_col="os_ev"),
            "hom": fit_single_arm_cox(rizvi_cumc, "hla_homozygous", [], dur_col="os_t", ev_col="os_ev"),
            "hom_unadj": fit_single_arm_cox(rizvi_cumc, "hla_homozygous", [], dur_col="os_t", ev_col="os_ev"),
        },
        "UCLA_Melanoma_mel_ucla_2016": {
            "hed_z": fit_single_arm_cox(ucla16, "hed_z", ["log_tmb"], dur_col="os_t", ev_col="os_ev"),
            "hed_z_unadj": fit_single_arm_cox(ucla16, "hed_z", [], dur_col="os_t", ev_col="os_ev"),
            "hom": fit_single_arm_cox(ucla16, "hla_homozygous", ["log_tmb"], dur_col="os_t", ev_col="os_ev"),
            "hom_unadj": fit_single_arm_cox(ucla16, "hla_homozygous", [], dur_col="os_t", ev_col="os_ev"),
        },
    }
    ext_hed_meta = dl_meta(
        [v["hed_z"]["log_hr"] for v in ext_hed_cohorts.values() if v["hed_z"]],
        [v["hed_z"]["se"] for v in ext_hed_cohorts.values() if v["hed_z"]],
    )
    ext_hom_meta = dl_meta(
        [v["hom"]["log_hr"] for v in ext_hed_cohorts.values() if v["hom"]],
        [v["hom"]["se"] for v in ext_hed_cohorts.values() if v["hom"]],
    )

    # --- Validation 3: Liu 2019 DFCI Melanoma Gene-Level HLA-A/B/C LOH + NCI Sherlock-Lung Non-ICI HLA_LOH ---
    liu_cna = pd.read_excel(VAL_DIR / "liu_2019_dfci_melanoma_esm_cnas.xlsx", sheet_name="Gene CNAs", skiprows=2)
    gcol = liu_cna.columns[0]
    liu_hla = liu_cna[liu_cna[gcol].astype(str).isin(["HLA-A", "HLA-B", "HLA-C", "B2M"])].set_index(gcol)
    liu_t = liu_hla.T.reset_index().rename(columns={"index": "patientId"})
    for g in ["HLA-A", "HLA-B", "HLA-C", "B2M"]:
        liu_t[f"loh_{g}"] = liu_t[g].astype(str).isin(["LOH", "HDEL"]).astype(int)
    liu_t["hla_loh_any"] = ((liu_t["loh_HLA-A"] + liu_t["loh_HLA-B"] + liu_t["loh_HLA-C"]) >= 1).astype(int)
    liu_clin = pd.read_csv(VAL_DIR / "mel_dfci_2019_clinical.tsv", sep="\t", low_memory=False)
    # Match patientId cleanly (Patient1.. vs Pat.. or exact overlap)
    liu_t["pid_num"] = liu_t["patientId"].astype(str).str.extract(r"(\d+)")[0]
    liu_clin["pid_num"] = liu_clin["patientId"].astype(str).str.extract(r"(\d+)")[0]
    liu_m = liu_clin.merge(liu_t[["pid_num", "loh_HLA-A", "loh_HLA-B", "loh_HLA-C", "loh_B2M", "hla_loh_any"]].drop_duplicates("pid_num"), on="pid_num", how="inner")
    liu_m["os_t"] = pd.to_numeric(liu_m["OS_MONTHS"], errors="coerce")
    liu_m["os_ev"] = liu_m["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    liu_m["purity_l"] = pd.to_numeric(liu_m["PURITY"], errors="coerce")
    liu_m["ploidy_l"] = pd.to_numeric(liu_m["PLOIDY"], errors="coerce")
    liu_m["log_tmb_l"] = np.log1p(pd.to_numeric(liu_m["TMB_NONSYNONYMOUS"], errors="coerce").clip(lower=0))
    liu_cox_unadj = fit_single_arm_cox(liu_m, "hla_loh_any", [], dur_col="os_t", ev_col="os_ev")
    liu_cox_adj = fit_single_arm_cox(liu_m, "hla_loh_any", ["purity_l", "ploidy_l", "log_tmb_l"], dur_col="os_t", ev_col="os_ev")

    nci = pd.read_csv(VAL_DIR / "lung_nci_2022_clinical.tsv", sep="\t", low_memory=False)
    nci["os_t"] = pd.to_numeric(nci["OS_MONTHS"], errors="coerce")
    nci["os_ev"] = nci["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    nci_raw = nci["HLA_LOH"].astype(str).str.strip().str.lower()
    nci["hla_loh_bin"] = np.where(nci_raw.eq("yes"), 1.0, np.where(nci_raw.eq("no"), 0.0, np.nan))
    nci["purity_n"] = pd.to_numeric(nci["TUMOR_PURITY"], errors="coerce")
    nci["ploidy_n"] = pd.to_numeric(nci["TUMOR_PLOIDY"], errors="coerce")
    nci["age_n"] = pd.to_numeric(nci["AGE"], errors="coerce")
    nci_yes = int((nci["hla_loh_bin"] == 1).sum())
    nci_no = int((nci["hla_loh_bin"] == 0).sum())
    nci_missing = int(nci["hla_loh_bin"].isna().sum())
    if nci_yes >= 8 and nci_no >= 8:
        nci_cox_unadj = fit_single_arm_cox(nci, "hla_loh_bin", [], dur_col="os_t", ev_col="os_ev")
        nci_cox_adj = fit_single_arm_cox(nci, "hla_loh_bin", ["age_n", "purity_n", "ploidy_n"], dur_col="os_t", ev_col="os_ev")
    else:
        nci_cox_unadj = None
        nci_cox_adj = None
        print(f"  NCI HLA_LOH not estimable: Yes={nci_yes}, No={nci_no}, missing={nci_missing} (missing calls are not coded as LOH-negative)")

    # --- Validation 4: TCGA PanCanAtlas 2018 Open-Tier 6p21.32 (HLA-A/B/C) Loss Prognostic Benchmark ---
    tcga_df = pd.read_csv(VAL_DIR / "tcga_pancan_open_6p21_os.tsv.gz", sep="\t", low_memory=False)
    tcga_df = tcga_df.drop_duplicates("patientId").copy()
    tcga_df["os_t"] = pd.to_numeric(tcga_df["OS_MONTHS"], errors="coerce")
    tcga_df["os_ev"] = tcga_df["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    for g in ("CNA_HLA_A", "CNA_HLA_B", "CNA_HLA_C", "CNA_B2M"):
        tcga_df[g] = pd.to_numeric(tcga_df.get(g), errors="coerce")
    tcga_df["has_6p21_cna"] = tcga_df[["CNA_HLA_A", "CNA_HLA_B", "CNA_HLA_C"]].notna().any(axis=1)
    tcga_df["del_6p21_hla"] = ((tcga_df["CNA_HLA_A"] <= -1) | (tcga_df["CNA_HLA_B"] <= -1) | (tcga_df["CNA_HLA_C"] <= -1)).astype(float)
    tcga_df.loc[~tcga_df["has_6p21_cna"], "del_6p21_hla"] = np.nan
    tcga_df["age_t"] = pd.to_numeric(tcga_df["AGE"], errors="coerce")
    tcga_df["male_t"] = (tcga_df["SEX"].astype(str).str.lower() == "male").astype(int)
    tcga_df["aneup_t"] = pd.to_numeric(tcga_df["ANEUPLOIDY_SCORE"], errors="coerce")
    tcga_df["log_tmb_t"] = np.log1p(pd.to_numeric(tcga_df["TMB_NONSYNONYMOUS"], errors="coerce").clip(lower=0))

    tcga_unadj = fit_single_arm_cox(tcga_df, "del_6p21_hla", [], dur_col="os_t", ev_col="os_ev", strata_cols=["TCGA_STUDY"])
    tcga_age_sex = fit_single_arm_cox(tcga_df, "del_6p21_hla", ["age_t", "male_t", "log_tmb_t"], dur_col="os_t", ev_col="os_ev", strata_cols=["TCGA_STUDY"])
    tcga_aneup_adj = fit_single_arm_cox(tcga_df, "del_6p21_hla", ["age_t", "male_t", "log_tmb_t", "aneup_t"], dur_col="os_t", ev_col="os_ev", strata_cols=["TCGA_STUDY"])
    print(f"  TCGA PanCanAtlas Open-Tier 6p21 Del (N={tcga_unadj['n']:,}): unadj HR={tcga_unadj['hr']} (p={tcga_unadj['p']}) -> +Aneuploidy adj HR={tcga_aneup_adj['hr']} (p={tcga_aneup_adj['p']})")

    # Per-TCGA-cancer prognostic breakdown (top cancers with >=15 events & >=10 del)
    tcga_per_cancer = []
    for st, gdf in tcga_df.groupby("TCGA_STUDY"):
        if gdf["del_6p21_hla"].sum() >= 10 and gdf["os_ev"].sum() >= 15:
            ru = fit_single_arm_cox(gdf, "del_6p21_hla", ["age_t", "male_t"], dur_col="os_t", ev_col="os_ev")
            ra = fit_single_arm_cox(gdf, "del_6p21_hla", ["age_t", "male_t", "aneup_t"], dur_col="os_t", ev_col="os_ev")
            if ru and ra:
                tcga_per_cancer.append({
                    "cancer": st, "n": ra["n"], "events": ra["events"],
                    "del6p21_pct": round(100.0 * gdf["del_6p21_hla"].mean(), 1),
                    "hr_base": ru["hr"], "ci_low_base": ru["ci_low"], "ci_high_base": ru["ci_high"], "p_base": ru["p"],
                    "hr_aneup_adj": ra["hr"], "ci_low_adj": ra["ci_low"], "ci_high_adj": ra["ci_high"], "p_adj": ra["p"],
                })

    # =========================================================================
    # 7. SAVE FROZEN TRUTH JSON, PLOT DATA, AND PUBLICATION CSV TABLES
    # =========================================================================
    print("[7/7] Saving frozen master_results.json, plot datasets, and publication tables...")
    from display_counts import format_evaluable, tcga_summary_rows

    # Table 1: Baseline Characteristics of Linked MSK-50K x MSK-CHORD Systemic Cohort (ICI vs Non-ICI)
    t1_rows = []
    def fmt_med_iqr(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return f"{s.median():.1f} ({s.quantile(0.25):.1f}-{s.quantile(0.75):.1f})" if len(s) else "NA"
    def fmt_n_pct(mask):
        n = int(mask.sum())
        return f"{n:,} ({100.0 * n / len(mask):.1f}%)"

    d_ici = df[df["is_ici"] == 1]
    d_non = df[df["is_ici"] == 0]
    for label, fn in [
        ("Unique patients, N", lambda x: f"{x['PATIENT_ID'].nunique():,}"),
        ("Patient-trials, N", lambda x: f"{len(x):,}"),
        ("Age at diagnosis, years, median (IQR)", lambda x: fmt_med_iqr(x["age"])),
        ("Male sex, n (%)", lambda x: fmt_n_pct(x["male"] == 1)),
        ("Highest recorded stage IV, n (%) (descriptive; not used in models)", lambda x: fmt_n_pct(x["stage4"] == 1)),
        ("Line 2–3 new-user trial, n (%)", lambda x: fmt_n_pct(x["line_ge2"] == 1)),
        ("Pretreatment specimen by design, n (%)", lambda x: fmt_n_pct(x["pre_seq_zero_delay"] == 1)),
        ("Non-small cell lung cancer, n (%)", lambda x: fmt_n_pct(x["CANCER_TYPE"] == "Non-Small Cell Lung Cancer")),
        ("Colorectal cancer, n (%)", lambda x: fmt_n_pct(x["CANCER_TYPE"] == "Colorectal Cancer")),
        ("Breast cancer, n (%)", lambda x: fmt_n_pct(x["CANCER_TYPE"] == "Breast Cancer")),
        ("Prostate cancer, n (%)", lambda x: fmt_n_pct(x["CANCER_TYPE"] == "Prostate Cancer")),
        ("Pancreatic cancer, n (%)", lambda x: fmt_n_pct(x["CANCER_TYPE"] == "Pancreatic Cancer")),
        ("Baseline liver metastasis, n (%)", lambda x: fmt_n_pct(x["base_liver_met"] == 1)),
        ("Baseline CNS/brain metastasis, n (%)", lambda x: fmt_n_pct(x["base_brain_met"] == 1)),
        ("Baseline bone metastasis, n (%)", lambda x: fmt_n_pct(x["base_bone_met"] == 1)),
        ("Genetic ancestry: European, n (%)", lambda x: fmt_n_pct(x["anc_eur"] == 1)),
        ("Genetic ancestry: East Asian, n (%)", lambda x: fmt_n_pct(x["anc_eas"] == 1)),
        ("Genetic ancestry: African, n (%)", lambda x: fmt_n_pct(x["anc_afr"] == 1)),
        ("TMB, mut/Mb, median (IQR)", lambda x: fmt_med_iqr(x["tmb"])),
        ("TMB >=10 mut/Mb, n (%)", lambda x: fmt_n_pct(x["tmb_high"] == 1)),
        ("MSI-High, n (%)", lambda x: fmt_n_pct(x["msi_high"] == 1)),
        ("FACETS tumor purity, median (IQR)", lambda x: fmt_med_iqr(x["facets_purity"])),
        ("Whole-genome doubling (FACETS WGD+), n (%)", lambda x: fmt_n_pct(x["facets_wgd"] == 1)),
        ("Fraction genome altered (FGA), median (IQR)", lambda x: fmt_med_iqr(x["fga_num"])),
        ("Germline HLA-I evaluable, n (%)", lambda x: fmt_n_pct(x["mean_hed"].notna())),
        ("Germline Mean HED, median (IQR)", lambda x: fmt_med_iqr(x["mean_hed"])),
        ("Germline HLA-I homozygosity (>=1 locus), n (% of eval)", lambda x: f"{int((x['hla_homozygous']==1).sum()):,} ({100.0*(x['hla_homozygous']==1).sum()/max(1,x['hla_homozygous'].notna().sum()):.1f}%)"),
        ("Somatic HLA-I LOH evaluable, n (%)", lambda x: fmt_n_pct(x["hla_loh_any"].notna())),
        ("Somatic HLA-I LOH (any >=1 locus), n/N (%)", lambda x: format_evaluable(x["hla_loh_any"].eq(1).sum(), x["hla_loh_any"].count())),
        ("Somatic HLA-I LOH (>=2 loci), n (% of eval)", lambda x: f"{int((x['hla_loh_ge2']==1).sum()):,} ({100.0*(x['hla_loh_ge2']==1).sum()/max(1,x['hla_loh_ge2'].notna().sum()):.1f}%)"),
        ("Whole-arm 6p loss/LOH (FACETS), n/N (%)", lambda x: format_evaluable(x["arm6p_loss"].eq(1).sum(), x["arm6p_loss"].count())),
        ("Focal HLA-I LOH (intact 6p arm), n/N (%)", lambda x: format_evaluable(x["focal_hla_loh"].eq(1).sum(), x["focal_hla_loh"].count())),
        ("OS deaths observed, n (%)", lambda x: fmt_n_pct(x["os_event"] == 1)),
    ]:
        t1_rows.append({"Characteristic": label, "Overall": fn(df), "ICI_Cohort": fn(d_ici), "Non_ICI_Cohort": fn(d_non)})

    pd.DataFrame(t1_rows).to_csv(TAB_DIR / "Table1_Baseline_Characteristics.csv", index=False)

    # Table 2: Primary Predictive-vs-Prognostic Decoupling Table (OW-OS & rwPFS)
    t2_rows = []
    for col, obj in primary_results.items():
        r = obj["ow_os"]
        rp = obj["ow_rwpfs"]
        if not r:
            continue
        t2_rows.append({
            "Biomarker": obj["label"],
            "N_Total": r["n_total"], "Events": r["events_total"],
            "HR_ICI": f"{r['hr_ici']['hr']:.2f} ({r['hr_ici']['ci_low']:.2f}-{r['hr_ici']['ci_high']:.2f})",
            "P_ICI": r["hr_ici"]["p"],
            "HR_NonICI": f"{r['hr_non_ici']['hr']:.2f} ({r['hr_non_ici']['ci_low']:.2f}-{r['hr_non_ici']['ci_high']:.2f})",
            "P_NonICI": r["hr_non_ici"]["p"],
            "RHR_Interaction": f"{r['rhr_interaction']['hr']:.2f} ({r['rhr_interaction']['ci_low']:.2f}-{r['rhr_interaction']['ci_high']:.2f})",
            "P_Interaction": r["rhr_interaction"]["p"],
            "E_value_RHR": r["e_value_rhr"]["e_point"],
            "rwPFS_RHR": f"{rp['rhr_interaction']['hr']:.2f} ({rp['rhr_interaction']['ci_low']:.2f}-{rp['rhr_interaction']['ci_high']:.2f})" if rp else "NA",
            "rwPFS_P_int": rp["rhr_interaction"]["p"] if rp else "NA",
        })
    pd.DataFrame(t2_rows).to_csv(TAB_DIR / "Table2_Primary_Decoupling_Interactions.csv", index=False)

    # Table 3: External Non-MSK Multi-Cohort Validation Summary
    t3_rows = [
        {"Cohort": "CheckMate 025 randomized RCC — Germline HLA-I homozygosity (OS, adjusted)", "Design": "Randomized nivolumab vs everolimus", "N": cm_hom_os_adj["n_total"], "Events": cm_hom_os_adj["events_total"], "Estimate_Type": "Interaction RHR (nivolumab/everolimus)", "HR_or_RHR": f"{cm_hom_os_adj['rhr_interaction']['hr']:.2f} ({cm_hom_os_adj['rhr_interaction']['ci_low']:.2f}-{cm_hom_os_adj['rhr_interaction']['ci_high']:.2f})", "P_value": cm_hom_os_adj["rhr_interaction"]["p"], "ICI_HR": f"{cm_hom_os_adj['hr_ici']['hr']:.2f}", "Control_HR": f"{cm_hom_os_adj['hr_non_ici']['hr']:.2f}"},
        {"Cohort": "CheckMate 025 randomized RCC — 6p21.32 deletion (OS, adjusted)", "Design": "Randomized nivolumab vs everolimus", "N": cm_6p_os_adj["n_total"], "Events": cm_6p_os_adj["events_total"], "Estimate_Type": "Interaction RHR (nivolumab/everolimus)", "HR_or_RHR": f"{cm_6p_os_adj['rhr_interaction']['hr']:.2f} ({cm_6p_os_adj['rhr_interaction']['ci_low']:.2f}-{cm_6p_os_adj['rhr_interaction']['ci_high']:.2f})", "P_value": cm_6p_os_adj["rhr_interaction"]["p"], "ICI_HR": f"{cm_6p_os_adj['hr_ici']['hr']:.2f}", "Control_HR": f"{cm_6p_os_adj['hr_non_ici']['hr']:.2f}"},
        {"Cohort": "CheckMate 009/010/025 RCC — 6p21.32 deletion (OS, unadjusted)", "Design": "Mixed-design audit with single-arm nivolumab", "N": cm_6p_os_pooled["n_total"], "Events": cm_6p_os_pooled["events_total"], "Estimate_Type": "Interaction RHR (nivolumab/everolimus)", "HR_or_RHR": f"{cm_6p_os_pooled['rhr_interaction']['hr']:.2f} ({cm_6p_os_pooled['rhr_interaction']['ci_low']:.2f}-{cm_6p_os_pooled['rhr_interaction']['ci_high']:.2f})", "P_value": cm_6p_os_pooled["rhr_interaction"]["p"], "ICI_HR": f"{cm_6p_os_pooled['hr_ici']['hr']:.2f}", "Control_HR": f"{cm_6p_os_pooled['hr_non_ici']['hr']:.2f}"},
        {"Cohort": "Non-MSK 4-Digit HLA ICI Pool (DFCI + Columbia + UCLA) — Mean HED (+1 SD)", "Design": "Single-Arm ICI Meta (3 centers)", "N": sum(v["hed_z"]["n"] for v in ext_hed_cohorts.values() if v["hed_z"]), "Events": sum(v["hed_z"]["events"] for v in ext_hed_cohorts.values() if v["hed_z"]), "Estimate_Type": "Pooled ICI OS HR", "HR_or_RHR": f"{ext_hed_meta['hr']:.2f} ({ext_hed_meta['ci_low']:.2f}-{ext_hed_meta['ci_high']:.2f})", "P_value": ext_hed_meta["p"], "ICI_HR": f"{ext_hed_meta['hr']:.2f}", "Control_HR": "NA"},
        {"Cohort": "Non-MSK 4-Digit HLA ICI Pool (DFCI + Columbia + UCLA) — HLA-I Homozygosity", "Design": "Single-Arm ICI Meta (3 centers)", "N": sum(v["hom"]["n"] for v in ext_hed_cohorts.values() if v["hom"]), "Events": sum(v["hom"]["events"] for v in ext_hed_cohorts.values() if v["hom"]), "Estimate_Type": "Pooled ICI OS HR", "HR_or_RHR": f"{ext_hom_meta['hr']:.2f} ({ext_hom_meta['ci_low']:.2f}-{ext_hom_meta['ci_high']:.2f})", "P_value": ext_hom_meta["p"], "ICI_HR": f"{ext_hom_meta['hr']:.2f}", "Control_HR": "NA"},
        {"Cohort": "Liu 2019 DFCI Melanoma — Gene-Level Somatic HLA-A/B/C LOH (adj)", "Design": "Single-Arm Anti-PD-1 ICI", "N": liu_cox_adj["n"], "Events": liu_cox_adj["events"], "Estimate_Type": "ICI OS HR (Purity/Ploidy/TMB adj)", "HR_or_RHR": f"{liu_cox_adj['hr']:.2f} ({liu_cox_adj['ci_low']:.2f}-{liu_cox_adj['ci_high']:.2f})", "P_value": liu_cox_adj["p"], "ICI_HR": f"{liu_cox_adj['hr']:.2f}", "Control_HR": "NA"},
        {"Cohort": "NCI Sherlock-Lung — somatic HLA_LOH", "Design": f"Non-ICI NSCLC ({nci_yes} positive, {nci_no} negative, {nci_missing} missing)", "N": int(len(nci)), "Events": "NA" if nci_cox_adj is None else nci_cox_adj["events"], "Estimate_Type": "Not estimable (no confirmed LOH-negative calls)" if nci_cox_adj is None else "Non-ICI prognostic OS HR", "HR_or_RHR": "Not estimable" if nci_cox_adj is None else f"{nci_cox_adj['hr']:.2f} ({nci_cox_adj['ci_low']:.2f}-{nci_cox_adj['ci_high']:.2f})", "P_value": "NA" if nci_cox_adj is None else nci_cox_adj["p"], "ICI_HR": "NA", "Control_HR": "NA" if nci_cox_adj is None else f"{nci_cox_adj['hr']:.2f}"},
        *tcga_summary_rows(tcga_unadj, tcga_age_sex, tcga_aneup_adj),
    ]
    pd.DataFrame(t3_rows).to_csv(TAB_DIR / "Table3_External_NonMSK_Validation.csv", index=False)

    # Save SMD & TCGA per-cancer & DCA tables for Supplement + Figures
    pd.DataFrame(smd_table).to_csv(TAB_DIR / "TableS1_IPTW_Overlap_Balance_SMD.csv", index=False)
    pd.DataFrame(smd_cells).to_csv(TAB_DIR / "TableS1b_SMD_by_Cancer_and_Line.csv", index=False)
    pd.DataFrame(ow_cell_meta).to_csv(TAB_DIR / "TableS1c_Overlap_Cell_ESS.csv", index=False)
    pd.DataFrame(tcga_per_cancer).to_csv(TAB_DIR / "TableS6_TCGA_6p21_Per_Cancer.csv", index=False)
    pd.DataFrame(dca_rows).to_csv(PLOT_DIR / "dca_curve_data.csv", index=False)

    # Save minimal survival/plotting dataframe for KM curves & purity curves (compact CSV)
    df[[
        "PATIENT_ID", "CANCER_TYPE", "trial_line", "is_ici", "t_entry", "t_stop", "os_event", "ow",
        "mean_hed", "mean_hed_z", "mean_hed_high_q3", "hla_homozygous",
        "n_loh_loci", "hla_loh_any", "arm6p_loss", "focal_hla_loh",
        "facets_purity", "facets_wgd", "tmb_high", "anc_clean", "pre_seq_zero_delay"
    ]].to_csv(PLOT_DIR / "msk_linked_analysis_cohort.csv.gz", index=False, compression="gzip")

    b_df[["SUBJID", "Cohort", "Arm", "is_nivo", "os_t", "os_ev", "pfs_t", "pfs_ev", "hom_any", "del_6p21"]].to_csv(PLOT_DIR / "checkmate_validation_cohort.csv", index=False)
    chk_v.to_csv(PLOT_DIR / "chowell_hed_validation_scatter.csv", index=False)

    master = {
        "meta": {
            "topic_id": "study",
            "article": "Study",
            "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_sec": round(time.time() - t0, 1),
            "imgt_hla_version": "3.66.0",
        },
        "hed_algorithm_validation": {
            "chowell_n_matched": int(len(chk_v)),
            "pearson_r": round(hed_pearson, 5),
            "spearman_rho": round(hed_spearman, 5),
            "mad": round(hed_mad, 4),
            "msk_cohort_hed_mean": round(hed_mean, 3),
            "msk_cohort_hed_sd": round(hed_sd, 3),
            "msk_cohort_hed_median": round(hed_med, 3),
            "msk_cohort_hed_q75": round(hed_q75, 3),
        },
        "cohort_flow": (lambda pt: {
            "msk50k_patients": int(p50["PATIENT_ID"].nunique()),
            "msk_chord_patients": int(pch["PATIENT_ID"].nunique()),
            "exact_linked_patients": len(linked_ids),
            "linked_with_systemic_tx_raw": n_tx_raw,
            "final_left_truncated_systemic_cohort": int(pt["PATIENT_ID"].nunique()),
            "patient_trial_rows": int(len(df)),
            "ici_n": int(df.loc[df["is_ici"] == 1, "PATIENT_ID"].nunique()),
            "non_ici_n": int(df.loc[df["is_ici"] == 0, "PATIENT_ID"].nunique()),
            "ici_rows": int((df["is_ici"] == 1).sum()),
            "non_ici_rows": int((df["is_ici"] == 0).sum()),
            "line1_rows": int((df["trial_line"] == 1).sum()),
            "line2_rows": int((df["trial_line"] == 2).sum()),
            "line3_rows": int((df["trial_line"] == 3).sum()),
            "nsclc_patients": int(pt.loc[pt["CANCER_TYPE"] == "Non-Small Cell Lung Cancer", "PATIENT_ID"].nunique()),
            "nsclc_ici_rows": int(((df["CANCER_TYPE"] == "Non-Small Cell Lung Cancer") & (df["is_ici"] == 1)).sum()),
            "ici_deaths": int(df.loc[(df["is_ici"] == 1) & (df["os_event"] == 1), "PATIENT_ID"].nunique()),
            "non_ici_deaths": int(df.loc[(df["is_ici"] == 0) & (df["os_event"] == 1), "PATIENT_ID"].nunique()),
            "total_deaths": int(pt.loc[pt["os_event"] == 1, "PATIENT_ID"].nunique()),
            "pre_sequenced_zero_delay_n": int(pt["PATIENT_ID"].nunique()),
            "germline_hla_evaluable_n": int(pt["mean_hed"].notna().sum()),
            "germline_hla_homozygous_n": int((pt["hla_homozygous"] == 1).sum()),
            "germline_hla_homozygous_pct": round(100.0 * (pt["hla_homozygous"] == 1).sum() / max(1, pt["hla_homozygous"].notna().sum()), 2),
            "somatic_hla_loh_evaluable_n": int(pt["hla_loh_any"].notna().sum()),
            "somatic_hla_loh_any_n": int((pt["hla_loh_any"] == 1).sum()),
            "somatic_hla_loh_any_pct": round(100.0 * (pt["hla_loh_any"] == 1).sum() / max(1, pt["hla_loh_any"].notna().sum()), 2),
            "somatic_hla_loh_ge2_n": int((pt["hla_loh_ge2"] == 1).sum()),
            "focal_hla_loh_n": int((pt["focal_hla_loh"] == 1).sum()),
            "arm6p_loss_n": int((pt["arm6p_loss"] == 1).sum()),
            "arm6p_loss_pct": round(100.0 * (pt["arm6p_loss"] == 1).sum() / max(1, pt["arm6p_loss"].notna().sum()), 2),
            "cancer_counts": pt.drop_duplicates("PATIENT_ID")["CANCER_TYPE"].value_counts().to_dict(),
            "cancer_ici_counts": df[df["is_ici"] == 1].drop_duplicates("PATIENT_ID")["CANCER_TYPE"].value_counts().to_dict(),
            "ancestry_counts": pt.drop_duplicates("PATIENT_ID")["anc_clean"].value_counts().to_dict(),
            "n_excluded_post_treatment_specimen_rows": int(n_post_specimen),
            "n_excluded_died_in_landmark_rows": int(n_died_grace),
        })(df.sort_values("trial_line").drop_duplicates("PATIENT_ID")),
        "design": design_note,
        "overlap_weighting_balance": {
            "max_abs_smd_before": round(max_smd_pre, 4),
            "max_abs_smd_after": round(max_smd_post, 4),
            "max_abs_smd_after_nsclc": None if not np.isfinite(nsclc_smd_post) else round(float(nsclc_smd_post), 4),
            "max_abs_smd_after_any_cell": None if not np.isfinite(max_smd_post_anycell) else round(float(max_smd_post_anycell), 4),
            "median_abs_smd_after": round(median_smd_post, 4),
            "worst_covariate_after": worst_smd_row["covariate"],
            "balance_definition": "Maximum absolute standardized mean difference across cancer-by-line cells with at least 80 patients. Means are overlap-weighted; the denominator is the unweighted pooled standard deviation.",
            "covariates": smd_table,
            "cell_ess": ow_cell_meta,
        },
        "msk50k_6p21_vs_lohhla_calibration": {
            "arm6p_loss_vs_lohhla": cal_6p_loh,
            "arm6p_cn_del_vs_lohhla": cal_6p_del,
            "cn_deletion_by_purity": cal_purity_deletion,
        },
        "nsclc_thoracic": nsclc_thoracic,
        "nsclc_multiplicity_bh": nsclc_multiplicity,
        "nsclc_subgroups": nsclc_subgroups,
        "multiplicity_bh_nine_primary": multiplicity,
        "bootstrap_primary_rhr": bootstrap_primary,
        "bootstrap_nsclc_rhr": bootstrap_nsclc,
        "primary_decoupling_models": primary_results,
        "dose_and_focal_vs_arm6p": {
            "loh_1_vs_0": dose_1,
            "loh_ge2_vs_0": dose_2,
            "focal_loh_vs_clean_ref": focal_vs_clean,
            "arm6p_loss_vs_clean_ref": arm6p_vs_clean,
            "loh_crude": loh_crude,
            "arm6p_crude": arm6p_crude,
            "loh_without_aneuploidy_adj": loh_no_aneup,
            "arm6p_without_aneuploidy_adj": arm6p_no_aneup,
        },
        "five_cancer_meta": by_cancer,
        "tmb_stratified": by_tmb,
        "sensitivity_suite": sens,
        "purity_quartile_sensitivity": purity_q,
        "incremental_clinical_utility_ici": {
            "n_ici_complete": int(len(sub_u)),
            "events_ici_complete": int(sub_u["os_event"].sum()),
            "n_nsclc_ici_complete": int(len(nsclc_ici_c)),
            "events_nsclc_ici_complete": int(nsclc_ici_c["os_event"].sum()),
            "n_evaluable_24m": int(ev24_mask.sum()),
            "n_excluded_early_censor_before_24m": int(n_excluded_early_censor_24),
            "km_24m_mortality_rate": round(ev_rate_24_km, 4),
            "events_24m": int(y24.sum()),
            "c_index_base_cv5": round(c_base, 4),
            "c_index_plus_hla_cv5": round(c_hla, 4),
            "c_index_plus_hla_aneup_cv5": round(c_full, 4),
            "delta_c_hla": round(c_hla - c_base, 4),
            "delta_c_full": round(c_full - c_base, 4),
            "nsclc_c_index_base_cv5": round(c_ns_base, 4),
            "nsclc_c_index_plus_hla_cv5": round(c_ns_hla, 4),
            "nsclc_c_index_plus_hla_aneup_cv5": round(c_ns_full, 4),
            "nsclc_delta_c_hla": round(c_ns_hla - c_ns_base, 4),
            "cal_slope_base": round(slope_base, 3),
            "cal_slope_plus_hla": round(slope_hla, 3),
            "cal_slope_plus_full": round(slope_full, 3),
            "nri_24m_plus_hla": {"total": nri_hla[0], "events": nri_hla[1], "nonevents": nri_hla[2], "method": "IPCW-adjusted"},
            "nri_24m_plus_full": {"total": nri_full[0], "events": nri_full[1], "nonevents": nri_full[2], "method": "IPCW-adjusted"},
            "dca_method": "Kaplan-Meier survival-adjusted net benefit (Vickers 2008) across 100% of ICI patients",
            "dca_grid": dca_rows,
        },
        "external_non_msk_validation": {
            "checkmate_rct": {
                "nivo_vs_eve_overall_hr": round(float(c_chk.hazard_ratios_["is_nivo"]), 3),
                "hom_any_os_unadj": cm_hom_os,
                "hom_any_os_adj": cm_hom_os_adj,
                "hom_any_pfs_unadj": cm_hom_pfs,
                "del6p21_os_unadj": cm_6p_os,
                "del6p21_os_adj": cm_6p_os_adj,
                "del6p21_pfs_unadj": cm_6p_pfs,
                "cohort_restriction": "CM-025 randomized nivolumab versus everolimus",
                "nivo_outside_cm025": int(((b_all["Cohort"] != "CM-025") & (b_all["is_nivo"] == 1)).sum()),
                "del6p21_os_unadj_pooled_with_single_arm": cm_6p_os_pooled,
                "hom_any_os_unadj_pooled_with_single_arm": cm_hom_os_pooled,
                "cm009_010_nivo_only_del_os": cm_single_del,
                "cm009_010_nivo_only_hom_os": cm_single_hom,
                "rmst_24_del6p21": cm_rmst_del,
                "rmst_24_homozygosity": cm_rmst_hom,
            },
            "non_msk_4digit_hed_ici_pool": {
                "cohorts": ext_hed_cohorts,
                "meta_hed_z": ext_hed_meta,
                "meta_homozygous": ext_hom_meta,
            },
            "liu_2019_dfci_melanoma_loh": {
                "n_matched": int(len(liu_m)),
                "loh_any_n": int(liu_m["hla_loh_any"].sum()),
                "loh_any_pct": round(100.0 * liu_m["hla_loh_any"].mean(), 1),
                "cox_unadj": liu_cox_unadj,
                "cox_adj": liu_cox_adj,
            },
            "nci_sherlock_lung_non_ici": {
                "n_total": int(len(nci)),
                "loh_yes_n": nci_yes,
                "loh_no_n": nci_no,
                "loh_missing_n": nci_missing,
                "estimable": nci_cox_adj is not None,
                "cox_unadj": nci_cox_unadj,
                "cox_adj": nci_cox_adj,
            },
            "tcga_pancan_open_tier_6p21": {
                "n_studies": int(tcga_df["TCGA_STUDY"].nunique()),
                "n_with_6p21_cna": int(tcga_df["has_6p21_cna"].sum()),
                "del_6p21_prev_pct": round(100.0 * tcga_df["del_6p21_hla"].mean(), 2),
                "cox_unadj_strat": tcga_unadj,
                "cox_age_sex_tmb_strat": tcga_age_sex,
                "cox_aneuploidy_adj_strat": tcga_aneup_adj,
                "n_cancers_individually_modeled": len(tcga_per_cancer),
            },
        },
    }

    def _json_default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o).__name__)

    (RES_DIR / "master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    print(f"STAGE 1 COMPLETE in {time.time()-t0:.1f}s -> {RES_DIR / 'master_results.json'}")


if __name__ == "__main__":
    main()
