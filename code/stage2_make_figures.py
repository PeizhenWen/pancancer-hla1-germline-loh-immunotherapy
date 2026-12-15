#!/usr/bin/env python3
"""
Stage 2 Publication-Grade Native 170 mm Vector Figure Suite — Study
Museum-grade multi-panel clinical figures:
  - 100% TrueType Times New Roman (0 Type 3, 0 gridlines via tnr_nogrid_mpl)
  - True logarithmic ratio axes with clean plain-decimal ticks on every HR/RHR forest plot
  - Exact 170 mm vector PDFs. JTO embeds the utility figure as Supplementary Figure S3.
  - 300-DPI PNG previews for mandatory visual QA
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from display_counts import tcga_counts

ARTICLE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
PLOT_DIR = RES_DIR / "plot_data"
TAB_DIR = ARTICLE_DIR / "_WORK" / "05_tables"
FIG_DIR = ARTICLE_DIR / "_WORK" / "04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG_DIR = ARTICLE_DIR / "SUBMISSION" / "figures_universal" / "Figure"
JTO_FIG_DIR = ARTICLE_DIR / "SUBMISSION" / "figures_reach" / "Figure"

for d in (FIG_DIR, PREV_DIR, SUB_FIG_DIR, JTO_FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
})

W_MM = 170.0
MM_TO_IN = 1.0 / 25.4
W_IN = W_MM * MM_TO_IN

C_NAVY = "#1B365D"
C_CRIM = "#B83A2D"
C_TEAL = "#00798C"
C_AMBER = "#C97B23"
C_SLATE = "#5C6B73"
C_PURPLE = "#6A4C7C"
C_LIGHT = "#EDF2F7"
C_BAND = "#F3F5F8"


SELECTED = set()


def save_fig(fig, stem, is_main=True):
    if SELECTED and stem not in SELECTED:
        plt.close(fig)
        return
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png_path, format="png", dpi=300)
    shutil.copy2(png_path, FIG_DIR / png_path.name)
    if is_main:
        shutil.copy2(pdf_path, SUB_FIG_DIR / f"{stem}.pdf")
        if stem == "Figure_5":
            (JTO_FIG_DIR / pdf_path.name).unlink(missing_ok=True)
        else:
            shutil.copy2(pdf_path, JTO_FIG_DIR / pdf_path.name)
    plt.close(fig)
    print(f"  Saved {stem}.pdf & 300-DPI PNG preview")


def fmt_p_lbl(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "P = NA"
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}"


def set_log_ticks(ax, xlim, ticks):
    ax.set_xscale("log")
    ax.set_xlim(xlim)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" if t == int(t) else f"{t:.2f}".rstrip("0") for t in ticks]))
    ax.grid(False)


def plot_ci_point(ax, y, hr, lo, hi, xlim, color, marker="o", s=24, lw=1.35, label=None, z=3):
    if not np.isfinite(hr):
        return
    x0, x1 = xlim
    if not x0 < lo <= hr <= hi < x1:
        raise ValueError(f"CI {lo}–{hi} for {hr} does not fit axis {xlim}")
    ax.plot([lo, hi], [y, y], color=color, lw=lw, zorder=z - 1)
    ax.scatter([hr], [y], color=color, s=s, marker=marker, zorder=z,
               edgecolors="white", linewidths=0.45, label=label)


def draw_log_forest(ax, labels, hrs, lows, highs, colors, pvals=None, extra_right=None,
                    xlim=(0.50, 1.85), ticks=(0.5, 0.75, 1.0, 1.5, 1.8),
                    xlabel="Hazard Ratio (95% CI)", title="", neutral_band=True,
                    right_text=True, x_txt_mult=1.06, y_fontsize=6.7, right_fontsize=6.3):
    y_pos = np.arange(len(labels))[::-1]
    if neutral_band:
        ax.axvspan(0.90, 1.10, color=C_BAND, zorder=0)
    ax.axvline(1.0, color="#222222", linestyle="--", linewidth=0.8, zorder=1)
    for y, hr, lo, hi, col in zip(y_pos, hrs, lows, highs, colors):
        plot_ci_point(ax, y, hr, lo, hi, xlim, col, marker="o", s=26, lw=1.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=y_fontsize)
    set_log_ticks(ax, xlim, ticks)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=8)
    if right_text:
        x_txt = xlim[1] * x_txt_mult
        for idx, (y, hr, lo, hi) in enumerate(zip(y_pos, hrs, lows, highs)):
            if not np.isfinite(hr):
                ax.text(x_txt, y, "Not estimable", va="center", ha="left", fontsize=right_fontsize, color="#555555", clip_on=False)
                continue
            pv = pvals[idx] if pvals is not None else None
            s = f"{hr:.2f} ({lo:.2f}–{hi:.2f})"
            if pv is not None:
                s += f"  {fmt_p_lbl(pv)}"
            if extra_right is not None and extra_right[idx]:
                s += f"  {extra_right[idx]}"
            ax.text(x_txt, y, s, va="center", ha="left", fontsize=right_fontsize, color="#111111", clip_on=False)


def main():
    m = json.loads((RES_DIR / "master_results.json").read_text(encoding="utf-8"))
    df_msk = pd.read_csv(PLOT_DIR / "msk_linked_analysis_cohort.csv.gz")
    df_chow = pd.read_csv(PLOT_DIR / "chowell_hed_validation_scatter.csv")
    df_dca = pd.read_csv(PLOT_DIR / "dca_curve_data.csv")
    df_smd = pd.read_csv(TAB_DIR / "TableS1_IPTW_Overlap_Balance_SMD.csv")
    df_tcga = pd.read_csv(TAB_DIR / "TableS6_TCGA_6p21_Per_Cancer.csv")

    cf = m["cohort_flow"]
    hv = m["hed_algorithm_validation"]
    cal = m["msk50k_6p21_vs_lohhla_calibration"]
    prim = m["primary_decoupling_models"]
    dose = m["dose_and_focal_vs_arm6p"]
    nsclc = m["nsclc_thoracic"]
    meta5 = m["five_cancer_meta"]
    tmb_s = m["tmb_stratified"]
    sens = m["sensitivity_suite"]
    pur_q = m["purity_quartile_sensitivity"]
    util = m["incremental_clinical_utility_ici"]
    ext = m["external_non_msk_validation"]
    q_by = {r["biomarker"]: r["q_bh"] for r in m["multiplicity_bh_nine_primary"]}

    # =========================================================================
    # FIGURE 1: Cohort Linkage, HED Fidelity, HLA-I Landscape & 6p Calibration
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 138 * MM_TO_IN))
    plt.subplots_adjust(left=0.20, right=0.97, top=0.92, bottom=0.09, wspace=0.40, hspace=0.48)

    # Panel A: Discovery Linkage & External Validation Scale
    ax = axes[0, 0]
    p_labels = [
        "MSK-IMPACT 50K\n(HLA-I & FACETS)",
        "MSK-CHORD 2024\n(Treatment Timelines)",
        "Exact 1:1 Linked\nPatients",
        "Pretreatment ICI-Naive\nTarget-Trial Cohort",
        "ICI-Containing Arm\n(PD-1/PD-L1/CTLA-4)",
        "Non-ICI Antineoplastic\nComparator Arm",
        "TCGA Open-Tier\n6p21 Benchmark",
    ]
    p_vals = [
        cf["msk50k_patients"], cf["msk_chord_patients"], cf["exact_linked_patients"],
        cf["final_left_truncated_systemic_cohort"], cf["ici_n"], cf["non_ici_n"],
        ext["tcga_pancan_open_tier_6p21"]["n_with_6p21_cna"],
    ]
    p_cols = [C_SLATE, C_SLATE, C_NAVY, C_NAVY, C_CRIM, C_TEAL, C_AMBER]
    yp = np.arange(len(p_labels))[::-1]
    bars = ax.barh(yp, [v / 1000.0 for v in p_vals], color=p_cols, height=0.62, edgecolor="white", linewidth=0.5)
    ax.set_yticks(yp)
    ax.set_yticklabels(p_labels, fontsize=6.4)
    ax.set_xlabel("Unique Patients (thousands)")
    ax.set_title("A  Discovery Linkage & Validation Scale", loc="left", pad=8)
    ax.set_xlim(0, max(p_vals) / 1000.0 * 1.28)
    for b, v in zip(bars, p_vals):
        ax.text(b.get_width() + 0.9, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", ha="left", fontsize=6.4, fontweight="bold", color="#111111")

    # Panel B: Grantham HED Fidelity vs Chowell 2019
    ax = axes[0, 1]
    ax.scatter(df_chow["pub_mean_hed"], df_chow["calc_mean_hed"], s=14, alpha=0.68, color=C_TEAL, edgecolors="white", linewidths=0.3)
    lim_lo, lim_hi = 0.0, max(df_chow["pub_mean_hed"].max(), df_chow["calc_mean_hed"].max()) * 1.06
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], linestyle="--", color=C_CRIM, linewidth=1.0)
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("Published Mean HED (Chowell et al., 2019)")
    ax.set_ylabel("Computed Mean HED\n(IPD-IMGT/HLA 3.66.0)")
    ax.set_title("B  Grantham HED Algorithm Fidelity", loc="left", pad=8)
    ax.text(0.05, 0.94,
            f"N = {hv['chowell_n_matched']} patients\nPearson r = {hv['pearson_r']:.4f}\nSpearman ρ = {hv['spearman_rho']:.4f}\nMAD = {hv['mad']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=C_LIGHT, edgecolor="#94A3B8", linewidth=0.6))

    # Panel C: Unique-Patient HLA-I Landscape Across 5 Solid Tumors
    ax = axes[1, 0]
    short_ct = {"Non-Small Cell Lung Cancer": "NSCLC", "Colorectal Cancer": "CRC", "Breast Cancer": "Breast", "Prostate Cancer": "Prostate", "Pancreatic Cancer": "Pancreas"}
    cts = list(short_ct.keys())
    land = df_msk.sort_values("trial_line").drop_duplicates("PATIENT_ID") if "trial_line" in df_msk.columns else df_msk.drop_duplicates("PATIENT_ID")
    x = np.arange(len(cts))
    w = 0.26
    prev_hom = [100.0 * land.loc[land["CANCER_TYPE"] == ct, "hla_homozygous"].mean() for ct in cts]
    prev_loh = [100.0 * land.loc[land["CANCER_TYPE"] == ct, "hla_loh_any"].mean() for ct in cts]
    prev_6p = [100.0 * land.loc[land["CANCER_TYPE"] == ct, "arm6p_loss"].mean() for ct in cts]
    n_cts = [int((land["CANCER_TYPE"] == ct).sum()) for ct in cts]
    ax.bar(x - w, prev_hom, width=w, color=C_NAVY, label="Germline HLA-I homozygosity")
    ax.bar(x, prev_loh, width=w, color=C_CRIM, label="Somatic HLA-I LOH (any locus)")
    ax.bar(x + w, prev_6p, width=w, color=C_AMBER, label="Whole-arm 6p loss/LOH")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{short_ct[c]}\n(n={n:,})" for c, n in zip(cts, n_cts)], fontsize=6.1)
    ax.set_ylabel("Prevalence (% of Evaluable Patients)")
    ax.set_ylim(0, max(prev_loh + prev_hom + prev_6p) * 1.48)
    ax.set_title("C  HLA-I Landscape Across Five Solid Tumors", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", ncol=1, fontsize=6.1)

    # Panel D: MSK-50K Internal Calibration (6p Events vs LOHHLA)
    ax = axes[1, 1]
    metrics = ["Sens.", "Spec.", "PPV", "NPV", "Cohen's κ"]
    v_loh = [cal["arm6p_loss_vs_lohhla"][k] for k in ("sensitivity", "specificity", "ppv", "npv", "cohen_kappa")]
    v_del = [cal["arm6p_cn_del_vs_lohhla"][k] for k in ("sensitivity", "specificity", "ppv", "npv", "cohen_kappa")]
    xm = np.arange(len(metrics))
    wm = 0.33
    gap = 0.195
    b1 = ax.bar(xm - gap, v_loh, width=wm, color=C_TEAL, label="6p arm LOH (incl. CN-LOH)")
    b2 = ax.bar(xm + gap, v_del, width=wm, color=C_SLATE, label="6p copy-number deletion only")
    ax.set_xticks(xm)
    ax.set_xticklabels(metrics, fontsize=6.6)
    ax.set_ylabel("Concordance Metric (0–1)")
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(f"D  6p Events vs LOHHLA (N = {cal['arm6p_loss_vs_lohhla']['n']:,})", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.1)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2 - 0.02, b.get_height() + 0.025, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=5.6, color=C_TEAL, fontweight="bold")
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2 + 0.02, b.get_height() + 0.025, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=5.6, color=C_SLATE)

    save_fig(fig, "Figure_1", is_main=True)

    # =========================================================================
    # FIGURE 2: Primary Pan-Cancer Decoupling (A & B) + Prespecified NSCLC &
    #           Confounding Decomposition (C) — ALL LOG SCALE, CLEAN MARGINS
    # =========================================================================
    fig = plt.figure(figsize=(W_IN, 184 * MM_TO_IN))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.28], width_ratios=[1.02, 1.0],
                          left=0.29, right=0.72, top=0.92, bottom=0.06, wspace=0.22, hspace=0.44)

    # Panel A: Within-Arm OS HR (Pan-Cancer)
    axA = fig.add_subplot(gs[0, 0])
    bio_order = [
        ("mean_hed_z", "Mean HED (+1 SD)"),
        ("mean_hed_high_q3", "Mean HED High (≥Q3)"),
        ("hla_homozygous", "HLA-I Homozygosity"),
        ("hla_loh_any", "Somatic HLA-I LOH (Any)"),
        ("hla_loh_ge2", "Somatic HLA-I LOH (≥2 Loci)"),
        ("focal_hla_loh", "Focal HLA-I LOH (Intact 6p)"),
        ("arm6p_loss", "Whole-Arm 6p Loss/LOH"),
    ]
    yp = np.arange(len(bio_order))[::-1]
    xlim_ab = (0.55, 1.65)
    ticks_ab = (0.6, 0.8, 1.0, 1.25, 1.6)
    axA.axvspan(0.90, 1.10, color=C_BAND, zorder=0)
    axA.axvline(1.0, color="#222222", linestyle="--", linewidth=0.8)
    for idx, (bk, lbl) in enumerate(bio_order):
        r = prim[bk]["ow_os"]
        y = yp[idx]
        plot_ci_point(axA, y + 0.16, r["hr_ici"]["hr"], r["hr_ici"]["ci_low"], r["hr_ici"]["ci_high"],
                      xlim_ab, C_CRIM, marker="o", s=24, lw=1.35, label="ICI Arm" if idx == 0 else None)
        plot_ci_point(axA, y - 0.16, r["hr_non_ici"]["hr"], r["hr_non_ici"]["ci_low"], r["hr_non_ici"]["ci_high"],
                      xlim_ab, C_NAVY, marker="s", s=22, lw=1.35, label="Non-ICI Arm" if idx == 0 else None)
    axA.set_yticks(yp)
    axA.set_yticklabels([x[1] for x in bio_order], fontsize=6.6)
    axA.set_ylim(-0.6, len(bio_order) - 0.4)
    set_log_ticks(axA, xlim_ab, ticks_ab)
    axA.set_xlabel("Overlap-Weighted OS HR (95% CI)")
    axA.set_title("A  Within-Arm OS HR", loc="left", pad=16)
    axA.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, fontsize=6.4)

    # Panel B: Pan-Cancer Predictive Decoupling RHR
    axB = fig.add_subplot(gs[0, 1])
    rhrs = [prim[bk]["ow_os"]["rhr_interaction"]["hr"] for bk, _ in bio_order]
    rlo = [prim[bk]["ow_os"]["rhr_interaction"]["ci_low"] for bk, _ in bio_order]
    rhi = [prim[bk]["ow_os"]["rhr_interaction"]["ci_high"] for bk, _ in bio_order]
    rpv = [prim[bk]["ow_os"]["rhr_interaction"]["p"] for bk, _ in bio_order]
    rq_txt = [f"(q={q_by[bk]:.2f})" for bk, _ in bio_order]
    rcols = [C_TEAL if q_by[bk] < 0.05 else C_SLATE for bk, _ in bio_order]
    draw_log_forest(
        axB, [""] * len(bio_order), rhrs, rlo, rhi, rcols, rpv, extra_right=rq_txt,
        xlim=xlim_ab, ticks=ticks_ab,
        xlabel="RHR (ICI HR / non-ICI HR)",
        title="B  Predictive Interaction RHR", x_txt_mult=1.06, right_fontsize=6.1
    )
    axB.set_yticklabels([])
    axB.set_title("B  Predictive Interaction RHR", loc="left", pad=16)

    # Panel C: Prespecified NSCLC Thoracic Decoupling + Pan-Cancer Confounding Decomposition
    axC = fig.add_subplot(gs[1, :])
    step_specs = [
        ("NSCLC: Mean HED (+1 SD)", nsclc.get("mean_hed_z")),
        ("NSCLC: HLA-I Homozygosity", nsclc.get("hla_homozygous")),
        ("NSCLC: Somatic HLA-I LOH (Any)", nsclc.get("hla_loh_any")),
        ("NSCLC: Whole-Arm 6p Loss/LOH", nsclc.get("arm6p_loss")),
        ("Pan-Cancer LOH: Crude Unadjusted", dose.get("loh_crude")),
        ("Pan-Cancer LOH: +Clin/TMB/MSI", dose.get("loh_without_aneuploidy_adj")),
        ("Pan-Cancer LOH: +WGD/FGA (OW)", prim["hla_loh_any"]["ow_os"]),
        ("Pan-Cancer LOH: High Purity (≥0.30)", sens["hla_loh_any"].get("high_purity_ge030")),
        ("Pan-Cancer 6p Loss: +WGD/FGA (OW)", prim["arm6p_loss"]["ow_os"]),
    ]
    s_yp = np.arange(len(step_specs))[::-1]
    xlim_c = (0.60, 1.65)
    ticks_c = (0.6, 0.8, 1.0, 1.25, 1.6)
    axC.axvspan(0.90, 1.10, color=C_BAND, zorder=0)
    axC.axvline(1.0, color="#222222", linestyle="--", lw=0.8)
    axC.axhline(len(step_specs) - 4.5, color="#AAAAAA", linestyle="-", lw=0.65)
    for i, (lbl, obj) in enumerate(step_specs):
        y = s_yp[i]
        if not obj or not obj.get("rhr_interaction"):
            axC.text(xlim_c[1] * 1.05, y, "Not estimable", va="center", ha="left", fontsize=6.0, clip_on=False)
            continue
        for shift, key, col, mk in [(0.22, "hr_ici", C_CRIM, "o"), (0.0, "hr_non_ici", C_NAVY, "s"), (-0.22, "rhr_interaction", C_TEAL, "D")]:
            v = obj[key]
            plot_ci_point(axC, y + shift, v["hr"], v["ci_low"], v["ci_high"], xlim_c, col, marker=mk, s=19, lw=1.15,
                          label={"hr_ici": "ICI Arm HR", "hr_non_ici": "Non-ICI Arm HR", "rhr_interaction": "Interaction RHR"}[key] if i == 0 else None)
        rv = obj["rhr_interaction"]
        axC.text(xlim_c[1] * 1.05, y,
                 f"ICI {obj['hr_ici']['hr']:.2f} | Non {obj['hr_non_ici']['hr']:.2f} | RHR {rv['hr']:.2f} ({fmt_p_lbl(rv['p'])})",
                 va="center", ha="left", fontsize=6.0, color="#111111", clip_on=False)
    axC.set_yticks(s_yp)
    axC.set_yticklabels([x[0] for x in step_specs], fontsize=6.4)
    axC.set_ylim(-0.6, len(step_specs) - 0.4)
    set_log_ticks(axC, xlim_c, ticks_c)
    axC.set_xlabel("Hazard Ratio / Interaction RHR (95% CI)")
    axC.set_title("C  Prespecified NSCLC Decoupling & Pan-Cancer Confounding Decomposition", loc="left", pad=16)
    axC.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=3, fontsize=6.4)

    save_fig(fig, "Figure_2", is_main=True)

    # =========================================================================
    # FIGURE 3: Cross-Tumor Consistency, TMB Stratification & Sensitivity Suite
    #           (ALL LOG SCALE + EXPLICIT DUAL DENOMINATORS IN PANEL A)
    # =========================================================================
    fig, (axA, axB, axC) = plt.subplots(3, 1, figsize=(W_IN, 224 * MM_TO_IN), gridspec_kw={"height_ratios": [1.0, 0.85, 1.75]})
    plt.subplots_adjust(left=0.28, right=0.63, top=0.94, bottom=0.055, hspace=0.46)

    # Panel A: 5-Cancer Stratified RHR + Random-Effects Pool (with explicit dual HED & LOH ICI n!)
    cts_m = ["Non-Small Cell Lung Cancer", "Colorectal Cancer", "Breast Cancer", "Prostate Cancer", "Pancreatic Cancer"]
    short_names = {"Non-Small Cell Lung Cancer": "NSCLC", "Colorectal Cancer": "Colorectal", "Breast Cancer": "Breast", "Prostate Cancer": "Prostate", "Pancreatic Cancer": "Pancreatic"}
    y_lbls_a = [short_names[ct] for ct in cts_m] + ["Random-Effects Pool\n(Estimable Cancers)"]
    ya = np.arange(len(y_lbls_a))[::-1]
    xlim_a = (0.08, 10.0)
    ticks_a = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)
    axA.axvspan(0.90, 1.10, color=C_BAND, zorder=0)
    axA.axvline(1.0, color="#222222", linestyle="--", lw=0.8)
    for i, ct in enumerate(cts_m):
        y = ya[i]
        rh_node = meta5["mean_hed_z"]["per_cancer"].get(ct)
        rl_node = meta5["hla_loh_any"]["per_cancer"].get(ct)
        if not rh_node and not rl_node:
            axA.text(xlim_a[1] * 1.06, y, "Not estimable (insufficient ICI cell size)", va="center", ha="left", fontsize=6.0, color="#555555", clip_on=False)
            continue
        lines_txt = []
        if rh_node and rh_node.get("rhr_interaction"):
            rh = rh_node["rhr_interaction"]
            plot_ci_point(axA, y + 0.16, rh["hr"], rh["ci_low"], rh["ci_high"], xlim_a, C_NAVY, marker="o", s=22, lw=1.3,
                          label="Germline Mean HED (+1 SD)" if i == 0 else None)
            lines_txt.append(f"HED (ICI n={rh_node['n_ici']:,})  {rh['hr']:.2f} ({rh['ci_low']:.2f}–{rh['ci_high']:.2f})  {fmt_p_lbl(rh['p'])}")
        else:
            lines_txt.append("HED: Not estimable")
        if rl_node and rl_node.get("rhr_interaction"):
            rl = rl_node["rhr_interaction"]
            plot_ci_point(axA, y - 0.16, rl["hr"], rl["ci_low"], rl["ci_high"], xlim_a, C_CRIM, marker="s", s=21, lw=1.3,
                          label="Somatic HLA-I LOH (Any)" if i == 0 else None)
            low = f"{rl['ci_low']:.3f}" if rl['ci_low'] < 0.1 else f"{rl['ci_low']:.2f}"
            lines_txt.append(f"LOH (ICI n={rl_node['n_ici']:,})  {rl['hr']:.2f} ({low}–{rl['ci_high']:.2f})  {fmt_p_lbl(rl['p'])}")
        else:
            lines_txt.append("LOH: Not estimable")
        axA.text(xlim_a[1] * 1.06, y, "\n".join(lines_txt), va="center", ha="left", fontsize=6.0, color="#111111", clip_on=False)

    mh, ml = meta5["mean_hed_z"]["meta_rhr"], meta5["hla_loh_any"]["meta_rhr"]
    axA.axhline(0.5, color="#AAAAAA", lw=0.65)
    plot_ci_point(axA, 0.16, mh["hr"], mh["ci_low"], mh["ci_high"], xlim_a, C_NAVY, marker="D", s=32, lw=1.8)
    plot_ci_point(axA, -0.16, ml["hr"], ml["ci_low"], ml["ci_high"], xlim_a, C_CRIM, marker="D", s=32, lw=1.8)
    axA.text(xlim_a[1] * 1.06, 0.0,
             f"HED {mh['hr']:.2f} ({mh['ci_low']:.2f}–{mh['ci_high']:.2f}; k={int(mh['k'])}, I²={mh['i2_pct']:.0f}%)\n"
             f"LOH {ml['hr']:.2f} ({ml['ci_low']:.2f}–{ml['ci_high']:.2f}; k={int(ml['k'])}, I²={ml['i2_pct']:.0f}%)",
             va="center", ha="left", fontsize=6.0, fontweight="bold", color="#111111", clip_on=False)
    axA.set_yticks(ya)
    axA.set_yticklabels(y_lbls_a, fontsize=6.5)
    axA.set_ylim(-0.6, len(y_lbls_a) - 0.4)
    set_log_ticks(axA, xlim_a, ticks_a)
    axA.set_xlabel("Interaction RHR (95% CI)")
    axA.set_title("A  Cancer-Specific Interaction Ratios & Random-Effects Pool", loc="left", pad=16)
    axA.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, fontsize=6.4)

    # Panel B: TMB-Stratified Decoupling
    tmb_specs = [
        ("Mean HED (+1 SD), TMB <10", "mean_hed_z", "tmb_lt10", C_NAVY),
        ("Mean HED (+1 SD), TMB ≥10", "mean_hed_z", "tmb_ge10", C_TEAL),
        ("HLA-I Homozygosity, TMB <10", "hla_homozygous", "tmb_lt10", C_NAVY),
        ("HLA-I Homozygosity, TMB ≥10", "hla_homozygous", "tmb_ge10", C_CRIM),
        ("Somatic HLA-I LOH, TMB <10", "hla_loh_any", "tmb_lt10", C_NAVY),
        ("Somatic HLA-I LOH, TMB ≥10", "hla_loh_any", "tmb_ge10", C_AMBER),
    ]
    tmb_items = []
    for lbl, bio, key, col in tmb_specs:
        node = (tmb_s.get(bio) or {}).get(key)
        if node and node.get("rhr_interaction"):
            tmb_items.append((f"{lbl} (ICI n={node['n_ici']:,})", node["rhr_interaction"], col))
    draw_log_forest(
        axB, [x[0] for x in tmb_items],
        [x[1]["hr"] for x in tmb_items], [x[1]["ci_low"] for x in tmb_items], [x[1]["ci_high"] for x in tmb_items],
        [x[2] for x in tmb_items], [x[1]["p"] for x in tmb_items],
        xlim=(0.50, 2.00), ticks=(0.5, 0.75, 1.0, 1.5, 2.0),
        xlabel="Interaction RHR (95% CI)", title="B  TMB-Stratified Decoupling (<10 vs ≥10 mut/Mb)",
        x_txt_mult=1.06, y_fontsize=6.4, right_fontsize=6.1
    )

    # Panel C: Multi-Specification Sensitivity Suite (include all estimable specifications cleanly!)
    all_sens_rows = [
        ("Line 1 only", "line1_only"),
        ("Line 2 only", "line2_only"),
        ("Line 3 only", "line3_only"),
        ("High tumor purity (≥0.30)", "high_purity_ge030"),
        ("MSS only (MSI-H excluded)", "mss_only_excl_msih"),
        ("Monotherapy ICI vs non-ICI", "mono_ici_vs_non_ici"),
        ("Combination ICI vs non-ICI", "combo_ici_vs_non_ici"),
        ("European genetic ancestry", "ancestry_eur"),
        ("East Asian genetic ancestry", "ancestry_eas"),
        ("African genetic ancestry", "ancestry_afr"),
        ("Line 1, IPCW for ICI crossover", "ipcw_crossover_line1"),
        ("Legacy asymmetric index (audit)", "legacy_asymmetric_index"),
    ]
    yc = np.arange(len(all_sens_rows))[::-1]
    xlim_sc = (0.45, 2.20)
    ticks_sc = (0.5, 0.75, 1.0, 1.5, 2.0)
    axC.axvspan(0.90, 1.10, color=C_BAND, zorder=0)
    axC.axvline(1.0, color="#222222", linestyle="--", lw=0.8)
    for i, (lbl, key) in enumerate(all_sens_rows):
        y = yc[i]
        rh_node = (sens.get("mean_hed_z") or {}).get(key)
        rl_node = (sens.get("hla_loh_any") or {}).get(key)
        parts = []
        if rh_node and rh_node.get("rhr_interaction"):
            rh = rh_node["rhr_interaction"]
            plot_ci_point(axC, y + 0.16, rh["hr"], rh["ci_low"], rh["ci_high"], xlim_sc, C_NAVY, marker="o", s=20, lw=1.25,
                          label="Germline Mean HED (+1 SD)" if i == 0 else None)
            parts.append(f"HED {rh['hr']:.2f} ({fmt_p_lbl(rh['p'])})")
        else:
            parts.append("HED NE")
        if rl_node and rl_node.get("rhr_interaction"):
            rl = rl_node["rhr_interaction"]
            plot_ci_point(axC, y - 0.16, rl["hr"], rl["ci_low"], rl["ci_high"], xlim_sc, C_CRIM, marker="s", s=19, lw=1.25,
                          label="Somatic HLA-I LOH (Any)" if i == 0 else None)
            parts.append(f"LOH {rl['hr']:.2f} ({fmt_p_lbl(rl['p'])})")
        else:
            parts.append("LOH NE")
        axC.text(xlim_sc[1] * 1.06, y, " | ".join(parts), va="center", ha="left", fontsize=6.0,
                 color="#111111" if ("NE" not in " | ".join(parts)) else "#444444", clip_on=False)
    axC.set_yticks(yc)
    axC.set_yticklabels([x[0] for x in all_sens_rows], fontsize=6.3)
    axC.set_ylim(-0.6, len(all_sens_rows) - 0.4)
    set_log_ticks(axC, xlim_sc, ticks_sc)
    axC.set_xlabel("Interaction RHR (ICI HR / non-ICI HR, 95% CI)")
    axC.set_title("C  Multi-Specification Sensitivity & Bias Audit", loc="left", pad=16)
    axC.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, fontsize=6.4)

    save_fig(fig, "Figure_3", is_main=True)

    # =========================================================================
    # FIGURE 4: Independent Non-MSK External Validation & TCGA Prognostic
    #           Benchmark (ALL LOG SCALE, CLEAN TITLES & ANNOTATIONS)
    # =========================================================================
    fig, (axA, axB, axC) = plt.subplots(3, 1, figsize=(W_IN, 228 * MM_TO_IN), gridspec_kw={"height_ratios": [1.05, 0.95, 1.95]})
    plt.subplots_adjust(left=0.33, right=0.66, top=0.951, bottom=0.055, hspace=0.56)

    cm = ext["checkmate_rct"]
    def _cm_row(label, node, color):
        if not node or not node.get("rhr_interaction"):
            return None
        n = node.get("n_total")
        return (f"{label} (N={n:,})" if n else label, node["rhr_interaction"], color)

    cm_items = [row for row in (
        _cm_row("HLA-I homozygosity, OS unadjusted", cm.get("hom_any_os_unadj"), C_NAVY),
        _cm_row("HLA-I homozygosity, OS adjusted", cm.get("hom_any_os_adj"), C_TEAL),
        _cm_row("HLA-I homozygosity, PFS unadjusted", cm.get("hom_any_pfs_unadj"), C_SLATE),
        _cm_row("6p21.32 deletion, OS unadjusted", cm.get("del6p21_os_unadj"), C_CRIM),
        _cm_row("6p21.32 deletion, OS adjusted", cm.get("del6p21_os_adj"), C_AMBER),
        _cm_row("6p21.32 deletion, PFS unadjusted", cm.get("del6p21_pfs_unadj"), C_PURPLE),
        _cm_row("Audit: Pooled w/ CM-009/010 (non-RCT)", cm.get("del6p21_os_unadj_pooled_with_single_arm"), "#777777"),
    ) if row]
    draw_log_forest(
        axA, [x[0] for x in cm_items],
        [x[1]["hr"] for x in cm_items], [x[1]["ci_low"] for x in cm_items], [x[1]["ci_high"] for x in cm_items],
        [x[2] for x in cm_items], [x[1]["p"] for x in cm_items],
        xlim=(0.30, 2.20), ticks=(0.35, 0.5, 1.0, 1.5, 2.0),
        xlabel="Randomized Interaction RHR (Nivolumab / Everolimus)",
        title="A  CheckMate 025 Randomized Trial (Clear-Cell RCC)",
        x_txt_mult=1.06, y_fontsize=6.4, right_fontsize=6.1
    )
    axA.axhline(0.5, color="#AAAAAA", linestyle=":", lw=0.7)

    ch_ext = ext["non_msk_4digit_hed_ici_pool"]["cohorts"]
    ext_items = [
        ("DFCI Melanoma HED (N=110, anti-CTLA-4)", ch_ext["DFCI_Melanoma_VanAllen_skcm_dfci_2015"]["hed_z"], C_NAVY),
        ("Columbia NSCLC HED (N=66, anti-PD-1)", ch_ext["Columbia_NSCLC_Rizvi_CUMC"]["hed_z"], C_NAVY),
        ("UCLA Melanoma HED (N=37, anti-PD-1)", ch_ext["UCLA_Melanoma_mel_ucla_2016"]["hed_z"], C_NAVY),
        ("Pooled non-MSK HED (N=213)", ext["non_msk_4digit_hed_ici_pool"]["meta_hed_z"], C_TEAL),
        ("Pooled non-MSK homozygosity (N=213)", ext["non_msk_4digit_hed_ici_pool"]["meta_homozygous"], C_PURPLE),
        (f"Liu DFCI Melanoma HLA-A/B/C LOH (N={ext['liu_2019_dfci_melanoma_loh']['cox_adj']['n']})", ext["liu_2019_dfci_melanoma_loh"]["cox_adj"], C_CRIM),
    ]
    draw_log_forest(
        axB, [x[0] for x in ext_items],
        [x[1]["hr"] for x in ext_items], [x[1]["ci_low"] for x in ext_items], [x[1]["ci_high"] for x in ext_items],
        [x[2] for x in ext_items], [x[1]["p"] for x in ext_items],
        xlim=(0.40, 2.85), ticks=(0.4, 0.6, 1.0, 1.5, 2.0, 2.75),
        xlabel="Single-Arm ICI Overall Survival HR (95% CI)",
        title="B  Non-MSK Single-Arm Immunotherapy Cohorts*",
        x_txt_mult=1.06, y_fontsize=6.4, right_fontsize=6.1
    )
    axB.text(-0.30, -0.36, "*NCI Sherlock-Lung (N=232) had 12 positive, 0 negative and 220 missing LOH calls. The HR was not estimable.",
             transform=axB.transAxes, fontsize=6.0, style="italic", color="#444444")

    # Panel C: TCGA PanCanAtlas 6p21.32 Pre-ICI Prognostic Benchmark (log scale!)
    tcga_sum = ext["tcga_pancan_open_tier_6p21"]
    top_tcga = df_tcga.sort_values("events", ascending=False).head(12).copy()
    models = [
        ("unadjusted", "cox_unadj_strat", C_SLATE),
        ("age + sex + TMB", "cox_age_sex_tmb_strat", C_CRIM),
        ("age + sex + TMB + aneuploidy", "cox_aneuploidy_adj_strat", C_TEAL),
    ]
    pooled_counts, by_cancer = tcga_counts()
    t_lbls = []
    for r in top_tcga.itertuples(index=False):
        base, adj = by_cancer[r.cancer]
        if adj != (r.n, r.events):
            raise ValueError(f"TCGA case count mismatch for {r.cancer}")
        t_lbls.append(f"TCGA {r.cancer} (n={base[0]:,} / {adj[0]:,})")
    for label, key, _ in models:
        n, events, cancers = pooled_counts[key]
        if (n, events) != (tcga_sum[key]['n'], tcga_sum[key]['events']):
            raise ValueError(f"TCGA pooled case count mismatch for {key}")
        t_lbls.append(f"{cancers} cancers, {label} (N={n:,})")
    yt = np.arange(len(t_lbls))[::-1]
    xlim_t = (0.45, 8.0)
    ticks_t = (0.5, 0.75, 1.0, 1.5, 2.5, 4.0, 7.5)
    axC.axvspan(0.90, 1.10, color=C_BAND, zorder=0)
    axC.axvline(1.0, color="#222222", linestyle="--", lw=0.8)
    for i, (_, r) in enumerate(top_tcga.iterrows()):
        y = yt[i]
        plot_ci_point(axC, y + 0.16, r["hr_base"], r["ci_low_base"], r["ci_high_base"], xlim_t, C_CRIM, marker="o", s=19, lw=1.15,
                      label="By cancer, age + sex" if i == 0 else None)
        plot_ci_point(axC, y - 0.16, r["hr_aneup_adj"], r["ci_low_adj"], r["ci_high_adj"], xlim_t, C_TEAL, marker="s", s=18, lw=1.15,
                      label="By cancer, age + sex + aneuploidy" if i == 0 else None)
        axC.text(xlim_t[1] * 1.06, y, f"{r['hr_base']:.2f} → {r['hr_aneup_adj']:.2f} ({fmt_p_lbl(r['p_adj'])})",
                 va="center", ha="left", fontsize=6.0, color="#111111", clip_on=False)
    axC.axhline(len(models) - 0.5, color="#AAAAAA", lw=0.65)
    for y, (_, key, color) in zip(yt[-len(models):], models):
        model = tcga_sum[key]
        plot_ci_point(axC, y, model["hr"], model["ci_low"], model["ci_high"], xlim_t, color, marker="D", s=30, lw=1.8)
        axC.text(xlim_t[1] * 1.06, y,
                 f"{model['hr']:.2f} ({model['ci_low']:.2f}–{model['ci_high']:.2f})  {fmt_p_lbl(model['p'])}",
                 va="center", ha="left", fontsize=6.1, fontweight="bold", color="#111111", clip_on=False)
    axC.set_yticks(yt)
    axC.set_yticklabels(t_lbls, fontsize=6.4)
    axC.set_ylim(-0.6, len(t_lbls) - 0.4)
    set_log_ticks(axC, xlim_t, ticks_t)
    axC.set_xlabel("TCGA Pre-ICI Prognostic OS HR for 6p21.32 Loss (95% CI)")
    axC.set_title("C  TCGA 6p21.32 Loss by Cancer and Adjustment Model", loc="left", pad=19)
    axC.legend(frameon=False, bbox_to_anchor=(0.5, 1.01), loc="lower center", ncol=2, fontsize=6.4)

    save_fig(fig, "Figure_4", is_main=True)

    # =========================================================================
    # FIGURE 5: Clinical Utility (Pan-Cancer & NSCLC C-Index, Survival DCA),
    #           Purity Audit & NSCLC Landmark Survival
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(W_IN, 144 * MM_TO_IN))
    plt.subplots_adjust(left=0.11, right=0.94, top=0.92, bottom=0.10, wspace=0.42, hspace=0.48)

    # Panel A: 5-Fold CV Discrimination (Pan-Cancer ICI & Prespecified NSCLC ICI)
    ax = axes[0, 0]
    m_lbls = ["Base\n(Clinical + TMB\n+ MSI + PD-L1)", "+ Germline &\nSomatic HLA-I", "+ WGD, FGA\nand 6p loss"]
    c_pan = [util["c_index_base_cv5"], util["c_index_plus_hla_cv5"], util["c_index_plus_hla_aneup_cv5"]]
    c_ns = [util["nsclc_c_index_base_cv5"], util["nsclc_c_index_plus_hla_cv5"], util["nsclc_c_index_plus_hla_aneup_cv5"]]
    xm = np.arange(3)
    wbar = 0.34
    b_pan = ax.bar(xm - wbar / 2, c_pan, width=wbar, color=C_NAVY, edgecolor="white", label=f"Pan-Cancer ICI (N={util['n_ici_complete']:,})")
    b_ns = ax.bar(xm + wbar / 2, c_ns, width=wbar, color=C_CRIM, edgecolor="white", label=f"NSCLC ICI (N={util['n_nsclc_ici_complete']:,})")
    ymin_c = min(c_pan + c_ns) - 0.045
    ymax_c = max(c_pan + c_ns) + 0.048
    ax.set_ylim(ymin_c, ymax_c)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbls, fontsize=6.2)
    ax.set_ylabel("5-Fold CV Harrell's C-Index")
    ax.set_title("A  Incremental ICI Discrimination", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.0)
    for b in b_pan:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0025, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=6.0, color=C_NAVY, fontweight="bold")
    for b in b_ns:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0025, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=6.0, color=C_CRIM, fontweight="bold")

    # Panel B: Survival-Adjusted 24-Month Decision Curve Analysis (100% of ICI patients)
    ax = axes[0, 1]
    ax.plot(df_dca["threshold"] * 100, df_dca["nb_treat_all"], color="#888888", linestyle=":", lw=1.1, label="Treat all")
    ax.plot(df_dca["threshold"] * 100, df_dca["nb_treat_none"], color="#222222", linestyle="-", lw=0.8, label="Treat none")
    ax.plot(df_dca["threshold"] * 100, df_dca["nb_base"], color=C_NAVY, lw=1.8, label="Base (Clinical + TMB + MSI + PD-L1)")
    ax.plot(df_dca["threshold"] * 100, df_dca["nb_plus_hla"], color=C_CRIM, linestyle="--", lw=1.5, label="+ Germline & Somatic HLA-I")
    ax.plot(df_dca["threshold"] * 100, df_dca["nb_plus_hla_aneup"], color=C_TEAL, linestyle="-.", lw=1.2, label="+ WGD, FGA and 6p loss")
    ax.set_xlim(15, 70)
    ax.set_ylim(df_dca["nb_treat_all"].min() - 0.04, df_dca["nb_base"].max() + 0.08)
    ax.set_xlabel("24-Month Mortality Risk Threshold (%)")
    ax.set_ylabel("Survival-Adjusted Net Benefit")
    ax.set_title("B  24-Month Decision Curve Analysis", loc="left", pad=8)
    ax.legend(frameon=False, loc="lower left", fontsize=6.0)

    # Panel C: Purity-Stratified Somatic HLA-I LOH Call Rate & Interaction Audit
    ax = axes[1, 0]
    p_keys = [("purity_lt020", "<0.20"), ("purity_020_030", "0.20–<0.30"), ("purity_030_050", "0.30–<0.50"), ("purity_ge050", "≥0.50")]
    xp = np.arange(len(p_keys))
    prevs = [pur_q[k]["loh_prev_pct"] for k, _ in p_keys]
    rhrs_p, los_p, his_p = [], [], []
    for k, _ in p_keys:
        node = pur_q.get(k) or {}
        cox = node.get("cox") if isinstance(node, dict) else None
        rhr = (cox or {}).get("rhr_interaction") if isinstance(cox, dict) else None
        if rhr:
            rhrs_p.append(rhr["hr"]); los_p.append(rhr["ci_low"]); his_p.append(rhr["ci_high"])
        else:
            rhrs_p.append(np.nan); los_p.append(np.nan); his_p.append(np.nan)
    ax.bar(xp - 0.10, prevs, width=0.40, color=C_LIGHT, edgecolor=C_NAVY, lw=0.9, zorder=1)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in p_keys], fontsize=6.5)
    ax.set_xlabel("FACETS Tumor Purity Stratum")
    ax.set_ylabel("HLA-I LOH Prevalence (%)", color=C_NAVY)
    ax.set_ylim(0, max(prevs) * 1.44)
    ax.set_title("C  Purity-Stratified HLA-I LOH Audit", loc="left", pad=8)
    for i, pv in enumerate(prevs):
        ax.text(i - 0.12, pv + 0.9, f"{pv:.1f}%", ha="center", va="bottom", fontsize=6.0, color=C_NAVY, fontweight="bold")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.axhline(1.0, color=C_CRIM, linestyle="--", lw=0.75, alpha=0.65)
    valid_x = [i for i, v in enumerate(rhrs_p) if np.isfinite(v)]
    valid_x_plot = [i + 0.22 for i in valid_x]
    valid_r = [rhrs_p[i] for i in valid_x]
    valid_lo = [rhrs_p[i] - los_p[i] for i in valid_x]
    valid_hi = [his_p[i] - rhrs_p[i] for i in valid_x]
    if valid_x:
        ax2.errorbar(valid_x_plot, valid_r, yerr=[valid_lo, valid_hi], fmt="o-", color=C_CRIM, lw=1.35, markersize=4.8, capsize=2.5, zorder=4)
    finite_r = [v for v in rhrs_p + los_p + his_p if np.isfinite(v)]
    ylo2 = min(0.45, min(finite_r) - 0.15) if finite_r else 0.5
    yhi2 = max(1.65, max(finite_r) + 0.25) if finite_r else 1.5
    ax2.set_ylim(ylo2, yhi2)
    ax2.set_ylabel("Interaction RHR (95% CI)", color=C_CRIM, labelpad=4)
    for i, v in enumerate(rhrs_p):
        if not np.isfinite(v):
            ax2.text(i + 0.20, 1.04, "NE", ha="center", va="bottom", fontsize=6.0, color=C_CRIM, style="italic")

    # Panel D: Prespecified Line-1 NSCLC ICI Landmark Overall Survival
    ax = axes[1, 1]
    ici_km = df_msk[(df_msk["CANCER_TYPE"] == "Non-Small Cell Lung Cancer") & (df_msk["is_ici"] == 1) & (df_msk["trial_line"] == 1) & (df_msk["t_stop"] > 0.01)].copy()
    curves = [
        ("HED ≥Q3", ici_km[ici_km["mean_hed_high_q3"] == 1], C_NAVY, "-"),
        ("HED <Q3", ici_km[ici_km["mean_hed_high_q3"] == 0], C_SLATE, "--"),
        ("HLA-I LOH+", ici_km[ici_km["hla_loh_any"] == 1], C_CRIM, "-"),
        ("HLA-I LOH−", ici_km[ici_km["hla_loh_any"] == 0], C_TEAL, ":"),
    ]
    for lbl, sub_k, col, ls in curves:
        if len(sub_k) < 5:
            continue
        kmf = KaplanMeierFitter().fit(sub_k["t_stop"], event_observed=sub_k["os_event"])
        sf = kmf.survival_function_
        sf = sf[sf.index <= 48.0]
        med = kmf.median_survival_time_
        med_s = f"{med:.1f}m" if np.isfinite(med) else "NR"
        ax.step(sf.index, sf.iloc[:, 0] * 100.0, where="post", color=col, linestyle=ls, lw=1.35, label=f"{lbl} (n={len(sub_k):,}, med {med_s})")
    ax.set_xlim(0, 48)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Months from 28-Day Landmark")
    ax.set_ylabel("Overall Survival (%)")
    ax.set_title("D  Line-1 NSCLC ICI Overall Survival", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.0)

    save_fig(fig, "Figure_5", is_main=True)

    # =========================================================================
    # SUPPLEMENTARY FIGURE S1: Overlap-Weighting Love Plot (Exact Balance!)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(W_IN, 120 * MM_TO_IN))
    plt.subplots_adjust(left=0.30, right=0.96, top=0.92, bottom=0.10)
    clean_cov = {
        "age": "Age at diagnosis", "male": "Male sex",
        "ecog_ge2": "ECOG performance status ≥2", "ecog_known": "ECOG recorded at baseline",
        "base_liver_met": "Baseline liver metastasis", "base_brain_met": "Baseline CNS metastasis",
        "base_bone_met": "Baseline bone metastasis", "smoker": "Ever-smoker",
        "log_tmb": "log(1 + TMB)", "tmb_missing": "TMB missing", "msi_high": "MSI-high",
        "pdl1_pos_flag": "PD-L1 positive at baseline", "pdl1_known_flag": "PD-L1 recorded at baseline",
        "anc_eas": "East Asian genetic ancestry", "anc_afr": "African genetic ancestry",
        "panel_im67": "MSK-IMPACT 468/505 panel",
        "facets_purity": "FACETS tumor purity", "facets_wgd": "Whole-genome doubling",
        "facets_ploidy": "FACETS tumor ploidy", "fga_num": "Fraction of genome altered",
    }
    smd_s = df_smd.copy()
    smd_s["abs_pre"] = smd_s["smd_unweighted"].abs()
    smd_s["abs_post"] = smd_s["smd_overlap_weighted"].abs()
    smd_s = smd_s.sort_values("abs_pre", ascending=True)
    ys = np.arange(len(smd_s))
    ax.axvline(0.05, color=C_CRIM, linestyle="--", lw=0.9, label="Strict balance threshold (|SMD| = 0.05)")
    ax.axvline(0.10, color="#777777", linestyle=":", lw=0.8, label="Conventional threshold (|SMD| = 0.10)")
    ax.scatter(smd_s["abs_pre"], ys, color=C_CRIM, s=26, label=f"Unweighted (max |SMD| = {m['overlap_weighting_balance']['max_abs_smd_before']:.3f})")
    ax.scatter(smd_s["abs_post"], ys, color=C_TEAL, s=28, marker="D", label=f"Overlap-weighted (max |SMD| = {m['overlap_weighting_balance']['max_abs_smd_after']:.4f})")
    ax.set_yticks(ys)
    ax.set_yticklabels([clean_cov.get(c, c) for c in smd_s["covariate"]], fontsize=6.7)
    ax.set_xlabel("Maximum Within-Cell Absolute Standardized Mean Difference (|SMD|)")
    ax.set_title("Overlap-Weighting Covariate Balance (LOH Cohort, N = 11,155)", loc="left", pad=8)
    ax.set_xlim(-0.04, max(0.75, smd_s["abs_pre"].max() * 1.08))
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    save_fig(fig, "Figure_S1", is_main=False)

    # =========================================================================
    # SUPPLEMENTARY FIGURE S2: OS vs rwPFS Concordance (Log Scale, Top Legend)
    #                          & Unique-Patient Ancestry HED Distribution
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, 102 * MM_TO_IN))
    plt.subplots_adjust(left=0.22, right=0.96, top=0.84, bottom=0.16, wspace=0.40)

    ax = axes[0]
    pfs_order = [
        ("mean_hed_z", "Mean HED (+1 SD)"),
        ("mean_hed_high_q3", "Mean HED ≥Q3"),
        ("hla_homozygous", "HLA-I Homozygosity"),
        ("hla_loh_any", "Somatic HLA-I LOH"),
        ("hla_loh_ge2", "HLA-I LOH ≥2 Loci"),
        ("focal_hla_loh", "Focal HLA-I LOH"),
        ("arm6p_loss", "Whole-Arm 6p Loss"),
    ]
    yp2 = np.arange(len(pfs_order))[::-1]
    xlim_pfs = (0.55, 1.65)
    ticks_pfs = (0.6, 0.8, 1.0, 1.25, 1.6)
    ax.axvspan(0.90, 1.10, color=C_BAND, zorder=0)
    ax.axvline(1.0, color="#222222", linestyle="--", lw=0.8)
    for i, (bk, lbl) in enumerate(pfs_order):
        y = yp2[i]
        ros = prim[bk]["ow_os"]["rhr_interaction"]
        rpf = prim[bk]["ow_rwpfs"]["rhr_interaction"]
        plot_ci_point(ax, y + 0.16, ros["hr"], ros["ci_low"], ros["ci_high"], xlim_pfs, C_NAVY, marker="o", s=22, lw=1.3,
                      label="OS RHR" if i == 0 else None)
        plot_ci_point(ax, y - 0.16, rpf["hr"], rpf["ci_low"], rpf["ci_high"], xlim_pfs, C_AMBER, marker="s", s=21, lw=1.3,
                      label="rwPFS RHR" if i == 0 else None)
    ax.set_yticks(yp2)
    ax.set_yticklabels([x[1] for x in pfs_order], fontsize=6.5)
    ax.set_ylim(-0.6, len(pfs_order) - 0.4)
    set_log_ticks(ax, xlim_pfs, ticks_pfs)
    ax.set_xlabel("Interaction RHR (95% CI)")
    ax.set_title("A  OS vs rwPFS Interaction RHR", loc="left", pad=18)
    ax.legend(frameon=False, bbox_to_anchor=(0.5, 1.02), loc="lower center", ncol=2, fontsize=6.4)

    ax = axes[1]
    pt_uniq = df_msk.sort_values("trial_line").drop_duplicates("PATIENT_ID") if "trial_line" in df_msk.columns else df_msk.drop_duplicates("PATIENT_ID")
    anc_groups = [
        ("EUR", pt_uniq[pt_uniq["anc_clean"].isin(["EUR", "nonASJ-EUR", "ASJ-EUR"])]["mean_hed"].dropna()),
        ("EAS", pt_uniq[pt_uniq["anc_clean"] == "EAS"]["mean_hed"].dropna()),
        ("AFR", pt_uniq[pt_uniq["anc_clean"] == "AFR"]["mean_hed"].dropna()),
        ("SAS", pt_uniq[pt_uniq["anc_clean"] == "SAS"]["mean_hed"].dropna()),
        ("ADMIX", pt_uniq[pt_uniq["anc_clean"] == "ADMIX_OTHER"]["mean_hed"].dropna()),
    ]
    bp = ax.boxplot([g[1].values for g in anc_groups],
                    tick_labels=[f"{g[0]}\n(n={len(g[1]):,})" for g in anc_groups],
                    patch_artist=True, showfliers=False, widths=0.52,
                    medianprops=dict(color="#111111", lw=1.2))
    for patch, col in zip(bp["boxes"], [C_NAVY, C_CRIM, C_TEAL, C_AMBER, C_SLATE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.76)
    ax.set_ylabel("Germline Mean HED (Grantham Distance)")
    ax.set_title("B  Unique-Patient Mean HED by Ancestry", loc="left", pad=18)
    ax.tick_params(axis="x", labelsize=6.2)

    save_fig(fig, "Figure_S2", is_main=False)
    print("Saved all requested figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=["Figure_" + k for k in ("1", "2", "3", "4", "5", "S1", "S2")])
    SELECTED.update(parser.parse_args().only or ())
    main()
