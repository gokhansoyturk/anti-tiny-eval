"""Render 3 publication-grade 300-DPI Phase 3 figures (CZAR sweep + Chronos-2/3 audit)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

# Colorblind-safe Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#E69F00"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_GRAY = "#6B7280"
OI_DARK = "#1F2937"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "grid.color": "#D1D5DB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E5E7EB",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_fig8_czar_sensitivity(cz_data: dict) -> None:
    rows = cz_data["summary"]
    by_cfg = {r["config"]: r for r in rows}
    betas = cz_data["metadata"]["betas"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    # Panel A: Cap & Overshoot Share vs beta for reg_lambda in {0.1, 5.0}
    for lam, col, ls, mk in ((0.1, OI_PURPLE, "-", "o"), (5.0, OI_BLUE, "--", "s")):
        sub = sorted([r for r in rows if r["is_czar"] and abs(r["reg_lambda"] - lam) < 1e-6], key=lambda x: x["beta"])
        xs = np.arange(len(betas))
        ax1.plot(xs, [r["dv_cap_share"] * 100.0 for r in sub], color=col, ls=ls, marker=mk, lw=2.2, label=f"Cap Share ($\\lambda={lam:g}$)")
        ax1.plot(xs, [r["dv_over_share"] * 100.0 for r in sub], color=col, ls=":", marker="^", lw=1.6, alpha=0.85, label=f"Overshoot ($\\lambda={lam:g}$)")

    mae_cap = by_cfg["LGBM_MAE"]["dv_cap_share"] * 100.0
    ax1.axhline(mae_cap, color=OI_ORANGE, ls="-.", lw=1.8, label=f"LGBM MAE Cap ({mae_cap:.1f}%)")
    ax1.set_xticks(np.arange(len(betas)))
    ax1.set_xticklabels([f"{b:g}" for b in betas])
    ax1.set_xlabel("CZAR Asymmetry Parameter $\\beta$ ($\\delta=1.5, \\epsilon=0.05$)")
    ax1.set_ylabel("Mean Share of Total Directional Value (%)")
    ax1.set_title("A. CZAR Capture & Overshoot Sensitivity (7 Assets, H=5D)")
    ax1.grid(True, alpha=0.6)
    ax1.set_ylim(-0.8, 13.5)
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.45), fontsize=7.9, ncol=2)

    # Panel B: Pareto Frontier (Smooth CZAR cluster + Exact Kinked PKSL trajectory + zoomed inset)
    for lam, col, mk in ((0.1, OI_PURPLE, "o"), (5.0, OI_BLUE, "s")):
        sub = sorted([r for r in rows if r["is_czar"] and abs(r["reg_lambda"] - lam) < 1e-6], key=lambda x: x["beta"])
        ax2.plot(
            [r["dv_cap_share"] for r in sub],
            [r["mae_vs_zero"] for r in sub],
            color=col,
            marker=mk,
            lw=2.0,
            markersize=5.5,
            label=f"Smooth CZAR ($\\lambda={lam:g}$)",
        )

    pksl_rows = sorted([r for r in rows if r.get("is_pksl")], key=lambda x: -float(x["alpha"]))
    if pksl_rows:
        ax2.plot(
            [r["dv_cap_share"] for r in pksl_rows],
            [r["mae_vs_zero"] for r in pksl_rows],
            color=OI_VERMILION,
            marker="^",
            lw=2.3,
            markersize=7.2,
            zorder=5,
            label="Exact Kinked PKSL CZAR ($\\alpha$: $1 \\to 0.005$)",
        )
        for r in pksl_rows:
            a_v = float(r["alpha"])
            ox, oy = (0.015, -0.025) if a_v >= 0.3 else (0.012, -0.032) if a_v == 0.05 else (-0.09, 0.035)
            ax2.annotate(
                f"PKSL $\\alpha$={a_v:g}",
                xy=(r["dv_cap_share"], r["mae_vs_zero"]),
                xytext=(r["dv_cap_share"] + ox, r["mae_vs_zero"] + oy),
                fontsize=7.1,
                fontweight="bold",
                color=OI_VERMILION,
                arrowprops=dict(arrowstyle="-", color=OI_VERMILION, lw=0.8),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=OI_VERMILION, lw=0.6, alpha=0.95),
                zorder=7,
            )

    refs = [
        ("LGBM_MAE", "LGBM MAE", OI_ORANGE, "D"),
        ("LGBM_Pinball", "LGBM Pinball", OI_SKY, "P"),
        ("TwoPillar_Conditional", "Two-Pillar Cond.", OI_GREEN, "*"),
    ]
    for key, lbl, col, mk in refs:
        r = by_cfg[key]
        ax2.scatter(r["dv_cap_share"], r["mae_vs_zero"], s=155 if mk == "*" else 95, color=col, marker=mk, edgecolor="white", linewidth=0.9, zorder=6, label=lbl)

    tp_r = by_cfg["TwoPillar_Conditional"]
    ax2.annotate(
        f"Two-Pillar Cond.\n(Sh={tp_r['net_sh4']:+.2f}, 0/7)",
        xy=(tp_r["dv_cap_share"], tp_r["mae_vs_zero"]),
        xytext=(0.415, 1.15),
        fontsize=7.5,
        fontweight="bold",
        color=OI_DARK,
        arrowprops=dict(arrowstyle="-", color="#4B5563", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9CA3AF", lw=0.7),
    )

    ax2.axhline(1.0, color=OI_GRAY, ls=":", lw=1.1)
    ax2.set_xlabel("Mean DV Capture Share ($DV_{cap}/DV$)")
    ax2.set_ylabel("Mean MAE / Naive Zero (lower = better)")
    ax2.set_title("B. Smooth CZAR Ceiling vs. Kinked PKSL Trajectory")
    ax2.set_xlim(0.06, 0.58)
    ax2.set_ylim(0.95, 1.88)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.2)

    # Zoomed inset in clean open space left of PKSL diagonal & below legend
    axins = ax2.inset_axes([0.14, 0.32, 0.34, 0.33])
    for lam, col, mk in ((0.1, OI_PURPLE, "o"), (5.0, OI_BLUE, "s")):
        sub = sorted([r for r in rows if r["is_czar"] and abs(r["reg_lambda"] - lam) < 1e-6], key=lambda x: x["beta"])
        axins.plot([r["dv_cap_share"] for r in sub], [r["mae_vs_zero"] for r in sub], color=col, marker=mk, lw=1.4, markersize=4.0)
    for key, col, mk in (("LGBM_MAE", OI_ORANGE, "D"), ("LGBM_Pinball", OI_SKY, "P")):
        r = by_cfg[key]
        axins.scatter(r["dv_cap_share"], r["mae_vs_zero"], s=45, color=col, marker=mk, edgecolor="white", linewidth=0.6, zorder=6)
    axins.set_xlim(0.098, 0.121)
    axins.set_ylim(1.002, 1.019)
    axins.tick_params(labelsize=6.5)
    axins.set_title("Smooth CZAR zoom", fontsize=7.2, pad=2)
    axins.grid(True, alpha=0.45)
    ax2.indicate_inset_zoom(axins, edgecolor="#6B7280", lw=0.8)

    fig.savefig(FIG_DIR / "fig8_czar_sensitivity_pareto.png", dpi=300)
    plt.close(fig)


def plot_fig9_chronos3_leakage(ts_data: dict, audit_raw: dict, ts2_data: dict) -> None:
    lrows = ts_data["leakage_rows"]
    tickers = [r["ticker"] for r in lrows]
    x = np.arange(len(tickers))
    w = 0.25

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9), constrained_layout=True)

    # Panel A: log-scale batch_size=1 vs 64 max abs diff (read unrounded floats from audit_raw)
    base_y = 1e-8
    per_a = audit_raw["per_asset_batch_leakage"]
    c2_s = np.maximum(np.array([float(per_a[tk]["c2_safe_log_max_diff"]) for tk in tickers]), base_y * 1.1)
    c3_s = np.maximum(np.array([float(per_a[tk]["c3s_safe_log_max_diff"]) for tk in tickers]), base_y * 1.1)
    c3_d = np.maximum(np.array([float(per_a[tk]["c3s_default_log_max_diff"]) for tk in tickers]), base_y * 1.1)

    ax1.bar(x - w, c2_s - base_y, bottom=base_y, width=w, color=OI_BLUE, label="Chronos-2 (False)")
    ax1.bar(x, c3_s - base_y, bottom=base_y, width=w, color=OI_GREEN, label="C3-small (False)*")
    ax1.bar(x + w, c3_d - base_y, bottom=base_y, width=w, color=OI_VERMILION, label="C3-small (True)")
    ax1.set_yscale("log")
    ax1.axhline(1e-5, color=OI_DARK, ls="--", lw=1.3, label="Ref 1e-5 (xMut=0.00)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tickers, fontsize=7.8, rotation=18)
    ax1.set_xlabel("*cuDNN fp32 q=0.001 rounding; xMut = 0.00 (7/7).", fontsize=7.3, labelpad=4)
    ax1.set_ylabel("Batch=1 vs. 64 Max |Δ log-return| (log)")
    ax1.set_title("A. White-Box Batch-Leakage Magnitude")
    ax1.set_ylim(base_y, 3.0)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=7.0, ncol=2)

    # Panel B: Sharpe (Safe vs DefaultLeak) across 7 assets
    bw = 0.34
    sh_s = [r["safe_sh4"] for r in lrows]
    sh_l = [r["leak_sh4"] for r in lrows]
    ax2.bar(x - bw / 2, sh_s, width=bw, color=OI_GREEN, label="C3-small SAFE (False)")
    ax2.bar(x + bw / 2, sh_l, width=bw, color=OI_VERMILION, label="C3-small LEAK (True)")
    ax2.axhline(0.0, color=OI_DARK, lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers, fontsize=7.8, rotation=18)
    ax2.set_ylabel("5-Offset Net Sharpe (4 bp, 1,500 OOS days)")
    ax2.set_title("B. Apparent Sharpe Distortion")
    ax2.set_ylim(-1.15, 6.45)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.6)

    # Panel C: Tier-0 Black-Box Within-Batch Position Cliff (b = t mod 64)
    bb = ts2_data["black_box_hinge_audit"]
    xb = np.arange(64)
    ax3.plot(xb, bb["bpos_0_63_corr_leak"], color=OI_VERMILION, lw=2.2, label="C3-small LEAK (True)")
    ax3.scatter(xb[58:], bb["bpos_0_63_corr_leak"][58:], color=OI_VERMILION, s=30, zorder=6)
    ax3.plot(xb, bb["bpos_0_63_corr_safe"], color=OI_GREEN, lw=1.6, ls="--", label="C3-small SAFE (False)")
    ax3.axvspan(59, 63, color="#FEE2E2", alpha=0.80, zorder=0, label="Hinge Cliff ($b\\in[59,63]$)")
    ax3.axhline(0.0, color=OI_DARK, lw=0.9)
    n_fl = bb["default_leak_flagged_7"]
    n_fp = bb["clean_flagged_70"]
    ax3.annotate(
        f"b=58: $\\rho$={bb['bpos_0_63_corr_leak'][58]:+.2f}\nTier-0 Hinge: {n_fl}/7 Leak\n(Clean FP: {n_fp}/70)",
        xy=(58, bb["bpos_0_63_corr_leak"][58]),
        xytext=(20, 0.56),
        fontsize=7.3,
        fontweight="bold",
        color=OI_DARK,
        arrowprops=dict(arrowstyle="->", color=OI_DARK, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9CA3AF", lw=0.7),
    )
    ax3.annotate(
        f"b=63 (0/5 fut.): {bb['bpos_0_63_corr_leak'][63]:+.2f}",
        xy=(63, bb["bpos_0_63_corr_leak"][63]),
        xytext=(25, -0.25),
        fontsize=7.2,
        fontweight="bold",
        color=OI_VERMILION,
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=OI_VERMILION, lw=0.6),
    )
    ax3.set_xlabel("Within-Batch Window Position $b = t \\,\\mathrm{mod}\\, 64$ ($B=64, H=5$)")
    ax3.set_ylabel("Pooled 7-Asset Corr $\\rho(z_t, \\hat{z}_t \\mid b)$")
    ax3.set_title("C. Black-Box Boundary-Hinge Cliff")
    ax3.set_xlim(-1, 64.5)
    ax3.set_ylim(-0.34, 1.08)
    ax3.grid(True, alpha=0.6)
    ax3.legend(loc="center left", bbox_to_anchor=(0.01, 0.30), fontsize=7.2)

    fig.savefig(FIG_DIR / "fig9_chronos3_cross_learning_leakage.png", dpi=300)
    plt.close(fig)


def plot_fig10_tsfm_vs_ml(ts2_data: dict) -> None:
    agg = {r["model"]: r for r in ts2_data["aggregate_table10"]}
    order = [
        ("Chronos2_Safe", "Chronos-2\n(Safe)"),
        ("Chronos3_Small_Safe", "Chronos-3\nSmall"),
        ("Chronos3_Base_Safe", "Chronos-3\nBase"),
        ("Chronos3_Small_CQR", "Chronos-3\nSmall+CQR"),
        ("TimesFM25_Safe", "TimesFM\n2.5 Safe"),
        ("TimesFM25_CQR", "TimesFM\n2.5+CQR"),
        ("LGBM_Pinball", "LGBM\nPinball"),
        ("LGBM_CZAR", "LGBM\nCZAR"),
        ("TwoPillar_Conditional", "Two-Pillar\nCond."),
    ]
    labels = [lbl for _, lbl in order]
    x = np.arange(len(order))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), constrained_layout=True)

    cap = np.array([agg[k]["dv_cap_share"] for k, _ in order])
    tiny = np.array([agg[k]["dv_tiny_share"] for k, _ in order])
    over = np.array([agg[k]["dv_over_share"] for k, _ in order])
    w = 0.66

    ax1.bar(x, cap, width=w, color=OI_GREEN, label="$DV_{cap}/DV$ (Real Capture)")
    ax1.bar(x, tiny, width=w, bottom=cap, color=OI_VERMILION, label="$DV_{tiny}/DV$ (Shrinkage Illusion)")
    ax1.bar(x, over, width=w, bottom=cap + tiny, color=OI_PURPLE, label="$DV_{over}/DV$ (Overshoot Excess)")
    for xi, c in zip(x, cap):
        ax1.text(xi, 1.02, f"{c*100:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OI_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.4)
    ax1.set_ylabel("Mean Share of Total Directional Value ($\\tau=1.0\\sigma$)")
    ax1.set_title("A. Multi-Family TSFM vs. ML: 3-Way DV Decomposition")
    ax1.set_ylim(0, 1.18)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper left", ncol=3, fontsize=7.0)

    # Panel B: Compare negated FZ0 (-FZ0, higher = better) upward bars
    bw = 0.36
    base_fz = 2.35
    neg_nat = np.array([-agg[k]["fz0_native"] for k, _ in order])
    neg_com = np.array([-agg[k]["fz0_common"] for k, _ in order])
    ax2.bar(x - bw / 2, neg_nat - base_fz, bottom=base_fz, width=bw, color=OI_BLUE, alpha=0.92, label="$-\\mathrm{FZ0}$ Native / CQR tail")
    ax2.bar(x + bw / 2, neg_com - base_fz, bottom=base_fz, width=bw, color=OI_ORANGE, alpha=0.92, label="$-\\mathrm{FZ0}$ Common $(q_{10}, q_{50})$ tail")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4)
    ax2.set_ylabel("Negated FZ0 Tail Score ($-\\mathrm{FZ0}$, higher = better)")
    ax2.set_title("B. Left-Tail $-\\mathrm{FZ0}$: Native/CQR vs. Common $(q_{10}, q_{50})$ Tail")
    ax2.set_ylim(base_fz, 2.88)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True, facecolor="white", framealpha=0.96)

    fig.savefig(FIG_DIR / "fig10_tsfm_vs_ml_cross_asset.png", dpi=300)
    plt.close(fig)


def main() -> int:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cz_data = json.loads((OUT_DIR / "czar_sensitivity.json").read_text(encoding="utf-8"))
    ts_data = json.loads((OUT_DIR / "tsfm_cross_asset.json").read_text(encoding="utf-8"))
    ts2_data = json.loads((OUT_DIR / "tsfm2_cross_asset.json").read_text(encoding="utf-8"))
    audit_raw = json.loads((OUT_DIR / "tsfm_raw" / "tsfm_leakage_audit.json").read_text(encoding="utf-8"))
    plot_fig8_czar_sensitivity(cz_data)
    plot_fig9_chronos3_leakage(ts_data, audit_raw, ts2_data)
    plot_fig10_tsfm_vs_ml(ts2_data)
    print(f"Generated 3 Phase 3 figures in {FIG_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
