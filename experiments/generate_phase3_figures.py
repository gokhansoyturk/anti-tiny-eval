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

    # Panel B: Pareto Frontier (DV Capture Share vs MAE/Zero)
    for lam, col, mk in ((0.1, OI_PURPLE, "o"), (5.0, OI_BLUE, "s")):
        sub = sorted([r for r in rows if r["is_czar"] and abs(r["reg_lambda"] - lam) < 1e-6], key=lambda x: x["beta"])
        ax2.plot(
            [r["dv_cap_share"] for r in sub],
            [r["mae_vs_zero"] for r in sub],
            color=col,
            marker=mk,
            lw=2.0,
            markersize=6.5,
            label=f"CZAR sweep ($\\lambda={lam:g}$)",
        )
    # Clean non-overlapping leader-line annotations in data coordinates
    ann_specs = [
        (by_cfg["CZAR_b0_l0.1"], "CZAR $\\beta$=0, $\\lambda$=0.1", (0.185, 1.105), "#5B21B6"),
        (by_cfg["CZAR_b30_l0.1"], "CZAR $\\beta$=30, $\\lambda$=0.1", (0.215, 1.062), "#5B21B6"),
        (by_cfg["CZAR_b30_l5"], "CZAR $\\beta$=30, $\\lambda$=5", (0.215, 1.018), "#1D4ED8"),
        (by_cfg["LGBM_MAE"], f"LGBM MAE (Sh={by_cfg['LGBM_MAE']['net_sh4']:+.2f})", (0.215, 0.975), OI_DARK),
        (by_cfg["LGBM_Pinball"], f"LGBM Pinball (Sh={by_cfg['LGBM_Pinball']['net_sh4']:+.2f})", (0.125, 0.942), OI_DARK),
        (by_cfg["TwoPillar_Conditional"], f"Two-Pillar Cond. (Sh={by_cfg['TwoPillar_Conditional']['net_sh4']:+.2f})", (0.310, 1.275), OI_DARK),
    ]
    for r, txt, (tx, ty), col in ann_specs:
        ax2.annotate(
            txt,
            xy=(r["dv_cap_share"], r["mae_vs_zero"]),
            xytext=(tx, ty),
            fontsize=8.1,
            fontweight="bold",
            color=col,
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#4B5563", lw=1.0, shrinkA=2, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#9CA3AF", lw=0.8, alpha=0.98),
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

    ax2.axhline(1.0, color=OI_GRAY, ls=":", lw=1.1)
    ax2.set_xlabel("Mean DV Capture Share ($DV_{cap}/DV$)")
    ax2.set_ylabel("Mean MAE / Naive Zero (lower = better)")
    ax2.set_title("B. CZAR Pareto Frontier vs. Pinball & Two-Pillar")
    ax2.set_xlim(0.06, 0.57)
    ax2.set_ylim(0.92, 1.35)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.savefig(FIG_DIR / "fig8_czar_sensitivity_pareto.png", dpi=300)
    plt.close(fig)


def plot_fig9_chronos3_leakage(ts_data: dict, audit_raw: dict) -> None:
    lrows = ts_data["leakage_rows"]
    tickers = [r["ticker"] for r in lrows]
    x = np.arange(len(tickers))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    # Panel A: log-scale batch_size=1 vs 64 max abs diff (read unrounded floats from audit_raw)
    base_y = 1e-8
    per_a = audit_raw["per_asset_batch_leakage"]
    c2_s = np.maximum(np.array([float(per_a[tk]["c2_safe_log_max_diff"]) for tk in tickers]), base_y * 1.1)
    c3_s = np.maximum(np.array([float(per_a[tk]["c3s_safe_log_max_diff"]) for tk in tickers]), base_y * 1.1)
    c3_d = np.maximum(np.array([float(per_a[tk]["c3s_default_log_max_diff"]) for tk in tickers]), base_y * 1.1)

    ax1.bar(x - w, c2_s - base_y, bottom=base_y, width=w, color=OI_BLUE, label="Chronos-2 (cross_learning=False)")
    ax1.bar(x, c3_s - base_y, bottom=base_y, width=w, color=OI_GREEN, label="Chronos-3-small (cross_learning=False)*")
    ax1.bar(x + w, c3_d - base_y, bottom=base_y, width=w, color=OI_VERMILION, label="Chronos-3-small (DEFAULT True)")
    ax1.set_yscale("log")
    ax1.axhline(1e-5, color=OI_DARK, ls="--", lw=1.4, label="Batch=1 vs 64 ref (1e-5); P1 uses xMut=0.00")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tickers, fontsize=8.4)
    ax1.set_xlabel("*C3s Safe diff reflects q=0.001 cuDNN fp32 rounding; causal cross-window mutant = 0.00e+00 (7/7).", fontsize=7.5, labelpad=6)
    ax1.set_ylabel("Batch=1 vs. Batch=64 Max |Δ log-return| (log)")
    ax1.set_title("A. Live Cross-Asset Batch-Leakage Magnitude")
    ax1.set_ylim(base_y, 3.0)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=7.5, ncol=2)

    # Panel B: Sharpe (Safe vs DefaultLeak) across 7 assets
    bw = 0.34
    sh_s = [r["safe_sh4"] for r in lrows]
    sh_l = [r["leak_sh4"] for r in lrows]
    ax2.bar(x - bw / 2, sh_s, width=bw, color=OI_GREEN, label="Chronos-3-small SAFE (False)")
    ax2.bar(x + bw / 2, sh_l, width=bw, color=OI_VERMILION, label="Chronos-3-small DEFAULT (True)")
    ax2.axhline(0.0, color=OI_DARK, lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers, fontsize=8.4)
    ax2.set_ylabel("5-Offset Net Sharpe (4 bp, 1,500 OOS days)")
    ax2.set_title("B. Apparent Sharpe Distortion (cross_learning=True)")
    ax2.set_ylim(-1.15, 6.45)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.0)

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

    # Panel B: Compare common (q10, q50) FZ0 vs native/CQR FZ0 side-by-side
    bw = 0.36
    fz_nat = [agg[k]["fz0_native"] for k, _ in order]
    fz_com = [agg[k]["fz0_common"] for k, _ in order]
    ax2.bar(x - bw / 2, fz_nat, width=bw, color=OI_BLUE, alpha=0.92, label="FZ0 Native / CQR tail")
    ax2.bar(x + bw / 2, fz_com, width=bw, color=OI_ORANGE, alpha=0.92, label="FZ0 Common $(q_{10}, q_{50})$ tail")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4)
    ax2.set_ylabel("Patton–Ziegel–Chen FZ0 Tail Loss (lower = better)")
    ax2.set_title("B. Left-Tail FZ0: Native/CQR vs. Common $(q_{10}, q_{50})$ Tail")
    ax2.set_ylim(-2.98, -2.35)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="lower center", ncol=2, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.96)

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
    plot_fig9_chronos3_leakage(ts_data, audit_raw)
    plot_fig10_tsfm_vs_ml(ts2_data)
    print(f"Generated 3 Phase 3 figures in {FIG_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
