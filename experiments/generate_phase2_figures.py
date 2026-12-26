"""Generate 3 publication-grade 300-DPI Phase 2 figures from cross_asset_benchmark.json."""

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

SHORT_NAMES = {
    "Zero_Baseline": "Zero",
    "Ridge_MSE": "Ridge\nMSE",
    "LGBM_MSE": "LGBM\nMSE",
    "LGBM_MAE": "LGBM\nMAE",
    "LGBM_CZAR": "LGBM\nCZAR",
    "LGBM_Pinball": "LGBM\nPinball",
    "Neural_Pinball_CCC_MADL": "Neural\nPB+CCC",
    "TwoPillar_Conditional": "Two-Pillar\nCond.",
}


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


def plot_fig5_objectives(data: dict) -> None:
    runs = data["runs"]
    model_names = data["metadata"]["model_names"]

    cap_m, tiny_m, over_m, mae_m, sh4_m = [], [], [], [], []
    for m in model_names:
        recs = [r["models"][m]["metrics"] for r in runs if m in r["models"]]
        cap_m.append(float(np.mean([x["dv_capture_share"] for x in recs])))
        tiny_m.append(float(np.mean([x["dv_tiny_illusion_share"] for x in recs])))
        over_m.append(float(np.mean([x["dv_overshoot_share"] for x in recs])))
        mae_m.append(float(np.mean([x["mae_vs_zero"] for x in recs])))
        sh4_m.append(float(np.mean([x["mean_net_sharpe"] for x in recs])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    # Panel A: Stacked 3-way DV share
    x = np.arange(len(model_names))
    w = 0.65
    cap_a = np.array(cap_m)
    tiny_a = np.array(tiny_m)
    over_a = np.array(over_m)

    ax1.bar(x, cap_a, width=w, color=OI_GREEN, label="$DV_{cap} / DV$ (Real Capture)")
    ax1.bar(x, tiny_a, width=w, bottom=cap_a, color=OI_VERMILION, label="$DV_{tiny} / DV$ (Shrinkage Illusion)")
    ax1.bar(x, over_a, width=w, bottom=cap_a + tiny_a, color=OI_PURPLE, label="$DV_{over} / DV$ (Overshoot Excess)")

    for xi, c, t, o in zip(x, cap_a, tiny_a, over_a):
        if c + t + o > 0.05:
            ax1.text(xi, c + t + o + 0.015, f"{c*100:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=OI_DARK)
        else:
            ax1.text(xi, 0.03, "0%", ha="center", va="bottom", fontsize=7.8, color=OI_GRAY)

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_NAMES.get(m, m) for m in model_names], fontsize=8.0)
    ax1.set_ylabel("Mean Share of Total Directional Value ($\\tau=1.0\\sigma$)")
    ax1.set_title(f"A. 3-Way DV Shares Across {len(runs)} Real Asset–Horizon Pairs")
    ax1.set_ylim(0, 1.16)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper left", ncol=3, fontsize=7.2, bbox_to_anchor=(0.0, 1.00))

    # Panel B: MAE/Zero vs DV Capture Share Pareto Frontier
    palette = [OI_GRAY, OI_SKY, OI_BLUE, OI_ORANGE, OI_PURPLE, "#3B82F6", OI_VERMILION, OI_GREEN]
    # Explicit non-overlapping label anchor coordinates (data space) with thin leader lines
    label_coords = {
        "Zero_Baseline": (0.005, 1.085),
        "Ridge_MSE": (0.015, 1.155),
        "LGBM_MSE": (0.165, 1.155),
        "LGBM_CZAR": (0.235, 1.028),
        "LGBM_MAE": (0.225, 0.968),
        "LGBM_Pinball": (0.002, 0.965),
        "Neural_Pinball_CCC_MADL": (0.275, 1.115),
        "TwoPillar_Conditional": (0.410, 1.245),
    }
    for m, c, mae, sh, col in zip(model_names, cap_a, mae_m, sh4_m, palette):
        ax2.scatter(c, mae, s=110, color=col, edgecolor="white", linewidth=1.2, zorder=5)
        tx, ty = label_coords.get(m, (c + 0.02, mae + 0.02))
        short_lbl = SHORT_NAMES.get(m, m).replace("\n", " ")
        ax2.annotate(
            f"{short_lbl} (Sh={sh:+.2f})",
            xy=(c, mae),
            xytext=(tx, ty),
            fontsize=7.3,
            color=OI_DARK,
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.8, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#E5E7EB", lw=0.6, alpha=0.95),
            zorder=6,
        )

    ax2.axhline(1.0, color=OI_GRAY, ls=":", lw=1.2, label="Naive Zero MAE Baseline (1.00)")
    ax2.set_xlabel("Mean DV Capture Share ($DV_{cap} / DV$, higher = less shrunk)")
    ax2.set_ylabel("Mean MAE / Naive Zero (lower = better proper error)")
    ax2.set_title("B. Proper Error vs. Magnitude Capture Trade-off")
    ax2.set_xlim(-0.04, max(0.62, float(np.max(cap_a)) + 0.08))
    ax2.set_ylim(0.94, max(1.36, float(np.max(mae_m)) + 0.05))
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.savefig(FIG_DIR / "fig5_cross_asset_dv_objectives.png", dpi=300)
    plt.close(fig)


def plot_fig6_sigma_universality(data: dict) -> None:
    runs = [r for r in data["runs"] if r["horizon"] == 5]
    if not runs:
        runs = data["runs"]
    runs.sort(key=lambda r: r["sigma_h_median_pct"])

    tickers = [f"{r['ticker']}\n({r['sigma_h_median_pct']:.1f}%)" for r in runs]
    x = np.arange(len(runs))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)

    # Panel A: Fixed % vs causal 1.0 sigma event coverage
    f_min = [r["event_coverage"]["fixed_min_rate"] * 100.0 for r in runs]
    f_big = [r["event_coverage"]["fixed_big_rate"] * 100.0 for r in runs]
    c_1s = [r["event_coverage"]["causal_1sigma_rate"] * 100.0 for r in runs]

    ax1.bar(x - w, f_min, width=w, color=OI_ORANGE, label="Fixed $|y| \\geq 1.5\\%$")
    ax1.bar(x, f_big, width=w, color=OI_VERMILION, label="Fixed $|y| \\geq 3.5\\%$")
    ax1.bar(x + w, c_1s, width=w, color=OI_BLUE, label="Causal $|y|/\\hat{\\sigma}_{5D} \\geq 1.0$")

    ax1.set_xticks(x)
    ax1.set_xticklabels(tickers, fontsize=8.1)
    ax1.set_ylabel("Share of Trading Days Flagged as Event (%)")
    ax1.set_title("A. Fixed-% Failure vs. Causal $\\sigma$-Normalization (H=5D)")
    ax1.set_ylim(0, max(max(f_min), max(c_1s)) * 1.24)
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.2)

    # Panel B: DV Capture Share across all 7 volatility regimes
    models_plot = [
        ("LGBM_MAE", "LGBM MAE", OI_ORANGE, "o-"),
        ("LGBM_CZAR", "LGBM CZAR", OI_PURPLE, "s-"),
        ("Neural_Pinball_CCC_MADL", "Neural PB+CCC+MADL", OI_VERMILION, "^-"),
        ("TwoPillar_Conditional", "Two-Pillar Cond.", OI_GREEN, "D-"),
    ]
    for m_key, lbl, col, fmt in models_plot:
        vals = [r["models"][m_key]["metrics"]["dv_capture_share"] * 100.0 for r in runs]
        ax2.plot(x, vals, fmt, color=col, lw=2.1, markersize=5.5, label=lbl)

    ax2.set_xticks(x)
    ax2.set_xticklabels(tickers, fontsize=8.1)
    ax2.set_ylabel("DV Capture Share $DV_{cap}/DV$ (%)")
    ax2.set_title("B. Capture Share Stability Across 7 Volatility Regimes")
    ax2.set_ylim(-2, 75)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=8.0)

    fig.savefig(FIG_DIR / "fig6_sigma_vs_fixed_universality.png", dpi=300)
    plt.close(fig)


def plot_fig7_protocol_disagreement(data: dict) -> None:
    runs = data["runs"]
    model_names = data["metadata"]["model_names"]
    n_pairs = len(runs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    # Panel A: Admission rate heatmap (8 models x 7 protocols across 21 asset-horizon pairs)
    proto_keys = [
        ("MSE_DM", "MSE\n+DM"),
        ("MAE_DA", "MAE\n+DA"),
        ("EEDF_DV", "EEDF\nDV"),
        ("DispersionMatched_DM", "Disp.\nDM"),
        ("NaiveCapture_Only", "Naive\nCap"),
        ("SingleOffset_Sharpe", "1-Off\nSh."),
        ("FULL_4P", "FULL\n4-Pillar"),
    ]
    mat = np.zeros((len(model_names), len(proto_keys)), dtype=float)
    for i, m in enumerate(model_names):
        recs = [r["models"][m] for r in runs if m in r["models"]]
        for j, (pk, _) in enumerate(proto_keys):
            if pk == "FULL_4P":
                mat[i, j] = sum(1 for x in recs if x["four_pillar_passed"])
            else:
                mat[i, j] = sum(1 for x in recs if x["legacy"][pk]["passed"])

    im = ax1.imshow(mat / max(n_pairs, 1), cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(len(model_names)):
        for j in range(len(proto_keys)):
            cnt = int(mat[i, j])
            frac = cnt / max(n_pairs, 1)
            fg = "white" if frac >= 0.62 else OI_DARK
            ax1.text(j, i, f"{cnt}/{n_pairs}", ha="center", va="center", color=fg, fontsize=8.0, fontweight="bold")

    ax1.set_yticks(np.arange(len(model_names)))
    ax1.set_yticklabels([SHORT_NAMES.get(m, m).replace("\n", " ") for m in model_names], fontsize=8.5)
    ax1.set_xticks(np.arange(len(proto_keys)))
    ax1.set_xticklabels([lbl for _, lbl in proto_keys], fontsize=8.3)
    ax1.xaxis.tick_top()
    ax1.axvline(5.5, color=OI_DARK, lw=2.2)
    ax1.set_title(f"A. Real-Market Admission Counts (/ {n_pairs} Pairs)", pad=34)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Admission Rate", fontsize=8.5)

    # Panel B: Paired Newey-West HAC t-stats vs LGBM_MAE (mean across 21 pairs)
    alts = [
        ("LGBM_CZAR", "LGBM CZAR\nvs MAE", OI_PURPLE),
        ("Neural_Pinball_CCC_MADL", "Neural PB+CCC\nvs MAE", OI_VERMILION),
        ("TwoPillar_Conditional", "Two-Pillar\nvs MAE", OI_GREEN),
    ]
    metrics_cmp = [
        ("dv_cap_t", "DV_cap (↑ better)", 0.0),
        ("dv_tiny_t", "DV_tiny (↓ better)", 1.0),
        ("mae_diff_t", "MAE Error (↓ better)", 2.0),
    ]
    x_pos = np.arange(len(metrics_cmp))
    bw = 0.25
    for idx_a, (ak, lbl, col) in enumerate(alts):
        means = []
        for mk, _, _ in metrics_cmp:
            vals = [r["paired_hac_vs_lgbm_mae"][ak][mk] for r in runs if ak in r["paired_hac_vs_lgbm_mae"]]
            means.append(float(np.mean(vals)) if vals else 0.0)
        ax2.bar(x_pos + (idx_a - 1) * bw, means, width=bw, color=col, label=lbl)

    ax2.axhline(0.0, color=OI_DARK, lw=1.0)
    ax2.axhline(1.96, color=OI_GRAY, ls=":", lw=1.0, label="±1.96 (5% ref)")
    ax2.axhline(-1.96, color=OI_GRAY, ls=":", lw=1.0)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl, _ in metrics_cmp], fontsize=8.8)
    ax2.set_ylabel("Mean Paired Newey–West HAC $t$-stat vs LGBM MAE")
    ax2.set_title(f"B. Paired Significance vs. LGBM MAE (Mean of {n_pairs} Pairs)")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="best", fontsize=7.8)

    fig.savefig(FIG_DIR / "fig7_real_market_protocol_disagreement.png", dpi=300)
    plt.close(fig)


def main() -> int:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads((OUT_DIR / "cross_asset_benchmark.json").read_text(encoding="utf-8"))
    plot_fig5_objectives(data)
    plot_fig6_sigma_universality(data)
    plot_fig7_protocol_disagreement(data)
    print(f"Generated 3 Phase 2 figures in {FIG_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
