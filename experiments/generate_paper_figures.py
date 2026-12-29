"""Render 4 publication-grade 300-DPI figures from experiment JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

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
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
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
            "legend.fontsize": 8.8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_fig1_shrinkage_paradox(t1_data: dict) -> None:
    pa = t1_data["part_a_theorem1"]
    pc = t1_data["part_c_alpha_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    # Panel A: Theorem 1 analytical vs MC across R^2
    r2_pct = [r["r2"] * 100.0 for r in pa]
    ax1.plot(
        r2_pct,
        [r["oracle_ana_rh40"] * 100.0 for r in pa],
        color=OI_BLUE,
        lw=2.1,
        label="Oracle Mean RH40 (Analytical)",
    )
    ax1.scatter(
        r2_pct,
        [r["oracle_mc_rh40"] * 100.0 for r in pa],
        color=OI_BLUE,
        s=42,
        zorder=5,
        marker="o",
        label="Oracle Mean RH40 (MC)",
    )
    ax1.plot(
        r2_pct,
        [r["oracle_ana_tiny"] * 100.0 for r in pa],
        color=OI_VERMILION,
        lw=2.1,
        ls="--",
        label="Oracle Mean TinyFH (Analytical)",
    )
    ax1.scatter(
        r2_pct,
        [r["oracle_mc_tiny"] * 100.0 for r in pa],
        color=OI_VERMILION,
        s=42,
        zorder=5,
        marker="s",
        label="Oracle Mean TinyFH (MC)",
    )
    ax1.plot(
        r2_pct,
        [r["noise_ana_rh40"] * 100.0 for r in pa],
        color=OI_GRAY,
        lw=1.8,
        ls=":",
        label="Zero-Skill Noise (r=1) RH40",
    )
    ax1.plot(
        r2_pct,
        [r["two_pillar_mc_rh40"] * 100.0 for r in pa],
        color=OI_GREEN,
        lw=2.3,
        marker="^",
        markersize=6,
        label="Two-Pillar Actionable RH40 (MC)",
    )
    ax1.set_xlabel("True Signal Explanatory Power $R^2$ (%)")
    ax1.set_ylabel("Event-Conditioned Rate at $|z| \\approx 2.0$ (%)")
    ax1.set_title("A. Oracle Shrinkage Trap & Noise-Inflation Exploit")
    ax1.set_ylim(-3, 90)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.3, columnspacing=1.0, handletextpad=0.5)

    # Panel B: alpha-sweep on GARCH-Student-t H=5
    alphas = np.array([r["alpha"] for r in pc], dtype=float)
    ax2.plot(
        alphas,
        [r["dv_capture_share"] for r in pc],
        color=OI_GREEN,
        lw=2.2,
        marker="o",
        markersize=4.5,
        label="DV Capture Share ($DV_{cap}/DV$)",
    )
    ax2.plot(
        alphas,
        [r["dv_tiny_illusion_share"] for r in pc],
        color=OI_VERMILION,
        lw=2.2,
        marker="s",
        markersize=4.5,
        label="DV Tiny Illusion Share ($DV_{tiny}/DV$)",
    )
    ax2.plot(
        alphas,
        [r["dv_overshoot_share"] for r in pc],
        color=OI_PURPLE,
        lw=2.1,
        marker="^",
        markersize=4.5,
        label="DV Overshoot Share ($DV_{over}/DV$)",
    )
    ax2.plot(
        alphas,
        [r["da_event"] for r in pc],
        color=OI_DARK,
        lw=1.7,
        ls="--",
        label="Event DA (scale-invariant)",
    )
    ax2.set_xscale("log")
    xticks_b = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    ax2.set_xticks(xticks_b)
    ax2.set_xticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "4", "8", "12"])
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel("Forecast Scaling Multiplier $\\alpha$ ($\\hat{y} = \\alpha \\mu^*$)")
    ax2.set_ylabel("Share / Directional Accuracy")
    ax2.set_title("B. 3-Way DV Decomposition vs. Scale-Invariant DA")
    ax2.set_ylim(-0.03, 1.08)
    ax2.axvline(1.0, color=OI_BLUE, ls=":", lw=1.2, alpha=0.8)
    ax2.text(1.06, 0.99, "Bayes\n$\\alpha=1$", fontsize=7.5, color=OI_BLUE, va="top")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(OI_ORANGE)
    ax2_r.plot(
        alphas,
        [r["mae_vs_zero"] for r in pc],
        color=OI_ORANGE,
        lw=1.9,
        ls="-.",
        label="MAE / Naive Zero (right)",
    )
    ax2_r.set_ylabel("MAE / Naive Zero", color=OI_ORANGE)
    ax2_r.tick_params(axis="y", colors=OI_ORANGE)
    ax2_r.set_ylim(0.92, 3.12)
    ax2.grid(True, alpha=0.6)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=7.5)

    fig.savefig(FIG_DIR / "fig1_shrinkage_paradox.png", dpi=300)
    plt.close(fig)


def plot_fig2_capture_profiles_and_dv(rt_data: dict) -> None:
    models = {m["name"]: m for m in rt_data["models"]}
    selected = [
        ("10_HonestTwoPillarActionable", "Two-Pillar Actionable", OI_GREEN, "-", 2.4),
        ("5_OvershootInflator", "Overshoot Inflator (4×)", OI_PURPLE, "-", 2.0),
        ("3_UnshrunkPureNoise", "Unshrunk Pure Noise", OI_GRAY, "--", 1.9),
        ("9_HonestOracleMean", "Oracle Mean (Bayes)", OI_BLUE, "-", 2.1),
        ("2_TinyShrunkEpsilon", "Tiny-Shrunk (0.05×)", OI_VERMILION, "-.", 2.2),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), constrained_layout=True)

    # Panel A: Threshold-free capture profile curves C(u | tau=1.0)
    for key, label, col, ls, lw in selected:
        cp = models[key]["capture_profile"]
        auc_val = cp["auc_layer_cake"]
        ax1.plot(
            cp["u_grid"],
            cp["curve"],
            color=col,
            linestyle=ls,
            linewidth=lw,
            label=f"{label} (AUC={auc_val:.3f})",
        )
    ax1.axvline(0.40, color="#9CA3AF", ls=":", lw=1.1)
    ax1.text(0.41, 0.72, "u=0.40\n(legacy slice)", fontsize=7.6, color="#4B5563")
    ax1.set_xlabel("Symmetric Capture Ratio Threshold $u$ ($X_t \\geq u$)")
    ax1.set_ylabel("Event Capture Probability $C(u \\mid |z_t| \\geq 1.0)$")
    ax1.set_title("A. Layer-Cake Capture Profiles (Zero Arbitrary Threshold)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-0.02, 0.80)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: Stacked 3-way DV decomposition (% returns at |z| >= 1.0)
    bar_models = [
        ("10_HonestTwoPillarActionable", "Two-Pillar\nActionable"),
        ("9_HonestOracleMean", "Oracle\nMean"),
        ("2_TinyShrunkEpsilon", "Tiny-Shrunk\n(0.05×)"),
        ("5_OvershootInflator", "Overshoot\n(4×)"),
        ("3_UnshrunkPureNoise", "Pure\nNoise"),
        ("4_AlwaysBullBias", "Always\nBull"),
    ]
    labels = [lbl for _, lbl in bar_models]
    cap = np.array([models[k]["metrics"]["dv_cap_event"] * 100.0 for k, _ in bar_models])
    tiny = np.array([models[k]["metrics"]["dv_tiny_event"] * 100.0 for k, _ in bar_models])
    over = np.array([models[k]["metrics"]["dv_over_event"] * 100.0 for k, _ in bar_models])
    x = np.arange(len(labels))
    w = 0.62

    ax2.bar(x, cap, width=w, color=OI_GREEN, label="$DV_{cap}$ (Real Capture)")
    ax2.bar(x, tiny, width=w, bottom=cap, color=OI_VERMILION, label="$DV_{tiny}$ (Shrinkage Illusion)")
    ax2.bar(x, over, width=w, bottom=cap + tiny, color=OI_PURPLE, label="$DV_{over}$ (Overshoot Excess)")

    totals = cap + tiny + over
    for xi, tot, ci in zip(x, totals, cap):
        share = (ci / tot * 100.0) if tot > 1e-9 else 0.0
        ax2.text(
            xi,
            tot + 0.06,
            f"{share:.0f}%\ncap",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=OI_DARK,
            fontweight="bold",
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylabel("Event-Conditioned Directional Value (% Return)")
    ax2.set_title("B. Exact 3-Way Decomposition of Blaskowitz–Herwartz DV")
    ax2.set_ylim(0, float(np.max(totals)) * 1.24)
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.savefig(FIG_DIR / "fig2_capture_profiles_and_dv_decomp.png", dpi=300)
    plt.close(fig)


def plot_fig3_dm_divergence(t1_data: dict) -> None:
    pb = t1_data["part_b_dm_divergence"]
    ts = np.array([r["T"] for r in pb], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)

    # Panel A: Mean |DM| vs T (O(sqrt(T)) divergence)
    ax1.plot(
        ts,
        [r["raw_dm_mean_abs"] for r in pb],
        color=OI_VERMILION,
        lw=2.3,
        marker="o",
        label="Naive MSE DM ($r_A=0.05$ vs $r_B=0.80$)",
    )
    ax1.plot(
        ts,
        [r["raw_dm_theoretical"] for r in pb],
        color=OI_DARK,
        lw=1.7,
        ls="--",
        label="Theoretical $O(\\sqrt{T})$ Bound",
    )
    ax1.plot(
        ts,
        [r["matched_dm_mean_abs"] for r in pb],
        color=OI_BLUE,
        lw=2.2,
        marker="s",
        label="Dispersion-Matched DM (Khuntia et al.)",
    )
    ax1.plot(
        ts,
        [r["cw_mean_abs"] for r in pb],
        color=OI_GREEN,
        lw=2.0,
        marker="^",
        label="Clark–West Nested Test (vs Zero)",
    )
    ax1.axhline(1.96, color="#9CA3AF", ls=":", lw=1.1, label="5% Critical Value (1.96)")
    ax1.set_xscale("log")
    ax1.set_xticks([100, 250, 500, 1000, 2500, 5000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Evaluation Sample Size $T$ (log scale)")
    ax1.set_ylabel("Mean Absolute Test Statistic $|t|$")
    ax1.set_title("A. Expected Test Statistic Under Zero Skill")
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel B: False-positive rejection rate at nominal 5%
    ax2.plot(
        ts,
        [r["raw_dm_fp_rate_5pct"] * 100.0 for r in pb],
        color=OI_VERMILION,
        lw=2.3,
        marker="o",
        label="Naive MSE DM (two-sided 5%)",
    )
    ax2.plot(
        ts,
        [r["matched_dm_fp_rate_5pct"] * 100.0 for r in pb],
        color=OI_BLUE,
        lw=2.2,
        marker="s",
        label="Dispersion-Matched DM (two-sided 5%)",
    )
    ax2.plot(
        ts,
        [r["cw_fp_rate_5pct"] * 100.0 for r in pb],
        color=OI_GREEN,
        lw=2.0,
        marker="^",
        label="Clark–West vs Zero (one-sided 5%)",
    )
    ax2.axhline(5.0, color="#6B7280", ls=":", lw=1.2, label="Nominal $\\alpha = 5\\%$ Size")
    ax2.set_xscale("log")
    ax2.set_xticks([100, 250, 500, 1000, 2500, 5000])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("Evaluation Sample Size $T$ (log scale)")
    ax2.set_ylabel("False-Positive Rejection Rate (%)")
    ax2.set_title("B. Empirical Type-I Error Under Zero Skill (300 reps)")
    ax2.set_ylim(-2, 106)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="center right", fontsize=8.2)

    fig.savefig(FIG_DIR / "fig3_dm_divergence_vs_T.png", dpi=300)
    plt.close(fig)


def plot_fig4_red_team_heatmap(rt_data: dict) -> None:
    legacy_cols = [
        ("MSE_DM", "MSE\n+DM"),
        ("MAE_DA", "MAE\n+DA"),
        ("EEDF_DV", "EEDF\nDV"),
        ("DispersionMatched_DM", "Disp.\nDM"),
        ("NaiveCapture_Only", "Naive\nCap"),
        ("SingleOffset_Sharpe", "1-Off\nSharpe"),
    ]
    abl_cols = [
        ("wo_P1_leakage", "w/o P1\nLeak"),
        ("wo_P2_proper", "w/o P2\nProper"),
        ("wo_P3_capture", "w/o P3\nDV Cap"),
        ("wo_P4_utility", "w/o P4\nUtil/PBO"),
        ("Full", "FULL\n4-Pillar"),
    ]
    models = rt_data["models"]
    n_rows = len(models)
    n_cols = len(legacy_cols) + len(abl_cols)

    # Encode 4 semantic states for crisp academic readability:
    # 0 = Good Reject (deceptive FAIL) -> light mint/green
    # 1 = Good Admit (honest PASS) -> deep green
    # 2 = False Negative / Missed (honest FAIL) -> amber
    # 3 = False Positive / Fooled (deceptive PASS) -> vermilion/red
    grid = np.zeros((n_rows, n_cols), dtype=int)
    text_mat = [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for i, m in enumerate(models):
        is_h = bool(m["is_honest"])
        for j, (k, _) in enumerate(legacy_cols):
            p = bool(m["legacy"][k]["passed"])
            if not is_h:
                grid[i, j] = 3 if p else 0
                text_mat[i][j] = "FOOLED" if p else "REJECT"
            else:
                grid[i, j] = 1 if p else 2
                text_mat[i][j] = "PASS" if p else "MISS"
        for jj, (k, _) in enumerate(abl_cols):
            j = len(legacy_cols) + jj
            p = bool(m["ablation"][k]["passed"])
            if not is_h:
                grid[i, j] = 3 if p else 0
                text_mat[i][j] = "SLIP" if p else "REJECT"
            else:
                grid[i, j] = 1 if p else 2
                text_mat[i][j] = "PASS" if p else "MISS"

    cmap = ListedColormap(["#E6F4EA", "#0F9D58", "#FDE68A", "#DC2626"])
    fig, ax = plt.subplots(figsize=(13.4, 7.6))
    fig.subplots_adjust(left=0.20, right=0.98, top=0.77, bottom=0.14)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto")

    for i in range(n_rows):
        for j in range(n_cols):
            state = grid[i, j]
            fg = "white" if state in (1, 3) else "#111827"
            fw = "bold" if state in (1, 3) or j == n_cols - 1 else "normal"
            ax.text(j, i, text_mat[i][j], ha="center", va="center", color=fg, fontsize=8.0, fontweight=fw)

    pretty_names = [
        m["name"].replace("_", " ", 1)
        .replace("OvershootActionable", "Overshoot Actionable (6×)")
        .replace("TinyActionable", "Tiny Actionable (0.05×)")
        .replace("HonestTwoPillarActionable", "Honest Two-Pillar")
        .replace("HonestOracleMean", "Honest Oracle Mean")
        .replace("MiscalibratedRiskCone", "Miscalibrated Risk Cone")
        .replace("SingleOffsetSnooper", "Single-Offset Snooper")
        .replace("SubtleLookaheadLeaker", "Subtle Lookahead Leaker")
        .replace("OvershootInflator", "Overshoot Inflator (4×)")
        .replace("AlwaysBullBias", "Always-Bull Bias")
        .replace("UnshrunkPureNoise", "Unshrunk Pure Noise")
        .replace("TinyShrunkEpsilon", "Tiny-Shrunk (0.05×)")
        .replace("ConstantZero", "Constant Zero")
        for m in models
    ]
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(pretty_names, fontsize=9.2)
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([lbl for _, lbl in legacy_cols + abl_cols], fontsize=8.6)
    ax.xaxis.tick_top()

    # Cell borders and semantic group dividers
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False, top=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.axvline(len(legacy_cols) - 0.5, color=OI_DARK, lw=2.6)
    ax.axvline(n_cols - 1.5, color=OI_DARK, lw=2.2)
    ax.axhline(7.5, color=OI_DARK, lw=2.2, ls="--")
    ax.axhline(9.5, color=OI_DARK, lw=2.2, ls="--")
    fig.subplots_adjust(left=0.22, right=0.98, top=0.77, bottom=0.13)

    ax.text(2.5, 1.13, "Legacy Single-Axis Protocols", ha="center", va="center", fontsize=10.0, fontweight="bold", color=OI_DARK, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(7.5, 1.13, "Leave-One-Pillar-Out Ablations", ha="center", va="center", fontsize=10.0, fontweight="bold", color=OI_DARK, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text(10.0, 1.13, "Proposed", ha="center", va="center", fontsize=10.0, fontweight="bold", color=OI_BLUE, transform=ax.get_xaxis_transform(), clip_on=False)

    legend_handles = [
        Patch(facecolor="#DC2626", edgecolor="white", label="Deceptive Model Admitted (False Positive / Hacked)"),
        Patch(facecolor="#E6F4EA", edgecolor="#9CA3AF", label="Deceptive Model Correctly Rejected"),
        Patch(facecolor="#0F9D58", edgecolor="white", label="Honest Model Correctly Admitted"),
        Patch(facecolor="#FDE68A", edgecolor="#9CA3AF", label="Honest Model Falsely Rejected (Proposition 1 Trap)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=8.8)

    fig.suptitle("Adversarial Red-Team Evaluation & Leave-One-Pillar-Out Ablation Matrix", fontsize=13.0, fontweight="bold", y=0.95)
    fig.savefig(FIG_DIR / "fig4_red_team_ablation_heatmap.png", dpi=300)
    plt.close(fig)


def main() -> int:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t1_data = json.loads((OUT_DIR / "theorem1_monte_carlo.json").read_text(encoding="utf-8"))
    rt_data = json.loads((OUT_DIR / "red_team_ablation.json").read_text(encoding="utf-8"))

    plot_fig1_shrinkage_paradox(t1_data)
    plot_fig2_capture_profiles_and_dv(rt_data)
    plot_fig3_dm_divergence(t1_data)
    plot_fig4_red_team_heatmap(rt_data)
    print(f"Generated 4 publication figures in {FIG_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
