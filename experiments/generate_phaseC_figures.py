"""Render Figure 11 (v2): Panel Block-Bootstrap 95% CIs, Scale Baselines & 4-Lens 90% MCS."""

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

OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_GRAY = "#6B7280"
OI_DARK = "#1F2937"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "grid.color": "#D1D5DB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def main() -> int:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads((OUT_DIR / "bootstrap_ci_and_mcs.json").read_text(encoding="utf-8"))
    rows = data["summary_rows"]
    bl = data["metadata"]["primary_block_len"]

    labels = [
        r["model"]
        .replace("_Safe", "")
        .replace("Chronos3_", "C3-")
        .replace("Chronos2", "C2")
        .replace("TimesFM25", "TFM2.5")
        .replace("_Conditional", " Cond.")
        .replace("0.8sig", "0.8σ")
        .replace("1.0sig", "1.0σ")
        .replace("_", " ")
        for r in rows
    ]
    n = len(rows)
    y_pos = np.arange(n)[::-1]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.08, 1.15]}, constrained_layout=True
    )

    for r, yp in zip(rows, y_pos):
        val = r["dv_cap_share"]
        lo, hi = r["dv_cap_ci95"]
        if r.get("is_scale_baseline"):
            col = OI_GRAY
        elif "TwoPillar" in r["model"]:
            col = OI_GREEN
        elif "TimesFM" in r["model"]:
            col = OI_PURPLE
        elif "Chronos" in r["model"]:
            col = OI_BLUE
        else:
            col = OI_ORANGE
        ax1.errorbar(
            val, yp, xerr=[[val - lo], [hi - val]],
            fmt="o", color=col, ecolor=col, elinewidth=2.1, capsize=3.8, markersize=6.8, zorder=5,
        )
        txt_x = hi + 0.015 if hi < 0.48 else lo - 0.015
        ha = "left" if hi < 0.48 else "right"
        ax1.text(txt_x, yp, f"{val:.3f} [{lo:.3f}, {hi:.3f}]", va="center", ha=ha, fontsize=7.1, color=OI_DARK)

    ax1.axhline(3.5, color=OI_DARK, ls="--", lw=1.1, alpha=0.65)
    mae_val = next(r["dv_cap_share"] for r in rows if r["model"] == "LGBM_MAE")
    ax1.axvline(mae_val, color=OI_GRAY, ls=":", lw=1.2, label=f"LGBM MAE ({mae_val:.3f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.set_xlabel("Pooled DV Capture Share ($DV_{cap}/DV$, $\\tau=1.0\\sigma$)")
    ax1.set_title(f"A. Panel Block-Bootstrap 95% CIs ($B=1{{,}}000, L={bl}$)")
    ax1.set_xlim(0.02, 0.69)
    ax1.grid(True, axis="x", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    # Panel B: 3-lens full-panel MCS (CRPS, FZ0 common, -DV_cap_z) + native-tail FZ0 indicator
    mat_in = np.zeros((n, 4), dtype=np.float64)
    for r_i, r in enumerate(rows):
        mat_in[r_i, 0] = 1.0 if r["mcs90_crps_pooled"] else 0.0
        mat_in[r_i, 1] = 1.0 if r["mcs90_fz0_com_pooled"] else 0.0
        nat_v = r["mcs90_fz0_nat_pooled"]
        mat_in[r_i, 2] = 0.5 if nat_v is None else (1.0 if nat_v else 0.0)
        mat_in[r_i, 3] = 1.0 if r["mcs90_cap_pooled"] else 0.0

    cmap = plt.matplotlib.colors.ListedColormap(["#FEE2E2", "#F3F4F6", "#BBF7D0"])
    ax2.imshow(mat_in, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for r_i, r in enumerate(rows):
        cells = [
            (r["mcs90_crps_pooled"], r["mcs90_crps_p"], r["mcs90_crps_assets"]),
            (r["mcs90_fz0_com_pooled"], r["mcs90_fz0_com_p"], r["mcs90_fz0_com_assets"]),
            (r["mcs90_fz0_nat_pooled"], r["mcs90_fz0_nat_p"], None),
            (r["mcs90_cap_pooled"], r["mcs90_cap_p"], r["mcs90_cap_assets"]),
        ]
        for c_i, (is_in, pv, cnt) in enumerate(cells):
            if is_in is None:
                ax2.text(c_i, r_i, "—", ha="center", va="center", fontsize=8.5, color="#6B7280")
            else:
                tag = "IN" if is_in else "OUT"
                col_t = "#065F46" if is_in else "#991B1B"
                txt = f"{tag} ({pv:.2f}; {cnt}/7)" if cnt is not None else f"{tag} ({pv:.2f})"
                ax2.text(c_i, r_i, txt, ha="center", va="center", fontsize=6.9, fontweight="bold" if is_in else "normal", color=col_t)

    ax2.axhline(9.5, color=OI_DARK, ls="--", lw=1.1, alpha=0.8)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["CRPS\n(Density)", "FZ0 (com)\n(All Models)", "FZ0 (nat)\n(Native/CQR)", "\u2212DV_cap,z\n(All; same Evt)"], fontsize=8.2)
    ax2.set_yticks(np.arange(n))
    ax2.set_yticklabels(labels, fontsize=8.1)
    ax2.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=1.6)
    ax2.tick_params(which="minor", length=0)
    ax2.set_title(f"B. Panel-Synchronized 90% MCS ($L={bl}$, 4 Lenses)")

    fig.savefig(FIG_DIR / "fig11_macro_mcs_and_tsfm2.png", dpi=300)
    plt.close(fig)
    print(f"Generated v2 fig11_macro_mcs_and_tsfm2.png in {FIG_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
