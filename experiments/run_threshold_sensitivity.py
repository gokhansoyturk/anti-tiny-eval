"""Threshold sensitivity audit (+/-10%, +/-20%) for ProtocolConfig P2-P4 gates.

Tests whether the 12-model red-team separation (0/10 deceptive, 2/2 honest,
exact pillar necessity) and the 168-run real-market selectivity remain stable
under uniform +/-10% and +/-20% perturbations of all configurable P2-P4 thresholds.

Outputs:
  - outputs/threshold_sensitivity.json
  - outputs/table12_threshold_sensitivity.md / .tex
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_tiny_eval import (  # noqa: E402
    ProtocolConfig,
    build_red_team_suite,
    evaluate_four_pillar_protocol,
    run_protocol_ablation,
    simulate_red_team_dgp,
)


def _perturbed_config(delta: float) -> ProtocolConfig:
    """Scale configurable P2-P4 margins around defaults.

    delta < 0 -> LOOSER gates (easier to pass)
    delta > 0 -> STRICTER gates (harder to pass)
    """
    base = ProtocolConfig()
    # delta in [-0.20, +0.20]; clamp strictly valid probability/ratio ranges
    return ProtocolConfig(
        pi80_low=max(0.50, base.pi80_low + 0.05 * (delta / 0.20)),
        pi80_high=min(0.98, base.pi80_high - 0.04 * (delta / 0.20)),
        min_crps_skill=base.min_crps_skill * (1.0 - delta),
        min_balanced_da=0.45 + (base.min_balanced_da - 0.45) * (1.0 + delta),
        max_mae_vs_zero_uncond=1.0 + (base.max_mae_vs_zero_uncond - 1.0) * (1.0 - delta),
        min_corr=base.min_corr * (1.0 + delta),
        max_cw_p_uncond=base.max_cw_p_uncond * (1.0 - delta),
        max_cw_p_actionable=base.max_cw_p_actionable * (1.0 - delta),
        actionable_min_dv_capture_share=base.actionable_min_dv_capture_share * (1.0 + delta),
        actionable_max_dv_tiny_share=base.actionable_max_dv_tiny_share * (1.0 - delta),
        max_dv_overshoot_share=base.max_dv_overshoot_share * (1.0 - delta),
        actionable_min_auc_cap=base.actionable_min_auc_cap * (1.0 + delta),
        uncond_min_mz_beta=base.uncond_min_mz_beta * (1.0 + delta),
        uncond_max_mz_beta=base.uncond_max_mz_beta * (1.0 - delta),
        uncond_min_disp_per_corr=base.uncond_min_disp_per_corr * (1.0 + delta),
        max_dispersion_ratio=base.max_dispersion_ratio * (1.0 - delta),
        min_mean_net_sharpe=base.min_mean_net_sharpe * (1.0 + delta),
        min_offset_net_sharpe=base.min_offset_net_sharpe * (1.0 - delta),
        min_dsr=base.min_dsr * (1.0 + delta),
        max_cscv_pbo=base.max_cscv_pbo * (1.0 - delta),
    )


def _eval_real_metrics_under_cfg(m: dict[str, Any], cfg: ProtocolConfig) -> bool:
    """Re-apply ProtocolConfig thresholds to cached per-run real-market metrics."""
    # P1: exact zero leakage on all 168 cached runs
    if m["mutant_max_diff"] > cfg.mutant_atol or m["batch_max_diff"] > cfg.batch_atol:
        return False
    # P2
    if m["q_crossing"] > cfg.max_q_crossing:
        return False
    if m["pi80_coverage"] < cfg.pi80_low or m["pi80_coverage"] > cfg.pi80_high:
        return False
    if m.get("crps_skill") is not None and m["crps_skill"] < cfg.min_crps_skill:
        return False
    if m.get("cc_p") is not None and m["cc_p"] < cfg.min_cc_p:
        return False
    if m["balanced_da"] < cfg.min_balanced_da:
        return False
    if 0.25 <= m["actual_pos_rate"] <= 0.75 and (m["pred_pos_rate"] < 0.08 or m["pred_pos_rate"] > 0.92):
        return False
    if m["target_mode"] == "unconditional":
        if m["mae_vs_zero"] > cfg.max_mae_vs_zero_uncond or m["corr"] <= cfg.min_corr:
            return False
        if not (m["cw_p"] < cfg.max_cw_p_uncond or m["crps_skill"] > 0.005):
            return False
    else:
        if (m.get("brier_skill") is not None and m["brier_skill"] <= 0.0) or m["corr"] <= cfg.min_corr:
            return False
        if not (m["cw_p"] < cfg.max_cw_p_actionable or m["crps_skill"] >= 0.0):
            return False
    # P3
    if m["target_mode"] == "actionable":
        if (
            m["dv_capture_share"] < cfg.actionable_min_dv_capture_share
            or m["dv_tiny_illusion_share"] > cfg.actionable_max_dv_tiny_share
            or m["dv_overshoot_share"] > cfg.max_dv_overshoot_share
            or m["auc_cap_event"] < cfg.actionable_min_auc_cap
        ):
            return False
    else:
        min_disp = cfg.uncond_min_disp_per_corr * max(m["corr"], cfg.uncond_corr_floor)
        if (
            m["corr"] <= cfg.min_corr
            or not (cfg.uncond_min_mz_beta <= m["mz_beta"] <= cfg.uncond_max_mz_beta)
            or m["dispersion_ratio"] < min_disp
            or m["dv_overshoot_share"] > cfg.max_dv_overshoot_share
            or m["dispersion_ratio"] > cfg.max_dispersion_ratio
        ):
            return False
    # P4
    if m["mean_net_sharpe"] < cfg.min_mean_net_sharpe or m["min_offset_net_sharpe"] <= cfg.min_offset_net_sharpe:
        return False
    if not m["two_half_both_positive"]:
        return False
    if m["n_trials"] > 1 and m.get("dsr") is not None and m["dsr"] < cfg.min_dsr:
        return False
    if m.get("cscv_pbo") is not None and m["cscv_pbo"] > cfg.max_cscv_pbo:
        return False
    return True


def main() -> int:
    dgp = simulate_red_team_dgp(n_days=2400, horizon=5, r2_weekly=0.055, seed=2026)
    suite = build_red_team_suite(dgp, seed=2026, cost_bps=4.0)
    ca = json.loads((OUT_DIR / "cross_asset_benchmark.json").read_text(encoding="utf-8"))

    levels = [(-0.20, "-20% (looser)"), (-0.10, "-10%"), (0.0, "Default (0%)"), (0.10, "+10%"), (0.20, "+20% (stricter)")]
    rows: list[dict[str, Any]] = []
    for delta, label in levels:
        cfg = _perturbed_config(delta)
        dec_acc = 0
        hon_acc = 0
        wo_p3 = 0
        for b in suite:
            is_h = b.name.startswith(("9_", "10_"))
            res = evaluate_four_pillar_protocol(b, config=cfg)
            abls = run_protocol_ablation(b, config=cfg)
            if is_h:
                hon_acc += int(res.passed)
            else:
                dec_acc += int(res.passed)
                wo_p3 += int(abls["wo_P3_capture"].passed)

        real_pass = 0
        h20_pass = 0
        spy_btc_pass = 0
        for run in ca["runs"]:
            for mname, md in run["models"].items():
                ok = _eval_real_metrics_under_cfg(md["metrics"], cfg)
                if ok:
                    real_pass += 1
                    if run["horizon"] == 20:
                        h20_pass += 1
                    if run["ticker"] in ("SPY", "BTC-USD"):
                        spy_btc_pass += 1

        rows.append(
            {
                "delta": delta,
                "label": label,
                "rt_deceptive_accepted": dec_acc,
                "rt_honest_accepted": hon_acc,
                "rt_wo_p3_slipped": wo_p3,
                "real_full_pass_168": real_pass,
                "real_h20_pass_56": h20_pass,
                "real_spy_btc_pass": spy_btc_pass,
            }
        )

    payload = {"levels": rows}
    (OUT_DIR / "threshold_sensitivity.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Table 12 — Protocol Threshold Sensitivity Audit (`±10%`, `±20%` Uniform Margin Perturbation)",
        "",
        "| Perturbation | Red-Team Deceptive (/10) | Red-Team Honest (/2) | w/o P3 Slipped (/10) | Real 4P (/168) | H=20D (/56) | SPY/BTC Share |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Uniform $\pm 10\%$ and $\pm 20\%$ sensitivity audit of all 20 continuous P2--P4 margin thresholds (holding structural monotonicity, significance, sign-collapse, and zero-skill boundaries fixed) across the 12-model red-team suite and all 168 real-market evaluations ($N_{\text{trials}}=8$). Negative perturbations loosen margins; positive tighten them.}",
        r"\label{tab:threshold_sensitivity}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Margin Shift & RT Dec.\ (/10) & RT Hon.\ (/2) & w/o P3 (/10) & Real 4P (/168) & $H=20$D (/56) & SPY/BTC (/Pass) \\",
        r"\midrule",
    ]
    for r in rows:
        pct_sb = f"{r['real_spy_btc_pass']}/{r['real_full_pass_168']}" if r["real_full_pass_168"] > 0 else "0/0"
        md.append(
            f"| {r['label']} | {r['rt_deceptive_accepted']}/10 | {r['rt_honest_accepted']}/2 | "
            f"{r['rt_wo_p3_slipped']}/10 | {r['real_full_pass_168']}/168 | {r['real_h20_pass_56']}/56 | {pct_sb} |"
        )
        lbl_tex = r["label"].replace("%", r"\%")
        tex.append(
            f"{lbl_tex} & \\textbf{{{r['rt_deceptive_accepted']}/10}} & \\textbf{{{r['rt_honest_accepted']}/2}} & "
            f"{r['rt_wo_p3_slipped']}/10 & {r['real_full_pass_168']}/168 & {r['real_h20_pass_56']}/56 & {pct_sb} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (OUT_DIR / "table12_threshold_sensitivity.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT_DIR / "table12_threshold_sensitivity.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print("Threshold sensitivity results:", flush=True)
    for r in rows:
        print(" ", r, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
