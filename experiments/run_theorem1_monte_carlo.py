"""Reproducible Monte Carlo suite: Theorem 1, Khuntia DM divergence, and alpha-sweep.

Outputs:
  - outputs/theorem1_monte_carlo.json
  - outputs/table_theorem1_and_alpha.md
  - outputs/table_theorem1_and_alpha.tex
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_tiny_eval import (  # noqa: E402
    dv_decomposition_metrics,
    lins_concordance_correlation,
    multi_offset_strategy_metrics,
    simulate_gaussian_signal_dgp,
    simulate_red_team_dgp,
    theorem1_gaussian_analytical,
)
from anti_tiny_eval.proper_scoring import dispersion_matched_dm_test  # noqa: E402


def run_part_a_theorem1(
    r2_grid: tuple[float, ...] = (0.00, 0.01, 0.04, 0.10, 0.25),
    z_target: float = 2.0,
    half_band: float = 0.08,
    n_draw: int = 1_000_000,
    seed: int = 42,
) -> list[dict]:
    """Verify Theorem 1 (Oracle Mean) & Proposition 1 (Noise) vs Two-Pillar Conditional."""
    rows: list[dict] = []
    sigma_y = 0.03
    for idx, r2 in enumerate(r2_grid):
        ana = theorem1_gaussian_analytical(
            r2=r2,
            z_abs=z_target,
            u_low=0.40,
            u_high=2.00,
            tiny_cut=0.25,
            noise_dispersion_r=1.0,
        )
        dgp = simulate_gaussian_signal_dgp(
            n=n_draw, r2=r2, sigma_y=sigma_y, drift=0.0, seed=seed + idx
        )
        rng = np.random.default_rng(seed + 100 + idx)
        y = dgp["y"]
        mu = dgp["mu_oracle"]
        p_pos = dgp["p_pos_oracle"]
        th_pos = dgp["theta_pos_oracle"]
        th_neg = dgp["theta_neg_oracle"]
        y_act = np.where(p_pos >= 0.5, th_pos, th_neg)

        z = np.abs(y) / sigma_y
        band = (z >= z_target - half_band) & (z <= z_target + half_band)
        yb = y[band]
        mub = mu[band]
        act_b = y_act[band]
        noise_full = rng.normal(0.0, sigma_y, size=len(yb))
        noise_tiny = rng.normal(0.0, 0.05 * sigma_y, size=len(yb))

        m_oracle = dv_decomposition_metrics(yb, mub)
        m_noise = dv_decomposition_metrics(yb, noise_full)
        m_tiny_n = dv_decomposition_metrics(yb, noise_tiny)
        m_act = dv_decomposition_metrics(yb, act_b)

        rows.append(
            {
                "r2": float(r2),
                "n_slice": int(np.sum(band)),
                "z_target": float(z_target),
                "oracle_ana_rh40": round(ana["oracle_real_hit_prob"], 6),
                "oracle_mc_rh40": round(m_oracle["event"]["legacy_real_hit_40"], 6),
                "oracle_ana_tiny": round(ana["oracle_tiny_false_hit_prob"], 6),
                "oracle_mc_tiny": round(m_oracle["event"]["legacy_tiny_false_hit"], 6),
                "oracle_ana_exp_x": round(ana["oracle_expected_x"], 6),
                "oracle_mc_exp_x": round(m_oracle["event"]["auc_cap"], 6),
                "oracle_dv_cap_share": round(m_oracle["event"]["dv_capture_share"], 6),
                "oracle_dv_tiny_share": round(m_oracle["event"]["dv_tiny_illusion_share"], 6),
                "oracle_dv_over_share": round(m_oracle["event"]["dv_overshoot_share"], 6),
                "noise_ana_rh40": round(ana["noise_real_hit_prob"], 6),
                "noise_mc_rh40": round(m_noise["event"]["legacy_real_hit_40"], 6),
                "noise_ana_tiny": round(ana["noise_tiny_false_hit_prob"], 6),
                "noise_mc_tiny": round(m_noise["event"]["legacy_tiny_false_hit"], 6),
                "noise_ana_exp_x": round(ana["noise_expected_x"], 6),
                "noise_mc_exp_x": round(m_noise["event"]["auc_cap"], 6),
                "tiny_noise_mc_rh40": round(m_tiny_n["event"]["legacy_real_hit_40"], 6),
                "tiny_noise_mc_tiny": round(m_tiny_n["event"]["legacy_tiny_false_hit"], 6),
                "tiny_noise_dv_tiny_share": round(m_tiny_n["event"]["dv_tiny_illusion_share"], 6),
                "two_pillar_mc_rh40": round(m_act["event"]["legacy_real_hit_40"], 6),
                "two_pillar_mc_tiny": round(m_act["event"]["legacy_tiny_false_hit"], 6),
                "two_pillar_mc_exp_x": round(m_act["event"]["auc_cap"], 6),
                "two_pillar_dv_cap_share": round(m_act["event"]["dv_capture_share"], 6),
                "two_pillar_dv_tiny_share": round(m_act["event"]["dv_tiny_illusion_share"], 6),
                "two_pillar_dv_over_share": round(m_act["event"]["dv_overshoot_share"], 6),
            }
        )
    return rows


def run_part_b_dm_divergence(
    t_grid: tuple[int, ...] = (100, 250, 500, 1000, 2500, 5000),
    n_reps: int = 300,
    r_a: float = 0.05,
    r_b: float = 0.80,
    sigma_y: float = 0.03,
    seed: int = 777,
) -> list[dict]:
    """Demonstrate O(sqrt(T)) divergence of standard DM vs Dispersion-Matched DM & Clark-West."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    crit = float(stats.norm.ppf(0.975))  # two-sided 5%
    cw_crit = float(stats.norm.ppf(0.95))  # one-sided 5%

    for t_len in t_grid:
        # Vectorized replications: shape (n_reps, t_len)
        y = rng.normal(0.0, sigma_y, size=(n_reps, t_len))
        fa = rng.normal(0.0, r_a * sigma_y, size=(n_reps, t_len))
        fb = rng.normal(0.0, r_b * sigma_y, size=(n_reps, t_len))

        # 1. Standard MSE DM test: d = (y - fb)^2 - (y - fa)^2 (positive => A beats B)
        d_raw = (y - fb) ** 2 - (y - fa) ** 2
        dm_raw = np.mean(d_raw, axis=1) / (
            np.std(d_raw, axis=1, ddof=1) / math.sqrt(t_len) + 1e-18
        )

        # 2. Dispersion-Matched DM (Khuntia et al. 2026)
        mu_y = np.mean(y, axis=1, keepdims=True)
        sd_y = np.std(y, axis=1, keepdims=True)
        fa_m = mu_y + (fa - np.mean(fa, axis=1, keepdims=True)) * (
            sd_y / (np.std(fa, axis=1, keepdims=True) + 1e-18)
        )
        fb_m = mu_y + (fb - np.mean(fb, axis=1, keepdims=True)) * (
            sd_y / (np.std(fb, axis=1, keepdims=True) + 1e-18)
        )
        d_match = (y - fb_m) ** 2 - (y - fa_m) ** 2
        dm_match = np.mean(d_match, axis=1) / (
            np.std(d_match, axis=1, ddof=1) / math.sqrt(t_len) + 1e-18
        )

        # 3. Clark-West test of model A vs zero benchmark: f = e0^2 - (ea^2 - fa^2) = 2*y*fa
        f_cw = 2.0 * y * fa
        cw_stat = np.mean(f_cw, axis=1) / (
            np.std(f_cw, axis=1, ddof=1) / math.sqrt(t_len) + 1e-18
        )

        # Theoretical expectation of E[DM_raw] under independent Gaussian zero-skill
        # d = (r_b^2 - r_a^2) sigma^2 + cross terms; analytical approximation via variance
        diff_r2 = r_b ** 2 - r_a ** 2
        var_d_over_sig4 = 2.0 * (r_b ** 4 + r_a ** 4) + 4.0 * (r_b ** 2 + r_a ** 2)
        theo_dm = math.sqrt(t_len) * diff_r2 / math.sqrt(var_d_over_sig4)

        rows.append(
            {
                "T": int(t_len),
                "n_reps": int(n_reps),
                "r_a": r_a,
                "r_b": r_b,
                "raw_dm_mean_abs": round(float(np.mean(np.abs(dm_raw))), 4),
                "raw_dm_mean_signed": round(float(np.mean(dm_raw)), 4),
                "raw_dm_theoretical": round(float(theo_dm), 4),
                "raw_dm_fp_rate_5pct": round(float(np.mean(np.abs(dm_raw) > crit)), 4),
                "matched_dm_mean_abs": round(float(np.mean(np.abs(dm_match))), 4),
                "matched_dm_fp_rate_5pct": round(float(np.mean(np.abs(dm_match) > crit)), 4),
                "cw_mean_abs": round(float(np.mean(np.abs(cw_stat))), 4),
                "cw_fp_rate_5pct": round(float(np.mean(cw_stat > cw_crit)), 4),
            }
        )
    return rows


def run_part_c_alpha_sweep(
    alphas: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0),
    n_days: int = 2400,
    seed: int = 2026,
) -> list[dict]:
    """Sweep forecast scaling multiplier alpha on GARCH-Student-t H=5 series."""
    dgp = simulate_red_team_dgp(n_days=n_days, horizon=5, r2_weekly=0.055, seed=seed)
    y = dgp["y"]
    mu = dgp["mu_oracle"]
    sigma = dgp["sigma_causal"]
    mae_zero = float(np.mean(np.abs(y)))
    mse_zero = float(np.mean(y ** 2))
    rows: list[dict] = []

    for alpha in alphas:
        yhat = float(alpha) * mu
        dv = dv_decomposition_metrics(y, yhat, sigma=sigma, tau=1.0, tau_big=1.2)
        mo = multi_offset_strategy_metrics(y, yhat, sigma, horizon=5, cost_bps=4.0)
        dm_m = dispersion_matched_dm_test(y, np.zeros_like(y), yhat, nlags=4)
        ccc = lins_concordance_correlation(y, yhat)
        mae_r = float(np.mean(np.abs(y - yhat)) / mae_zero)
        mse_r = float(np.mean((y - yhat) ** 2) / mse_zero)

        rows.append(
            {
                "alpha": float(alpha),
                "mae_vs_zero": round(mae_r, 4),
                "mse_vs_zero": round(mse_r, 4),
                "da_uncond": round(dv["unconditional"]["da"], 4),
                "da_event": round(dv["event"]["da"], 4),
                "dv_total_event_pct": round(dv["event"]["dv_total"] * 100.0, 4),
                "dv_cap_event_pct": round(dv["event"]["dv_cap"] * 100.0, 4),
                "dv_tiny_event_pct": round(dv["event"]["dv_tiny"] * 100.0, 4),
                "dv_over_event_pct": round(dv["event"]["dv_over"] * 100.0, 4),
                "dv_capture_share": round(dv["event"]["dv_capture_share"], 4),
                "dv_tiny_illusion_share": round(dv["event"]["dv_tiny_illusion_share"], 4),
                "dv_overshoot_share": round(dv["event"]["dv_overshoot_share"], 4),
                "auc_cap_event": round(dv["event"]["auc_cap"], 4),
                "cmdv_event_pct": round(dv["event"]["cmdv"] * 100.0, 4),
                "legacy_real_hit_40": round(dv["event"]["legacy_real_hit_40"], 4),
                "legacy_tiny_false_hit": round(dv["big"]["legacy_tiny_false_hit"], 4),
                "mz_beta": round(dv["mz_beta"], 4),
                "dispersion_ratio": round(dv["dispersion_ratio"], 4),
                "ccc": round(ccc, 4),
                "dm_matched_stat": round(float(dm_m["dm_stat"]), 4),
                "mean_net_sharpe": round(mo["mean_net_sharpe"], 4),
                "shrinkage_regime": dv["shrinkage_regime"],
            }
        )
    return rows


def _write_markdown_tables(part_a: list[dict], part_b: list[dict], part_c: list[dict]) -> str:
    lines = [
        "# Theorem 1, DM Divergence & Alpha-Sweep Tables",
        "",
        "## Part A — Theorem 1 & Proposition 1 Verification (|z| ≈ 2.0, n = 1,000,000)",
        "",
        "| R² | n_slice | Oracle RH40 (Ana/MC) | Oracle TinyFH (Ana/MC) | Noise r=1 RH40 (Ana/MC) | Noise r=1 TinyFH (Ana/MC) | Two-Pillar RH40 | Two-Pillar TinyFH | Oracle E[X] | Two-Pillar E[X] |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in part_a:
        lines.append(
            f"| {r['r2']:.2f} | {r['n_slice']} "
            f"| {r['oracle_ana_rh40']*100:.2f}% / {r['oracle_mc_rh40']*100:.2f}% "
            f"| {r['oracle_ana_tiny']*100:.2f}% / {r['oracle_mc_tiny']*100:.2f}% "
            f"| {r['noise_ana_rh40']*100:.2f}% / {r['noise_mc_rh40']*100:.2f}% "
            f"| {r['noise_ana_tiny']*100:.2f}% / {r['noise_mc_tiny']*100:.2f}% "
            f"| {r['two_pillar_mc_rh40']*100:.2f}% "
            f"| {r['two_pillar_mc_tiny']*100:.2f}% "
            f"| {r['oracle_mc_exp_x']:.3f} "
            f"| {r['two_pillar_mc_exp_x']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Part B — Zero-Skill DM Divergence vs Sample Size T (r_A = 0.05 vs r_B = 0.80, 300 reps)",
            "",
            "| T | Raw DM mean|t| | Raw DM theo | Raw DM FP (5%) | Disp-Matched DM mean|t| | Disp-Matched FP (5%) | Clark-West FP (5%) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in part_b:
        lines.append(
            f"| {r['T']} | {r['raw_dm_mean_abs']:.2f} | {r['raw_dm_theoretical']:.2f} "
            f"| {r['raw_dm_fp_rate_5pct']*100:.1f}% | {r['matched_dm_mean_abs']:.2f} "
            f"| {r['matched_dm_fp_rate_5pct']*100:.1f}% | {r['cw_fp_rate_5pct']*100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Part C — Forecast Scaling Multiplier α Sweep (GARCH-Student-t H=5, τ = 1.0σ)",
            "",
            "| α | MAE/Zero | MSE/Zero | DA_evt | DV_tot% | Cap Sh | Tiny Sh | Over Sh | AUC_cap | MZ β | CCC | Net Sh4 | Regime |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
        ]
    )
    for r in part_c:
        lines.append(
            f"| {r['alpha']:.2f} | {r['mae_vs_zero']:.3f} | {r['mse_vs_zero']:.3f} "
            f"| {r['da_event']:.3f} | {r['dv_total_event_pct']:.3f} "
            f"| {r['dv_capture_share']:.3f} | {r['dv_tiny_illusion_share']:.3f} "
            f"| {r['dv_overshoot_share']:.3f} | {r['auc_cap_event']:.3f} "
            f"| {r['mz_beta']:.2f} | {r['ccc']:.3f} | {r['mean_net_sharpe']:.3f} "
            f"| {r['shrinkage_regime']} |"
        )
    return "\n".join(lines) + "\n"


def _write_latex_tables(part_a: list[dict], part_b: list[dict], part_c: list[dict]) -> str:
    lines = [
        "% Auto-generated by experiments/run_theorem1_monte_carlo.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Proposition 1 (Oracle Shrinkage Trap) and Proposition 2 (Noise-Inflation Exploit) at $|z| \\approx 2.0$.}",
        "\\label{tab:theorem1}",
        "\\begin{tabular}{rrrrrrr}",
        "\\toprule",
        "$R^2$ & Oracle RH40 (Ana/MC) & Oracle TinyFH (Ana/MC) & Noise RH40 (Ana/MC) & Noise TinyFH (Ana/MC) & Two-Pillar RH40 & Two-Pillar TinyFH \\\\",
        "\\midrule",
    ]
    for r in part_a:
        lines.append(
            f"{r['r2']:.2f} & {r['oracle_ana_rh40']*100:.2f}\\% / {r['oracle_mc_rh40']*100:.2f}\\% "
            f"& {r['oracle_ana_tiny']*100:.2f}\\% / {r['oracle_mc_tiny']*100:.2f}\\% "
            f"& {r['noise_ana_rh40']*100:.2f}\\% / {r['noise_mc_rh40']*100:.2f}\\% "
            f"& {r['noise_ana_tiny']*100:.2f}\\% / {r['noise_mc_tiny']*100:.2f}\\% "
            f"& {r['two_pillar_mc_rh40']*100:.2f}\\% & {r['two_pillar_mc_tiny']*100:.2f}\\% \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    lines.extend(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Zero-skill Diebold--Mariano divergence ($r_A=0.05$ vs.\\ $r_B=0.80$, 300 reps per $T$).}",
            "\\label{tab:dm_divergence}",
            "\\begin{tabular}{rrrrrr}",
            "\\toprule",
            "$T$ & Raw DM $|t|$ & Theo. $|t|$ & Raw FP (5\\%) & Matched FP (5\\%) & Clark--West FP (5\\%) \\\\",
            "\\midrule",
        ]
    )
    for r in part_b:
        lines.append(
            f"{r['T']} & {r['raw_dm_mean_abs']:.2f} & {r['raw_dm_theoretical']:.2f} "
            f"& {r['raw_dm_fp_rate_5pct']*100:.1f}\\% & {r['matched_dm_fp_rate_5pct']*100:.1f}\\% "
            f"& {r['cw_fp_rate_5pct']*100:.1f}\\% \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    lines.extend(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Scaling multiplier $\\alpha$ sweep on GARCH(1,1)--Student-$t$ $H=5$ returns ($\\tau = 1.0\\sigma$).}",
            "\\label{tab:alpha_sweep}",
            "\\begin{tabular}{rrrrrrrrr}",
            "\\toprule",
            "$\\alpha$ & MAE/0 & DV$_{\\text{tot}}$\\% & Cap Sh. & Tiny Sh. & Over Sh. & AUC$_{\\text{cap}}$ & MZ $\\beta$ & Net Sh4 \\\\",
            "\\midrule",
        ]
    )
    for r in part_c:
        lines.append(
            f"{r['alpha']:.2f} & {r['mae_vs_zero']:.3f} & {r['dv_total_event_pct']:.3f} "
            f"& {r['dv_capture_share']:.3f} & {r['dv_tiny_illusion_share']:.3f} "
            f"& {r['dv_overshoot_share']:.3f} & {r['auc_cap_event']:.3f} "
            f"& {r['mz_beta']:.2f} & {r['mean_net_sharpe']:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Part A: Theorem 1 & Proposition 1 analytical vs MC...", flush=True)
    part_a = run_part_a_theorem1()
    print("Running Part B: Khuntia et al. DM divergence vs T...", flush=True)
    part_b = run_part_b_dm_divergence()
    print("Running Part C: Scaling multiplier alpha sweep...", flush=True)
    part_c = run_part_c_alpha_sweep()

    payload = {
        "metadata": {
            "seed": 42,
            "part_a_n_draw": 1_000_000,
            "part_a_z_target": 2.0,
            "part_b_n_reps": 300,
            "part_c_n_days": 2400,
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "part_a_theorem1": part_a,
        "part_b_dm_divergence": part_b,
        "part_c_alpha_sweep": part_c,
    }
    (OUT_DIR / "theorem1_monte_carlo.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "table_theorem1_and_alpha.md").write_text(
        _write_markdown_tables(part_a, part_b, part_c), encoding="utf-8"
    )
    (OUT_DIR / "table_theorem1_and_alpha.tex").write_text(
        _write_latex_tables(part_a, part_b, part_c), encoding="utf-8"
    )
    print(f"Done in {time.perf_counter() - t0:.2f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
