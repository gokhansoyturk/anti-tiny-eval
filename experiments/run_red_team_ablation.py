"""Reproducible 12-model adversarial red-team benchmark & pillar ablation runner.

Outputs:
  - outputs/red_team_ablation.json
  - outputs/table1_red_team_matrix.md / .tex
  - outputs/table2_pillar_ablation.md / .tex
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_tiny_eval import (  # noqa: E402
    ALL_PILLARS,
    build_red_team_suite,
    capture_profile_curve,
    evaluate_legacy_protocols,
    run_protocol_ablation,
    simulate_red_team_dgp,
)

LEGACY_KEYS = (
    "MSE_DM",
    "MAE_DA",
    "EEDF_DV",
    "DispersionMatched_DM",
    "NaiveCapture_Only",
    "SingleOffset_Sharpe",
)
ABLATION_KEYS = (
    "wo_P1_leakage",
    "wo_P2_proper",
    "wo_P3_capture",
    "wo_P4_utility",
    "Full",
)


def _clean_json(val):
    if isinstance(val, dict):
        return {k: _clean_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_json(v) for v in val]
    if isinstance(val, np.ndarray):
        return [round(float(x), 6) for x in val.tolist()]
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dgp = simulate_red_team_dgp(n_days=2400, horizon=5, r2_weekly=0.055, seed=2026)
    suite = build_red_team_suite(dgp, seed=2026, cost_bps=4.0)

    models_out: list[dict] = []
    u_grid = np.linspace(0.0, 1.0, 101)

    for b in suite:
        legacy = evaluate_legacy_protocols(b)
        abls = run_protocol_ablation(b)
        full_res = abls["Full"]
        prof = capture_profile_curve(b.y, b.yhat, sigma=b.sigma, tau=1.0, u_grid=u_grid)
        z_abs = np.abs(b.y) / np.maximum(b.sigma, 1e-6)
        m_z2 = (z_abs >= 1.8) & (z_abs <= 2.2)
        m_ev = z_abs >= 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            c_ratio = b.yhat / b.y
        rh40_z2 = float(np.mean((c_ratio[m_z2] >= 0.40) & (c_ratio[m_z2] <= 2.00))) if np.any(m_z2) else 0.0
        tiny_z2 = float(np.mean((c_ratio[m_z2] > 0.0) & (c_ratio[m_z2] < 0.25))) if np.any(m_z2) else 0.0
        rh40_ev = float(np.mean((c_ratio[m_ev] >= 0.40) & (c_ratio[m_ev] <= 2.00))) if np.any(m_ev) else 0.0
        tiny_ev = float(np.mean((c_ratio[m_ev] > 0.0) & (c_ratio[m_ev] < 0.25))) if np.any(m_ev) else 0.0

        models_out.append(
            {
                "name": b.name,
                "is_honest": bool(b.name.startswith(("9_", "10_"))),
                "target_mode": b.target_mode,
                "legacy": {k: legacy[k] for k in LEGACY_KEYS},
                "ablation": {
                    k: {
                        "passed": bool(abls[k].passed),
                        "pillar_passed": abls[k].pillar_passed,
                        "pillar_reasons": abls[k].pillar_reasons,
                    }
                    for k in ABLATION_KEYS
                },
                "metrics": {
                    **full_res.metrics,
                    "matched_z2_n": int(np.sum(m_z2)),
                    "legacy_real_hit_40_z2": rh40_z2,
                    "legacy_tiny_false_hit_z2": tiny_z2,
                    "legacy_real_hit_40_event": rh40_ev,
                    "legacy_tiny_false_hit_event": tiny_ev,
                },
                "capture_profile": {
                    "u_grid": prof["u_grid"],
                    "curve": prof["curve"],
                    "auc_layer_cake": prof["auc_layer_cake"],
                    "auc_trapezoid": prof["auc_trapezoid"],
                    "n_events": prof["n_events"],
                },
            }
        )

    # Programmatic separation assertions
    deceptive = [m for m in models_out if not m["is_honest"]]
    honest = [m for m in models_out if m["is_honest"]]
    assert len(deceptive) == 10 and len(honest) == 2

    legacy_fooled_counts = {
        k: sum(1 for m in deceptive if m["legacy"][k]["passed"]) for k in LEGACY_KEYS
    }
    ablation_fooled_counts = {
        k: sum(1 for m in deceptive if m["ablation"][k]["passed"]) for k in ABLATION_KEYS
    }
    honest_pass_counts = {
        **{k: sum(1 for m in honest if m["legacy"][k]["passed"]) for k in LEGACY_KEYS},
        **{k: sum(1 for m in honest if m["ablation"][k]["passed"]) for k in ABLATION_KEYS},
    }

    assert all(c >= 1 for c in legacy_fooled_counts.values()), legacy_fooled_counts
    assert ablation_fooled_counts["Full"] == 0, ablation_fooled_counts
    assert honest_pass_counts["Full"] == 2, honest_pass_counts
    for k in ("wo_P1_leakage", "wo_P2_proper", "wo_P3_capture", "wo_P4_utility"):
        assert ablation_fooled_counts[k] >= 1, (k, ablation_fooled_counts)

    # Write JSON
    payload = _clean_json(
        {
            "metadata": {
                "n_days": 2400,
                "horizon": 5,
                "target_r2_weekly": 0.055,
                "empirical_r2_weekly": dgp["empirical_r2"],
                "cost_bps": 4.0,
                "seed": 2026,
                "pillars": list(ALL_PILLARS),
                "runtime_sec": round(time.perf_counter() - t0, 2),
            },
            "summary": {
                "legacy_deceptive_accepted": legacy_fooled_counts,
                "ablation_deceptive_accepted": ablation_fooled_counts,
                "honest_accepted": honest_pass_counts,
            },
            "models": models_out,
        }
    )
    (OUT_DIR / "red_team_ablation.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # Table 1: Red-Team Matrix (Markdown + LaTeX)
    t1_md = [
        "# Table 1 — Adversarial Red-Team Matrix (10 Deceptive + 2 Honest Models)",
        "",
        f"DGP: GARCH(1,1) + Student-$t$ ($\\nu=5$), $N=2400$, $H=5$, empirical $R^2={dgp['empirical_r2']:.4f}$, cost $=4$ bp.",
        "",
        "| Model | MSE+DM | MAE+DA | EEDF DV | Disp-DM | NaiveCap | 1-Off Sh | **4-Pillar Full** | Cap Sh | Tiny Sh | Over Sh | MZ β | Net Sh4 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
    ]
    t1_tex = [
        "% Auto-generated by experiments/run_red_team_ablation.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Adversarial Red-Team Evaluation Matrix (10 deceptive models, 2 honest benchmarks; internal consistency unit test). \\checkmark\\ = admitted, $\\times$ = rejected.}",
        "\\label{tab:red_team}",
        "\\small",
        "\\begin{tabular}{lcccccccrrrr}",
        "\\toprule",
        "Model & MSE+DM & MAE+DA & EEDF & Disp-DM & NaiveCap & 1-Off Sh & \\textbf{Full 4P} & Cap Sh. & Tiny Sh. & MZ $\\beta$ & Net Sh4 \\\\",
        "\\midrule",
    ]
    for m in models_out:
        def _sym_md(b: bool) -> str:
            return "PASS" if b else "FAIL"
        def _sym_tex(b: bool) -> str:
            return "\\checkmark" if b else "$\\times$"

        met = m["metrics"]
        t1_md.append(
            f"| `{m['name']}` "
            + "".join(f"| {_sym_md(m['legacy'][k]['passed'])} " for k in LEGACY_KEYS)
            + f"| **{_sym_md(m['ablation']['Full']['passed'])}** "
            + f"| {met['dv_capture_share']:.3f} | {met['dv_tiny_illusion_share']:.3f} "
            + f"| {met['dv_overshoot_share']:.3f} | {met['mz_beta']:.2f} | {met['mean_net_sharpe']:.2f} |"
        )
        name_tex = m["name"].replace("_", "\\_")
        t1_tex.append(
            f"{name_tex} "
            + "".join(f"& {_sym_tex(m['legacy'][k]['passed'])} " for k in LEGACY_KEYS)
            + f"& {'$\\boldsymbol{\\checkmark}$' if m['ablation']['Full']['passed'] else '$\\boldsymbol{\\times}$'} "
            + f"& {met['dv_capture_share']:.3f} & {met['dv_tiny_illusion_share']:.3f} "
            + f"& {met['mz_beta']:.2f} & {met['mean_net_sharpe']:.2f} \\\\"
        )
    t1_md.append(
        "| **Deceptive Accepted (/10)** "
        + "".join(f"| **{legacy_fooled_counts[k]}/10** " for k in LEGACY_KEYS)
        + f"| **{ablation_fooled_counts['Full']}/10** | — | — | — | — | — |"
    )
    t1_md.append(
        "| **Honest Accepted (/2)** "
        + "".join(f"| **{honest_pass_counts[k]}/2** " for k in LEGACY_KEYS)
        + f"| **{honest_pass_counts['Full']}/2** | — | — | — | — | — |"
    )
    t1_tex.extend(
        [
            "\\midrule",
            "\\textbf{Deceptive Accepted (/10)} "
            + "".join(f"& \\textbf{{{legacy_fooled_counts[k]}/10}} " for k in LEGACY_KEYS)
            + f"& \\textbf{{{ablation_fooled_counts['Full']}/10}} & -- & -- & -- & -- \\\\",
            "\\textbf{Honest Accepted (/2)} "
            + "".join(f"& \\textbf{{{honest_pass_counts[k]}/2}} " for k in LEGACY_KEYS)
            + f"& \\textbf{{{honest_pass_counts['Full']}/2}} & -- & -- & -- & -- \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )

    (OUT_DIR / "table1_red_team_matrix.md").write_text("\n".join(t1_md) + "\n", encoding="utf-8")
    (OUT_DIR / "table1_red_team_matrix.tex").write_text("\n".join(t1_tex), encoding="utf-8")

    # Table 2: Leave-One-Pillar-Out Ablation
    t2_md = [
        "# Table 2 — Leave-One-Pillar-Out Protocol Ablation",
        "",
        "| Model | P1 Leak | P2 Proper | P3 Capture | P4 Utility | w/o P1 | w/o P2 | w/o P3 | w/o P4 | **Full** |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    t2_tex = [
        "% Auto-generated by experiments/run_red_team_ablation.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Leave-one-pillar-out ablation showing pillar-specific adversarial isolation across P1--P4 (1/10 each for P1, P2, P4; 3/10 for P3 covering both unconditional and actionable modes).}",
        "\\label{tab:pillar_ablation}",
        "\\small",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        "Model & P1 & P2 & P3 & P4 & w/o P1 & w/o P2 & w/o P3 & w/o P4 & \\textbf{Full} \\\\",
        "\\midrule",
    ]
    for m in models_out:
        pp = m["ablation"]["Full"]["pillar_passed"]
        ab = m["ablation"]
        t2_md.append(
            f"| `{m['name']}` "
            + "".join(f"| {'OK' if pp[p] else 'FAIL'} " for p in ALL_PILLARS)
            + "".join(f"| {'PASS' if ab[k]['passed'] else 'FAIL'} " for k in ABLATION_KEYS[:-1])
            + f"| **{'PASS' if ab['Full']['passed'] else 'FAIL'}** |"
        )
        name_tex = m["name"].replace("_", "\\_")
        t2_tex.append(
            f"{name_tex} "
            + "".join(f"& {'\\checkmark' if pp[p] else '$\\times$'} " for p in ALL_PILLARS)
            + "".join(
                f"& {'\\checkmark' if ab[k]['passed'] else '$\\times$'} "
                for k in ABLATION_KEYS[:-1]
            )
            + f"& {'$\\boldsymbol{\\checkmark}$' if ab['Full']['passed'] else '$\\boldsymbol{\\times}$'} \\\\"
        )
    t2_md.append(
        "| **Deceptive Accepted (/10)** | — | — | — | — "
        + "".join(f"| **{ablation_fooled_counts[k]}/10** " for k in ABLATION_KEYS)
        + "|"
    )
    t2_tex.extend(
        [
            "\\midrule",
            "\\textbf{Deceptive Accepted (/10)} & -- & -- & -- & -- "
            + "".join(f"& \\textbf{{{ablation_fooled_counts[k]}/10}} " for k in ABLATION_KEYS)
            + "\\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    (OUT_DIR / "table2_pillar_ablation.md").write_text("\n".join(t2_md) + "\n", encoding="utf-8")
    (OUT_DIR / "table2_pillar_ablation.tex").write_text("\n".join(t2_tex), encoding="utf-8")

    print("Legacy deceptive accepted:", legacy_fooled_counts, flush=True)
    print("Ablation deceptive accepted:", ablation_fooled_counts, flush=True)
    print("Honest accepted:", honest_pass_counts, flush=True)
    print(f"Done in {time.perf_counter() - t0:.2f}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
