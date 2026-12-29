"""Build a self-contained Overleaf/arXiv bundle with single-column-safe tables.

Copies all 12 generated .tex tables from ../outputs/ to paper/tables/ (converting
table* -> table [htbp], wrapping wide tabulars in \\resizebox{\\textwidth}{!}{...},
and ensuring 100% pure ASCII), copies fig1..fig11 PNGs to paper/figures/, and zips
main.tex + references.bib + tables/ + figures/ into paper/overleaf_bundle.zip.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
ROOT_DIR = PAPER_DIR.parent
OUT_DIR = ROOT_DIR / "outputs"
FIG_SRC = OUT_DIR / "figures"
TAB_DST = PAPER_DIR / "tables"
FIG_DST = PAPER_DIR / "figures"
ZIP_OUT = PAPER_DIR / "overleaf_bundle.zip"

TABLES: tuple[str, ...] = (
    "table_theorem1_and_alpha.tex",
    "table1_red_team_matrix.tex",
    "table2_pillar_ablation.tex",
    "table3_cross_asset_objectives.tex",
    "table4_cross_asset_per_market.tex",
    "table5_sigma_vs_fixed_pct.tex",
    "table6_czar_sensitivity.tex",
    "table7_tsfm_leakage_audit.tex",
    "table9_macro_covariate_ablation.tex",
    "table10_multi_tsfm_family.tex",
    "table11_bootstrap_ci_and_mcs.tex",
    "table12_threshold_sensitivity.tex",
)

FIGURES: tuple[str, ...] = (
    "fig1_shrinkage_paradox.png",
    "fig2_capture_profiles_and_dv_decomp.png",
    "fig3_dm_divergence_vs_T.png",
    "fig4_red_team_ablation_heatmap.png",
    "fig5_cross_asset_dv_objectives.png",
    "fig6_sigma_vs_fixed_universality.png",
    "fig7_real_market_protocol_disagreement.png",
    "fig8_czar_sensitivity_pareto.png",
    "fig9_chronos3_cross_learning_leakage.png",
    "fig10_tsfm_vs_ml_cross_asset.png",
    "fig11_macro_mcs_and_tsfm2.png",
)

WRAP_WIDE: set[str] = {
    "table1_red_team_matrix.tex",
    "table3_cross_asset_objectives.tex",
    "table4_cross_asset_per_market.tex",
    "table6_czar_sensitivity.tex",
    "table7_tsfm_leakage_audit.tex",
    "table12_threshold_sensitivity.tex",
}


def _sanitize_ascii(text: str) -> str:
    replacements = {
        "\u2014": "---",
        "\u2013": "--",
        "\u2212": "-",
        "\u2018": "`",
        "\u2019": "'",
        "\u201c": "``",
        "\u201d": "''",
        "\u00d7": "$\\times$",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    non_ascii = [(i, ch) for i, ch in enumerate(text) if ord(ch) > 127]
    if non_ascii:
        raise ValueError(f"Unexpected non-ASCII characters remaining: {non_ascii[:5]}")
    return text


def _transform_table(name: str, raw: str) -> str:
    txt = _sanitize_ascii(raw)
    # Single-column article layout: normalize float environments to [htbp]
    txt = txt.replace(r"\begin{table*}[t]", r"\begin{table}[htbp]")
    txt = txt.replace(r"\begin{table*}", r"\begin{table}[htbp]")
    txt = txt.replace(r"\end{table*}", r"\end{table}")
    txt = txt.replace(r"\begin{table}[t]", r"\begin{table}[htbp]")

    # Wrap each wide tabular block individually if not already inside \resizebox
    if name in WRAP_WIDE and r"\resizebox" not in txt:
        txt = re.sub(
            r"(\\begin\{tabular\}.*?\\end\{tabular\})",
            r"\\resizebox{\\textwidth}{!}{%\n\1%\n}",
            txt,
            flags=re.S,
        )
    elif name == "table_theorem1_and_alpha.tex" and r"\resizebox" not in txt:
        txt = re.sub(
            r"(\\begin\{tabular\}\{rrrrrrr\}.*?\\end\{tabular\})",
            r"\\resizebox{\\textwidth}{!}{%\n\1%\n}",
            txt,
            flags=re.S,
        )
    # Ensure trailing newline and LF line endings for TeX Live cleanliness
    txt = txt.replace("\r\n", "\n").rstrip() + "\n"
    return txt


def main() -> int:
    if TAB_DST.exists():
        shutil.rmtree(TAB_DST)
    if FIG_DST.exists():
        shutil.rmtree(FIG_DST)
    TAB_DST.mkdir(parents=True, exist_ok=True)
    FIG_DST.mkdir(parents=True, exist_ok=True)

    for tname in TABLES:
        src = OUT_DIR / tname
        if not src.exists():
            raise FileNotFoundError(f"Missing table: {src}")
        transformed = _transform_table(tname, src.read_text(encoding="utf-8"))
        (TAB_DST / tname).write_text(transformed, encoding="utf-8", newline="\n")

    for fname in FIGURES:
        src = FIG_SRC / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing figure: {src}")
        shutil.copy2(src, FIG_DST / fname)

    if ZIP_OUT.exists():
        ZIP_OUT.unlink()

    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(PAPER_DIR / "main.tex", arcname="main.tex")
        zf.write(PAPER_DIR / "references.bib", arcname="references.bib")
        for tname in TABLES:
            zf.write(TAB_DST / tname, arcname=f"tables/{tname}")
        for fname in FIGURES:
            zf.write(FIG_DST / fname, arcname=f"figures/{fname}")

    size_mb = ZIP_OUT.stat().st_size / (1024 * 1024)
    print(f"Built {ZIP_OUT.name}: {len(TABLES)} tables, {len(FIGURES)} figures ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
