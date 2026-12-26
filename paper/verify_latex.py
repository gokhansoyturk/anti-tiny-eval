"""Static integrity and pdflatex-safety verifier for paper/main.tex & bundle.

Checks:
  1. Balanced braces and \\begin{env} / \\end{env} pairs (ignoring comments & verbatim).
  2. All \\cite{...} / \\citep{...} / \\citet{...} keys exist in paper/references.bib.
  3. All \\ref{...} / \\eqref{...} targets have matching \\label{...} (including \\input files).
  4. All \\includegraphics paths resolve to existing files on disk.
  5. Zero unresolved placeholders (TODO, TBD, FIXME, NaN, XXX).
  6. Zero parent-directory (../) paths in \\input or \\includegraphics (Overleaf/arXiv safety).
  7. Zero raw non-ASCII bytes (ord > 127) in main.tex, references.bib, and tables/*.tex.
  8. No suspicious unescaped '_' outside math/code/commands in main.tex.
"""

from __future__ import annotations

import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
MAIN_TEX = PAPER_DIR / "main.tex"
BIB_FILE = PAPER_DIR / "references.bib"


def _strip_comments(text: str) -> str:
    out_lines = []
    for line in text.splitlines():
        res = []
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            res.append(line[i])
            i += 1
        out_lines.append("".join(res))
    return "\n".join(out_lines)


def _strip_verbatim(text: str) -> str:
    text = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", text, flags=re.S)
    text = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", text, flags=re.S)
    text = re.sub(r"\\texttt\{[^}]*\}", "CODE", text)
    return text


def _load_with_inputs(path: Path, seen: set[Path] | None = None, errors: list[str] | None = None) -> str:
    if seen is None:
        seen = set()
    if errors is None:
        errors = []
    rp = path.resolve()
    if rp in seen:
        return ""
    seen.add(rp)
    text = path.read_text(encoding="utf-8")
    for ln_idx, line in enumerate(text.splitlines(), start=1):
        for ch in line:
            if ord(ch) > 127:
                errors.append(f"Non-ASCII char {repr(ch)} ({hex(ord(ch))}) in {path.name}:{ln_idx}")
                break
    raw = _strip_comments(text)

    def _repl(m: re.Match[str]) -> str:
        rel = m.group(1).strip()
        if ".." in rel:
            errors.append(f"Parent-directory path forbidden in \\input: {rel} ({path.name})")
        rel_file = rel if rel.endswith(".tex") else rel + ".tex"
        target = (path.parent / rel_file).resolve()
        if not target.exists():
            return f"__MISSING_INPUT__({rel_file})"
        return _load_with_inputs(target, seen, errors)

    return re.sub(r"\\input\{([^}]+)\}", _repl, raw)


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    if not MAIN_TEX.exists():
        print(f"ERROR: Missing {MAIN_TEX}")
        return 1
    if not BIB_FILE.exists():
        print(f"ERROR: Missing {BIB_FILE}")
        return 1

    full_tex = _load_with_inputs(MAIN_TEX, errors=errors)
    if "__MISSING_INPUT__" in full_tex:
        for m in re.finditer(r"__MISSING_INPUT__\(([^)]+)\)", full_tex):
            errors.append(f"Missing \\input file: {m.group(1)}")

    # Check non-ASCII in references.bib too
    bib_text = BIB_FILE.read_text(encoding="utf-8")
    for ln_idx, line in enumerate(bib_text.splitlines(), start=1):
        for ch in line:
            if ord(ch) > 127:
                errors.append(f"Non-ASCII char {repr(ch)} ({hex(ord(ch))}) in references.bib:{ln_idx}")
                break

    # 1. Balanced braces (ignoring escaped braces \{ \})
    no_verb = _strip_verbatim(full_tex)
    brace_depth = 0
    i = 0
    while i < len(no_verb):
        ch = no_verb[i]
        if ch == "\\" and i + 1 < len(no_verb) and no_verb[i + 1] in "{}":
            i += 2
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                errors.append("Unmatched closing brace '}'")
                break
        i += 1
    if brace_depth != 0:
        errors.append(f"Unbalanced braces: net depth = {brace_depth}")

    # 2. Balanced \begin{env} / \end{env}
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", no_verb):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"Environment mismatch: \\end{{{env}}} while stack={stack[-3:]}")
                break
            stack.pop()
    if stack:
        errors.append(f"Unclosed environments: {stack}")

    # 3. Citations vs references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]+)\}", full_tex):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    missing_bib = sorted(k for k in cited_keys if k not in bib_keys)
    for k in missing_bib:
        errors.append(f"Missing BibTeX key for \\cite: {k}")

    unused_bib = sorted(k for k in bib_keys if k not in cited_keys)
    for k in unused_bib:
        warnings.append(f"Unused BibTeX entry: {k}")

    # 4. Labels vs refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", full_tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", full_tex))
    missing_refs = sorted(r for r in refs if r not in labels)
    for r in missing_refs:
        errors.append(f"Undefined \\ref/\\eqref target: {r}")

    # 5. Graphics paths exist on disk and contain no ../
    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full_tex)
    for g in graphics:
        if ".." in g:
            errors.append(f"Parent-directory path forbidden in \\includegraphics: {g}")
        gp = (PAPER_DIR / g).resolve()
        if not gp.exists():
            errors.append(f"Missing figure file: {g} -> {gp}")

    # 6. Placeholders
    for tok in ("TODO", "TBD", "FIXME", "XXX"):
        if re.search(rf"\b{tok}\b", full_tex):
            errors.append(f"Unresolved placeholder token found: {tok}")
    if re.search(r"\bNaN\b", no_verb):
        errors.append("Raw NaN token found in manuscript body")

    # 7. Suspicious unescaped underscores in non-math prose inside main.tex
    raw_main = _strip_comments(MAIN_TEX.read_text(encoding="utf-8"))
    raw_main = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", raw_main, flags=re.S)
    raw_main = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", "", raw_main, flags=re.S)
    raw_main = re.sub(r"\\begin\{align\*?\}.*?\\end\{align\*?\}", "", raw_main, flags=re.S)
    raw_main = re.sub(r"\\\[.*?\\\]", "", raw_main, flags=re.S)
    raw_main = re.sub(r"\$\$[^$]*\$\$", "", raw_main, flags=re.S)
    raw_main = re.sub(r"\$[^$]*\$", "", raw_main)
    raw_main = re.sub(
        r"\\(?:label|ref|eqref|cite[a-zA-Z]*|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}",
        "",
        raw_main,
    )
    raw_main = re.sub(r"\\texttt\{[^}]*\}", "", raw_main)
    raw_main = re.sub(r"\\path\{[^}]*\}", "", raw_main)
    for ln_idx, line in enumerate(raw_main.splitlines(), start=1):
        if re.search(r"(?<!\\)_", line):
            warnings.append(f"Possible unescaped '_' on main.tex line {ln_idx}: {line.strip()[:80]}")

    print(
        f"Checked main.tex ({len(full_tex)} chars expanded), "
        f"{len(bib_keys)} bib entries, {len(cited_keys)} cited, "
        f"{len(labels)} labels, {len(refs)} refs, {len(graphics)} figures."
    )
    if warnings:
        print(f"WARNINGS ({len(warnings)}):")
        for w in warnings[:20]:
            print("  -", w)
    if errors:
        print(f"ERRORS ({len(errors)}):")
        for e in errors:
            print("  -", e)
        return 1
    print("OK: 0 LaTeX integrity errors, 0 warnings." if not warnings else "OK: 0 LaTeX integrity errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
