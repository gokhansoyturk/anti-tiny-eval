"""Generate Star-History-style pastel PyPI download SVGs (light & dark themes).

Fetches organic (`without_mirrors`) daily downloads from pypistats.org, merges
them into a persistent JSON archive (`assets/pypi_downloads_history.json`) so
cumulative history is preserved beyond pypistats' 180-day window, and renders
crisp, zero-dependency vector SVGs for GitHub Light and Dark modes.
"""

from __future__ import annotations

import json
import math
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PACKAGE = "anti-tiny-eval"
API_URL = f"https://pypistats.org/api/packages/{PACKAGE}/overall?mirrors=false"
ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
HISTORY_PATH = ASSETS_DIR / "pypi_downloads_history.json"
LIGHT_SVG_PATH = ASSETS_DIR / "pypi_downloads_light.svg"
DARK_SVG_PATH = ASSETS_DIR / "pypi_downloads_dark.svg"


def fetch_without_mirrors() -> dict[str, int]:
    req = urllib.request.Request(
        API_URL,
        headers={"User-Agent": f"{PACKAGE}-chart-action/1.0 (+https://github.com/gokhansoyturk/{PACKAGE})"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    out: dict[str, int] = {}
    for row in payload.get("data", []):
        if row.get("category") == "without_mirrors" and row.get("date"):
            out[str(row["date"])] = int(row["downloads"])
    return out


def load_and_merge_history(fresh: dict[str, int]) -> dict[str, int]:
    merged: dict[str, int] = {}
    if HISTORY_PATH.exists():
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        for k, v in data.get("daily_without_mirrors", {}).items():
            merged[str(k)] = int(v)
    merged.update(fresh)
    return dict(sorted(merged.items()))


def _nice_ceiling(max_val: int) -> tuple[int, list[int]]:
    if max_val <= 10:
        return 10, [0, 5, 10]
    mag = 10 ** math.floor(math.log10(max_val))
    norm = max_val / mag
    if norm <= 1.2:
        step = 0.3 * mag
        ceil = 1.2 * mag
    elif norm <= 1.5:
        step = 0.5 * mag
        ceil = 1.5 * mag
    elif norm <= 2.0:
        step = 0.5 * mag
        ceil = 2.0 * mag
    elif norm <= 3.0:
        step = 1.0 * mag
        ceil = 3.0 * mag
    elif norm <= 4.0:
        step = 1.0 * mag
        ceil = 4.0 * mag
    elif norm <= 6.0:
        step = 2.0 * mag
        ceil = 6.0 * mag
    elif norm <= 8.0:
        step = 2.0 * mag
        ceil = 8.0 * mag
    else:
        step = 2.5 * mag
        ceil = 10.0 * mag
    ceil_i = int(round(ceil))
    step_i = max(1, int(round(step)))
    ticks = list(range(0, ceil_i + 1, step_i))
    if ticks[-1] < ceil_i:
        ticks.append(ceil_i)
    return ceil_i, ticks


def _fmt_num(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n / 1_000:.1f}k"
    return f"{n:,}"


def _fmt_date(iso: str) -> str:
    dt = datetime.strptime(iso, "%Y-%m-%d")
    return dt.strftime("%b %d").replace(" 0", " ")


def _smooth_path(pts: list[tuple[float, float]]) -> str:
    if len(pts) == 1:
        x, y = pts[0]
        return f"M {x:.1f} {y:.1f}"
    d = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        # Monotonic-safe horizontal midpoint Bezier (never overshoots cumulative data)
        mx = (x0 + x1) / 2.0
        d.append(f"C {mx:.1f} {y0:.1f}, {mx:.1f} {y1:.1f}, {x1:.1f} {y1:.1f}")
    return " ".join(d)


def render_svg(daily: dict[str, int], theme: str) -> str:
    dates = list(daily.keys())
    cum: list[int] = []
    running = 0
    for d in dates:
        running += daily[d]
        cum.append(running)

    total = cum[-1] if cum else 0
    latest_date = dates[-1] if dates else datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if theme == "light":
        bg = "#FFFFFF"
        border = "#E5E7EB"
        title = "#111827"
        sub = "#6B7280"
        grid = "#EEF2F7"
        axis = "#CBD5E1"
        stroke = "#7C6AE6"      # Soft pastel indigo-lavender
        fill_top = "#A78BFA"
        pill_bg = "#F5F3FF"
        pill_border = "#DDD6FE"
        pill_text = "#5B21B6"
        dot_fill = "#FFFFFF"
    else:
        bg = "#0D1117"
        border = "#30363D"
        title = "#F0F6FC"
        sub = "#8B949E"
        grid = "#21262D"
        axis = "#30363D"
        stroke = "#C4B5FD"      # Soft pastel lavender on dark
        fill_top = "#A78BFA"
        pill_bg = "#1E1B2E"
        pill_border = "#4C3F7A"
        pill_text = "#DDD6FE"
        dot_fill = "#0D1117"

    W, H = 760, 316
    x0, x1 = 68.0, 718.0
    y0, y1 = 84.0, 246.0

    ceil_y, y_ticks = _nice_ceiling(max(total, 10))
    n = len(dates)

    def x_pos(i: int) -> float:
        if n <= 1:
            return (x0 + x1) / 2.0
        return x0 + (i / (n - 1)) * (x1 - x0)

    def y_pos(v: int) -> float:
        return y1 - (v / ceil_y) * (y1 - y0)

    pts = [(x_pos(i), y_pos(v)) for i, v in enumerate(cum)]
    line_d = _smooth_path(pts)
    area_d = f"{line_d} L {pts[-1][0]:.1f} {y1:.1f} L {pts[0][0]:.1f} {y1:.1f} Z" if pts else ""

    # Y-axis gridlines & labels
    grid_lines: list[str] = []
    for t in y_ticks:
        yy = y_pos(t)
        dash = ' stroke-dasharray="4 4"' if t > 0 else ""
        col = grid if t > 0 else axis
        grid_lines.append(
            f'  <line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{dash} />'
        )
        grid_lines.append(
            f'  <text x="{x0 - 12:.1f}" y="{yy + 4:.1f}" text-anchor="end" fill="{sub}" font-size="12" '
            f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">{_fmt_num(t)}</text>'
        )

    # X-axis labels (up to 6 evenly spaced dates, always including first and last)
    if n <= 6:
        x_indices = list(range(n))
    else:
        x_indices = sorted({int(round(k * (n - 1) / 5)) for k in range(6)})
    x_labels: list[str] = []
    for idx in x_indices:
        xx = x_pos(idx)
        x_labels.append(
            f'  <line x1="{xx:.1f}" y1="{y1:.1f}" x2="{xx:.1f}" y2="{y1 + 5:.1f}" stroke="{axis}" stroke-width="1" />'
        )
        x_labels.append(
            f'  <text x="{xx:.1f}" y="{y1 + 22:.1f}" text-anchor="middle" fill="{sub}" font-size="12" '
            f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">{_fmt_date(dates[idx])}</text>'
        )

    # Data point markers (all points when <= 14 days, otherwise key points + latest)
    marker_indices = list(range(n)) if n <= 14 else x_indices
    markers: list[str] = []
    for idx in marker_indices:
        xx, yy = pts[idx]
        is_last = idx == n - 1
        r = 5.0 if is_last else 3.8
        markers.append(
            f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r:.1f}" fill="{dot_fill}" stroke="{stroke}" stroke-width="2.5" />'
        )
        if n <= 10 or is_last:
            anchor = "end" if (is_last and n > 1) else "middle"
            tx = xx - 6 if (is_last and n > 1) else xx
            ty = yy - 12
            fw = "700" if is_last else "500"
            col = pill_text if is_last else sub
            markers.append(
                f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" fill="{col}" font-size="12" font-weight="{fw}" '
                f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">{_fmt_num(cum[idx])}</text>'
            )

    grad_id = f"pastelArea_{theme}"
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="PyPI Download History for {PACKAGE}">',
        "  <defs>",
        f'    <linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">',
        f'      <stop offset="0%" stop-color="{fill_top}" stop-opacity="0.34" />',
        f'      <stop offset="100%" stop-color="{fill_top}" stop-opacity="0.02" />',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="{bg}" stroke="{border}" />',
        # Header
        f'  <text x="28" y="36" fill="{title}" font-size="16" font-weight="700" '
        f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">PyPI Download History</text>',
        f'  <text x="28" y="56" fill="{sub}" font-size="12" '
        f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">{PACKAGE} · cumulative organic installs (without mirrors)</text>',
        # Star-History style legend pill top-right
        f'  <rect x="540" y="20" width="192" height="30" rx="9" fill="{pill_bg}" stroke="{pill_border}" />',
        f'  <circle cx="558" cy="35" r="4.5" fill="{stroke}" />',
        f'  <text x="570" y="39" fill="{pill_text}" font-size="12" font-weight="600" '
        f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">{PACKAGE}: {_fmt_num(total)}</text>',
        # Axes & Grid
        *grid_lines,
        f'  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" stroke="{axis}" stroke-width="1" />',
        *x_labels,
        # Area + Pastel Curve
        f'  <path d="{area_d}" fill="url(#{grad_id})" />',
        f'  <path d="{line_d}" fill="none" stroke="{stroke}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />',
        *markers,
        # Footer
        f'  <text x="28" y="{H - 16}" fill="{sub}" font-size="12" '
        f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">Source: pypistats.org (without mirrors)</text>',
        f'  <text x="{W - 28}" y="{H - 16}" text-anchor="end" fill="{sub}" font-size="12" '
        f'font-family="ui-sans-serif, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">Updated {latest_date}</text>',
        "</svg>",
        "",
    ])


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fresh = fetch_without_mirrors()
    merged = load_and_merge_history(fresh)
    if not merged:
        raise RuntimeError("No without_mirrors download records retrieved from pypistats.org")

    HISTORY_PATH.write_text(
        json.dumps(
            {
                "package": PACKAGE,
                "metric": "without_mirrors",
                "total_cumulative": sum(merged.values()),
                "daily_without_mirrors": merged,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    LIGHT_SVG_PATH.write_text(render_svg(merged, "light"), encoding="utf-8", newline="\n")
    DARK_SVG_PATH.write_text(render_svg(merged, "dark"), encoding="utf-8", newline="\n")
    print(
        f"Generated {LIGHT_SVG_PATH.name} & {DARK_SVG_PATH.name}: "
        f"{len(merged)} days, cumulative without_mirrors = {sum(merged.values())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
