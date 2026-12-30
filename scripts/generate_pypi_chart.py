"""Generate pixel-faithful Star-History (XKCD hand-drawn) PyPI download SVGs.

Reproduces the exact visual architecture of star-history/star-history (MIT):
  - Embedded `xkcd` hand-drawn WOFF font (`scripts/xkcd_font_woff.txt`)
  - `#xkcdify` SVG filter (`feTurbulence baseFrequency=0.05` + `feDisplacementMap scale=5`)
  - Exact `d3.curveMonotoneX` (Steffen monotonic cubic Hermite spline) line interpolation
  - Exact `600x400` canvas, `margin={top:60, right:30, bottom:50, left:70}`, stroke-width 3
  - Exact light (`#dd4528` on `white`) and dark (`#ff6b6b` on `#0d1117`) palettes
  - Clean sketchy legend box (top-left), gridless hand-drawn axes, and watermark

Data source: organic (`without_mirrors`) daily installs from pypistats.org,
persisted in `assets/pypi_downloads_history.json` to preserve history beyond
pypistats.org's rolling 180-day window.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

PACKAGE = "anti-tiny-eval"
API_URL = f"https://pypistats.org/api/packages/{PACKAGE}/overall?mirrors=false"
ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
FONT_DATA_PATH = SCRIPTS_DIR / "xkcd_font_woff.txt"
AVATAR_DATA_PATH = SCRIPTS_DIR / "pypi_avatar_b64.txt"
ASSETS_DIR = ROOT / "assets"
HISTORY_PATH = ASSETS_DIR / "pypi_downloads_history.json"
LIGHT_SVG_PATH = ASSETS_DIR / "pypi_downloads_light.svg"
DARK_SVG_PATH = ASSETS_DIR / "pypi_downloads_dark.svg"


def fetch_without_mirrors(retries: int = 3) -> dict[str, int]:
    req = urllib.request.Request(
        API_URL,
        headers={
            "User-Agent": f"{PACKAGE}-chart-action/1.0 (+https://github.com/gokhansoyturk/{PACKAGE})"
        },
    )
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            out: dict[str, int] = {}
            for row in payload.get("data", []):
                if row.get("category") == "without_mirrors" and row.get("date"):
                    out[str(row["date"])] = int(row["downloads"])
            return out
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch pypistats.org after {retries} attempts: {last_err}") from last_err


def load_and_merge_history(fresh: dict[str, int]) -> dict[str, int]:
    merged: dict[str, int] = {}
    if HISTORY_PATH.exists():
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        for k, v in data.get("daily_without_mirrors", {}).items():
            merged[str(k)] = int(v)
    merged.update(fresh)
    return dict(sorted(merged.items()))


# --- Exact d3-shape curveMonotoneX (Steffen 1990) ---

def _sign(x: float) -> float:
    return -1.0 if x < 0.0 else 1.0


def _slope3(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float) -> float:
    h0 = x1 - x0
    h1 = x2 - x1
    s0 = (y1 - y0) / (h0 if h0 != 0.0 else (-1e-12 if h1 < 0.0 else 1e-12))
    s1 = (y2 - y1) / (h1 if h1 != 0.0 else (-1e-12 if h0 < 0.0 else 1e-12))
    p = (s0 * h1 + s1 * h0) / (h0 + h1)
    return (_sign(s0) + _sign(s1)) * min(abs(s0), abs(s1), 0.5 * abs(p))


def _slope2(x0: float, y0: float, x1: float, y1: float, t: float) -> float:
    h = x1 - x0
    return (3.0 * (y1 - y0) / h - t) / 2.0 if h != 0.0 else t


def curve_monotone_x(pts: list[tuple[float, float]]) -> str:
    """Port of d3-shape's exact curveMonotoneX path generator."""
    n = len(pts)
    if n == 0:
        return ""
    if n == 1:
        x, y = pts[0]
        return f"M{x:.2f},{y:.2f}"
    if n == 2:
        (x0, y0), (x1, y1) = pts
        return f"M{x0:.2f},{y0:.2f}L{x1:.2f},{y1:.2f}"

    slopes = [0.0] * n
    for i in range(1, n - 1):
        slopes[i] = _slope3(
            pts[i - 1][0], pts[i - 1][1],
            pts[i][0], pts[i][1],
            pts[i + 1][0], pts[i + 1][1],
        )
    slopes[0] = _slope2(pts[0][0], pts[0][1], pts[1][0], pts[1][1], slopes[1])
    slopes[n - 1] = _slope2(pts[n - 2][0], pts[n - 2][1], pts[n - 1][0], pts[n - 1][1], slopes[n - 2])

    cmds = [f"M{pts[0][0]:.2f},{pts[0][1]:.2f}"]
    for i in range(n - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx = (x1 - x0) / 3.0
        cx1 = x0 + dx
        cy1 = y0 + dx * slopes[i]
        cx2 = x1 - dx
        cy2 = y1 - dx * slopes[i + 1]
        cmds.append(f"C{cx1:.2f},{cy1:.2f},{cx2:.2f},{cy2:.2f},{x1:.2f},{y1:.2f}")
    return "".join(cmds)


# --- Exact star-history number & tick formatting ---

def _get_number_format_unit(n: float) -> int:
    if n >= 1_000_000:
        return 1_000_000
    if n >= 300:
        return 1_000
    return 1


def _format_number(n: float, unit: int) -> str:
    if unit == 1:
        return f"{int(round(n))}"
    if unit == 1_000_000:
        if n >= 1_000_000 and int(round(n)) % 1_000_000 == 0:
            return f"{int(round(n)) // 1_000_000}M"
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000 and int(round(n)) % 1_000 == 0:
        return f"{int(round(n)) // 1_000}K"
    return f"{n / 1_000:.1f}K"


def _d3_ticks(stop: float, count: int = 5) -> list[float]:
    """D3-style nice linear ticks on [0, stop] with ~count intervals."""
    if stop <= 0:
        return [0.0]
    raw_step = stop / max(1, count)
    power = math.floor(math.log10(raw_step))
    err = raw_step / (10 ** power)
    if err >= math.sqrt(50):
        step = 10.0 * (10 ** power)
    elif err >= math.sqrt(10):
        step = 5.0 * (10 ** power)
    elif err >= math.sqrt(2):
        step = 2.0 * (10 ** power)
    else:
        step = 1.0 * (10 ** power)
    ticks: list[float] = []
    v = 0.0
    while v <= stop + 1e-9:
        ticks.append(v)
        v += step
    return ticks


def _format_date_label(dt: datetime, span_days: int) -> str:
    if span_days > 540:
        return dt.strftime("%Y") if dt.month == 1 else dt.strftime("%b '%y")
    if span_days > 120:
        return dt.strftime("%b '%y")
    return dt.strftime("%b %d").replace(" 0", " ")


def _downsample_for_xkcd(pts: list[tuple[float, float]], max_points: int = 36) -> list[tuple[float, float]]:
    """Keep hand-drawn curve smooth over multi-year histories (matching star-history density)."""
    n = len(pts)
    if n <= max_points:
        return pts
    idxs = sorted({int(round(k * (n - 1) / (max_points - 1))) for k in range(max_points)})
    return [pts[i] for i in idxs]


def render_svg(daily: dict[str, int], theme: str, font_woff_uri: str, avatar_uri: str) -> str:
    # Exact star-history/star-history dimensions & margins (600x400, 3:2)
    width = 600
    height = 400
    margin_top = 60
    margin_right = 30
    margin_bottom = 50
    margin_left = 70
    chart_w = width - margin_left - margin_right   # 500
    chart_h = height - margin_top - margin_bottom  # 290

    if theme == "dark":
        bg = "#0d1117"
        stroke_color = "white"
        line_color = "#ff6b6b"   # darkColors[0] from star-history
        watermark_fill = "#8b949e"
    else:
        bg = "white"
        stroke_color = "black"
        line_color = "#dd4528"   # colors[0] from star-history
        watermark_fill = "#666666"

    # Start cumulative curve cleanly at 0 on launch day 00:00 (exact star-history behavior),
    # with each day's cumulative count plotted at the end of that day (next midnight).
    raw_dates = [datetime.strptime(d, "%Y-%m-%d") for d in daily.keys()]
    dates: list[datetime] = [raw_dates[0]]
    cum_vals: list[int] = [0]
    running = 0
    for dt, v in zip(raw_dates, daily.values()):
        running += v
        dates.append(dt + timedelta(days=1))
        cum_vals.append(running)

    max_y = max(cum_vals) if cum_vals else 1
    timestamps = [dt.timestamp() for dt in dates]
    min_t, max_t = min(timestamps), max(timestamps)
    span_t = max(max_t - min_t, 1.0)
    span_days = int((dates[-1] - dates[0]).days) if len(dates) > 1 else 0

    def x_scale(ts: float) -> float:
        if len(dates) == 1:
            return chart_w / 2.0
        return ((ts - min_t) / span_t) * chart_w

    def y_scale(val: float) -> float:
        return chart_h - (val / max_y) * chart_h

    pts = [(x_scale(ts), y_scale(val)) for ts, val in zip(timestamps, cum_vals)]
    line_path = curve_monotone_x(_downsample_for_xkcd(pts))

    # Y-axis ticks (exact star-history drawAxis.tsx: skip 0, format via getFormatNumber)
    y_ticks = _d3_ticks(float(max_y), count=5)
    non_zero_y = [t for t in y_ticks if t > 0]
    y_unit = _get_number_format_unit(non_zero_y[0]) if non_zero_y else 1
    y_tick_elems: list[str] = []
    for t in y_ticks:
        yy = y_scale(t)
        label = " " if t == 0 else _format_number(t, y_unit)
        y_tick_elems.append(
            f'      <g class="tick" opacity="1" transform="translate(0,{yy:.2f})">'
            f'<line stroke="{stroke_color}" x2="-1" />'
            f'<text fill="{stroke_color}" x="-7" dy="0.32em" text-anchor="end" '
            f'style="font-family: xkcd; font-size: 16px;">{label}</text></g>'
        )

    # X-axis ticks (up to 5 evenly spaced dates)
    n = len(dates)
    if n <= 5:
        x_idxs = list(range(n))
    else:
        x_idxs = sorted({int(round(k * (n - 1) / 4)) for k in range(5)})
    x_tick_elems: list[str] = []
    for idx in x_idxs:
        xx = x_scale(timestamps[idx])
        lbl = _format_date_label(dates[idx], span_days)
        x_tick_elems.append(
            f'      <g class="tick" opacity="1" transform="translate({xx:.2f},0)">'
            f'<text fill="{stroke_color}" y="6" dy="0.71em" text-anchor="middle" '
            f'style="font-family: xkcd; font-size: 16px;">{lbl}</text></g>'
        )

    # Exact star-history Y-label offsetY rule (xy-chart.tsx lines 134-144)
    offset_y = 24
    if max_y > 100_000:
        offset_y = 2
    elif max_y > 10_000:
        offset_y = 8
    elif max_y > 1_000:
        offset_y = 12
    elif max_y > 100:
        offset_y = 20

    # Exact star-history legend geometry (drawLegend.tsx, tight padding around xkcd text)
    legend_text = f"gokhansoyturk/{PACKAGE}"
    legend_x_pad = 7
    legend_y_pad = 6
    xkcd_char_w = 6.7
    xkcd_char_h = 20
    color_block_w = 8
    bg_w = len(legend_text) * xkcd_char_w + color_block_w + legend_x_pad * 2 + 10
    bg_h = xkcd_char_h + legend_y_pad * 2
    legend_x = 8
    legend_y = 5

    # Exact star-history title positioning (22x22 circular clipped avatar left of centered bold xkcd title)
    title_text = "PyPI Download History"
    title_x = 310
    icon_x = 175
    icon_y = 12
    icon_size = 22
    icon_cx = icon_x + icon_size // 2
    icon_cy = icon_y + icon_size // 2

    # Sketchy green star watermark icon (matching star-history's hand-drawn green star at bottom-right)
    wm_star_x = chart_w - 122
    wm_star_y = chart_h + 26

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'preserveAspectRatio="xMidYMid meet" style="stroke-width: 3; font-family: xkcd; background: {bg};">',
        "  <defs>",
        '    <style type="text/css">',
        "      @font-face {",
        '        font-family: "xkcd";',
        f"        src: url({font_woff_uri}) format('woff');",
        "      }",
        "    </style>",
        f'    <filter id="xkcdify" filterUnits="userSpaceOnUse" x="-5" y="-5" width="{width + 10}" height="{height + 10}">',
        '      <feTurbulence type="fractalNoise" baseFrequency="0.05" result="noise" />',
        '      <feDisplacementMap scale="5" xChannelSelector="R" yChannelSelector="G" in="SourceGraphic" in2="noise" />',
        "    </filter>",
        '    <clipPath id="clip-circle-title">',
        f'      <circle r="{icon_size // 2}" cx="{icon_cx}" cy="{icon_cy}" />',
        "    </clipPath>",
        "  </defs>",
        f'  <rect width="{width}" height="{height}" fill="{bg}" />',
        # Title & circular PyPI profile avatar (exact drawTitle style from star-history)
        f'  <image x="{icon_x}" y="{icon_y}" height="{icon_size}" width="{icon_size}" href="{avatar_uri}" clip-path="url(#clip-circle-title)" />',
        f'  <text x="{title_x}" y="30" text-anchor="middle" style="font-size: 20px; font-weight: bold; fill: {stroke_color}; font-family: xkcd;">{title_text}</text>',
        # X-Axis Label (exact drawXLabel)
        f'  <text x="50%" y="{height - 10}" text-anchor="middle" style="font-size: 17px; fill: {stroke_color}; font-family: xkcd;">Date</text>',
        # Y-Axis Label (exact drawYLabel)
        f'  <text text-anchor="middle" dy=".75em" transform="rotate(-90)" x="{-height // 2}" y="{offset_y}" style="font-size: 17px; fill: {stroke_color}; font-family: xkcd;">PyPI Downloads</text>',
        # Main chart group
        f'  <g transform="translate({margin_left},{margin_top})" pointer-events="all">',
        # Watermark bottom-right (exact drawWatermark style)
        f'    <g transform="translate({wm_star_x},{wm_star_y})">',
        '      <polygon points="9,1 11.4,6.4 17.2,6.9 12.8,10.8 14.1,16.5 9,13.4 3.9,16.5 5.2,10.8 0.8,6.9 6.6,6.4" '
        'fill="none" stroke="#22c55e" stroke-width="1.8" stroke-linejoin="round" filter="url(#xkcdify)" />',
        "    </g>",
        f'    <text transform="translate({chart_w - 48},{chart_h + 40})" text-anchor="middle" style="font-size: 16px; fill: {watermark_fill}; font-family: xkcd;">pypistats.org</text>',
        # X Axis (exact drawXAxis)
        f'    <g class="xaxis" transform="translate(0,{chart_h})" fill="none" font-size="10" text-anchor="middle">',
        f'      <path class="domain" stroke="{stroke_color}" stroke-width="3" fill="none" filter="url(#xkcdify)" d="M0.5,0H{chart_w}.5" />',
        *x_tick_elems,
        "    </g>",
        # Y Axis (exact drawYAxis)
        '    <g class="yaxis" fill="none" font-size="10" text-anchor="end">',
        f'      <path class="domain" stroke="{stroke_color}" stroke-width="3" fill="none" filter="url(#xkcdify)" d="M0.5,{chart_h}.5V0.5" />',
        *y_tick_elems,
        "    </g>",
        # Data Line (exact d3.curveMonotoneX + #xkcdify, stroke-width 3, fill none)
        f'    <path class="xkcd-chart-xyline" d="{line_path}" fill="none" stroke="{line_color}" stroke-width="3" filter="url(#xkcdify)" />',
        # Legend Box (exact drawLegend.tsx)
        "    <g>",
        f'      <rect x="{legend_x}" y="{legend_y}" width="{bg_w:.1f}" height="{bg_h}" rx="5" ry="5" '
        f'fill="{bg}" fill-opacity="0.85" stroke="{stroke_color}" stroke-width="2" filter="url(#xkcdify)" />',
        f'      <rect x="{legend_x + legend_x_pad}" y="{legend_y + 12}" width="{color_block_w}" height="{color_block_w}" '
        f'rx="2" ry="2" fill="{line_color}" filter="url(#xkcdify)" />',
        f'      <text x="{legend_x + legend_x_pad + color_block_w + 6}" y="{legend_y + 20}" '
        f'style="font-size: 15px; fill: {stroke_color}; font-family: xkcd;">{legend_text}</text>',
        "    </g>",
        "  </g>",
        "</svg>",
        "",
    ])


def main() -> int:
    if not FONT_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing embedded xkcd font data: {FONT_DATA_PATH}")
    if not AVATAR_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing embedded PyPI avatar data: {AVATAR_DATA_PATH}")
    font_woff_uri = FONT_DATA_PATH.read_text(encoding="utf-8").strip()
    avatar_uri = AVATAR_DATA_PATH.read_text(encoding="utf-8").strip()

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
    LIGHT_SVG_PATH.write_text(
        render_svg(merged, "light", font_woff_uri, avatar_uri), encoding="utf-8", newline="\n"
    )
    DARK_SVG_PATH.write_text(
        render_svg(merged, "dark", font_woff_uri, avatar_uri), encoding="utf-8", newline="\n"
    )
    print(
        f"Generated exact XKCD Star-History SVGs: {len(merged)} days, "
        f"cumulative without_mirrors = {sum(merged.values())}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
