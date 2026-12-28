"""Render the README benchmark charts for Qwen4-35B-A3B and Mistral 5 Nano on M6."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ASSETS_DIR = HERE.parent / "docs" / "assets"
OUT_PATH = ASSETS_DIR / "benchmarks.png"
MISTRAL5_OUT_PATH = ASSETS_DIR / "benchmarks-mistral5.png"
MODEL = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB"

CONTEXTS = ("4K", "16K", "32K", "64K", "128K", "256K")

# Lay out at README width, draw at 4x and publish at 2x.
SCALE = 4


@dataclass(frozen=True)
class Palette:
    background: str
    ink: str
    muted: str
    rule: str
    accent: str


LIGHT = Palette("#F9F9FC", "#1C1B22", "#565461", "#DCDCE5", "#7050E6")
DARK = Palette("#111115", "#F1F0F6", "#BCBBC8", "#38383E", "#A88BFF")
MISTRAL_LIGHT = Palette("#F9F9FC", "#1C1B22", "#565461", "#DCDCE5", "#FA500F")
MISTRAL_DARK = Palette("#111115", "#F1F0F6", "#BCBBC8", "#38383E", "#FF8205")


@dataclass(frozen=True)
class Run:
    decode: tuple[float | None, ...]
    prefill: tuple[float | None, ...]


# The raw runs in benchmarks/results/ are gitignored. Retain the verified rates for clean checkouts.
# lamq6 11612f5b9fb98b572c7c571c5b20e032e1a46b7e
LAMQ6 = Run(
    decode=(78.14, 74.69, 76.94, 71.39, 71.38, 68.66),
    prefill=(867.1, 1126.7, 1104.6, 1110.1, 1033.9, 937.1),
)
# Upstream v0.8.4 aa7247bad105d4e4c97624fc9c8fba9004060bc7 crashed during 256K decode.
UPSTREAM = Run(
    decode=(45.00, 48.41, 47.08, 44.13, 43.27, None),
    prefill=(514.6, 486.1, 478.1, 450.8, 401.1, 50.5),
)

# Mistral 5 Nano 24 GB (default 24gb_mac, plain decode vs upstream 2de6663 plain decode).
# lamq6 c80aaf88ab078f972d009bd4905a5e30524ca5b0
MISTRAL5_LAMQ6 = Run(
    decode=(20.29, 29.63, 28.41, 29.04, 16.96, 15.02),
    prefill=(451.4, 1013.0, 1006.7, 956.6, 817.4, 711.4),
)
# Upstream 2de6663 measured at 4K and 16K in docs/benchmarks.md (18.61-18.94 GB peak RAM).
MISTRAL5_UPSTREAM = Run(
    decode=(1.26, 0.98, None, None, None, None),
    prefill=(118.1, 177.5, None, None, None, None),
)


def _read_run(path: Path, snapshot: Run) -> Run:
    if not path.exists():
        return snapshot
    run = json.loads(path.read_text(encoding="utf-8"))
    speed = run.get("speed", run)
    if speed["model"] != MODEL:
        raise ValueError(f"Unexpected checkpoint in {path.name}")
    rows = [speed["depths"][context] for context in CONTEXTS]

    def rate(row, key):
        value = row[key]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {key} in {path.name}")
        return value

    return Run(
        decode=tuple(
            None if row.get("status") == "SWAP_THRASH_ABORTED_DECODE" else rate(row, "mtp_decode_tps") for row in rows
        ),
        prefill=tuple(rate(row, "prefill_tps" if "prefill_tps" in row else "mtp_prefill_tps") for row in rows),
    )


@cache
def _font(size: float, weight: str) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", round(size * SCALE))
    font.set_variation_by_name(weight)
    return font


# Official Mistral 5 Nano pixel icon (Icon-Model-M5 nano.svg, viewBox 0 0 160 160, bbox 28..132 x 16..144).
MISTRAL5_NANO_ICON_BBOX = (28, 16, 104, 128)
MISTRAL5_NANO_ICON_RECTS: tuple[tuple[int, int, int, int, str], ...] = (
    # Fox ears and head
    (44, 16, 8, 8, "#FF6529"),
    (76, 16, 8, 8, "#FF6529"),
    (44, 24, 8, 8, "#FF8204"),
    (52, 24, 8, 8, "#FF6529"),
    (68, 24, 8, 8, "#FF6529"),
    (76, 24, 8, 8, "#FF8204"),
    (44, 32, 40, 8, "#FF8204"),
    (44, 40, 8, 8, "#FF8204"),
    (52, 40, 8, 8, "#171722"),
    (60, 40, 8, 8, "#FF8204"),
    (68, 40, 8, 8, "#171722"),
    (76, 40, 8, 8, "#FF8204"),
    (36, 48, 24, 8, "#FF8204"),
    (60, 48, 8, 8, "#171722"),
    (68, 48, 24, 8, "#FF8204"),
    # Collar
    (51, 56, 26, 8, "#FA500F"),
    # Green mug body, handle, and shading
    (28, 64, 72, 64, "#76B900"),
    (28, 128, 64, 8, "#76B900"),
    (100, 64, 8, 64, "#648E00"),
    (108, 80, 16, 8, "#648E00"),
    (124, 88, 8, 24, "#648E00"),
    (108, 112, 16, 8, "#648E00"),
    (92, 128, 16, 8, "#648E00"),
    (36, 136, 64, 8, "#648E00"),
    # Mug "M" emblem
    (44, 80, 8, 8, "#648E00"),
    (76, 80, 8, 8, "#648E00"),
    (44, 88, 16, 8, "#648E00"),
    (68, 88, 16, 8, "#648E00"),
    (44, 96, 40, 8, "#648E00"),
    (44, 104, 8, 8, "#648E00"),
    (60, 104, 8, 8, "#648E00"),
    (76, 104, 8, 8, "#648E00"),
    (36, 112, 24, 8, "#648E00"),
    (68, 112, 24, 8, "#648E00"),
)


def _draw_mistral_mascot(draw: ImageDraw.ImageDraw, x: float, y: float, height: float) -> float:
    bx, by, bw, bh = MISTRAL5_NANO_ICON_BBOX
    unit = round((height * SCALE) / (bh / 8)) / 8
    x0, y0 = round(x * SCALE), round(y * SCALE)
    for rx, ry, rw, rh, colour in MISTRAL5_NANO_ICON_RECTS:
        px0 = x0 + round((rx - bx) * unit)
        py0 = y0 + round((ry - by) * unit)
        px1 = x0 + round((rx - bx + rw) * unit) - 1
        py1 = y0 + round((ry - by + rh) * unit) - 1
        draw.rectangle((px0, py0, px1, py1), fill=colour)
    return (bw * unit) / SCALE


def render_chart(
    out_path: Path = OUT_PATH,
    *,
    palette: Palette = LIGHT,
    narrow: bool = False,
    results: Path = HERE / "results",
    lamq6: Run | None = None,
    upstream: Run | None = None,
    subtitle: str = "Qwen4-35B-A3B  ·  11.8 GB  ·  M6 Mac mini, 24 GB",
    upstream_name: str = "Upstream v0.8.4",
    missing_label: str = "Crashed",
    missing_muted: bool = False,
    show_mistral_mascot: bool = False,
) -> None:
    if lamq6 is None:
        lamq6 = _read_run(results / "11.8GB_speed.json", LAMQ6)
    if upstream is None:
        upstream = _read_run(results / "upstream_aa7247b_11.8GB.json", UPSTREAM)
    width, padding, top = (464, 22, 129) if narrow else (900, 32, 100)
    panel_height = 418
    prefill_top = top + panel_height if narrow else top
    height = prefill_top + panel_height
    image = Image.new("RGB", (width * SCALE, height * SCALE), palette.background)
    draw = ImageDraw.Draw(image)
    left, right = padding, width - padding
    first = left + (80 if narrow else 87)
    panel_width = right - first if narrow else 349

    def label(x, y, text, size=15, weight="Regular", *, colour=palette.ink, anchor="lm"):
        font = _font(size, weight)
        draw.text((x * SCALE, y * SCALE), text, font=font, fill=colour, anchor=anchor)
        return font.getlength(text) / SCALE

    def bar(x, y, length, thickness, colour):
        x0, y0 = round(x * SCALE), round((y - thickness / 2) * SCALE)
        draw.rectangle((x0, y0, x0 + round(length * SCALE) - 1, y0 + thickness * SCALE - 1), fill=colour)

    title_x = left
    sub_size = 16
    if show_mistral_mascot:
        icon_h = 52.0 if narrow else 60.0
        mascot_y = 24.0 if narrow else 22.0
        mascot_w = _draw_mistral_mascot(draw, left, mascot_y, icon_h)
        title_x = left + mascot_w + (12 if narrow else 16)
        max_sub_w = right - title_x
        while sub_size > 11.5 and _font(sub_size, "Regular").getlength(subtitle) / SCALE > max_sub_w:
            sub_size = round(sub_size - 0.5, 1)
    label(title_x, 36, "LamQ6 vs upstream", 28, "Semibold")
    label(title_x, 70, subtitle, sub_size, colour=palette.muted)
    legend = (("LamQ6", palette.accent), (upstream_name, palette.ink))
    legend_width = sum(_font(16, "Medium").getlength(name) / SCALE + 22 for name, _ in legend) + 26
    x, y = (left, 102) if narrow else (right - legend_width, 54)
    for name, colour in legend:
        bar(x, y, 13, 13, colour)
        x += 22 + label(x + 22, y, name, 16, "Medium") + 26

    # Stack the panels on phones. The wide layout shares a single context column.
    rows = [74 + i * 60 for i in range(len(CONTEXTS))]
    for y0 in (top, prefill_top) if narrow else (top,):
        bar(left, y0, right - left, 1, palette.rule)
        label(left, y0 + 28, "Context", colour=palette.muted)
        for y, context in zip(rows, CONTEXTS, strict=True):
            label(left, y0 + y, context, 17, "Medium")

    def panel(x, y0, title, local_rates, upstream_rates, digits):
        end = x + panel_width
        w = label(x, y0 + 27, title, 19, "Semibold")
        label(x + w + 8, y0 + 28, "tokens/s", colour=palette.muted)
        label(end, y0 + 28, "Speedup", colour=palette.muted, anchor="rm")

        # Each panel has a single zero-based scale for both runs.
        peak = max(rate for rate in local_rates + upstream_rates if rate is not None)
        pixels_per_token = (panel_width - 131) / peak

        def rate_bar(y, rate, colour):
            length = rate * pixels_per_token
            bar(x, y, length, 16, colour)
            label(x + length + 8, y, f"{rate:.{digits}f}", 16, "Medium")

        missing_colour = palette.muted if missing_muted else palette.ink
        for offset, local, baseline in zip(rows, local_rates, upstream_rates, strict=True):
            y = y0 + offset
            if local is None:
                raise ValueError("Missing lamq6 rate")
            rate_bar(y - 10, local, palette.accent)
            if baseline is None:
                label(x, y + 10, missing_label, 16, "Medium", colour=missing_colour)
                continue
            rate_bar(y + 10, baseline, palette.ink)
            label(end, y, f"{local / baseline:.2f}×", 18, "Semibold", colour=palette.accent, anchor="rm")

    panel(first, top, "Decode", lamq6.decode, upstream.decode, 2)
    panel(right - panel_width, prefill_top, "Prefill", lamq6.prefill, upstream.prefill, 1)
    if not narrow:
        bar((first + right) / 2, top + 202, 1, 380, palette.rule)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = image.resize((width * 2, height * 2), Image.Resampling.LANCZOS)
    final.save(out_path, format="PNG", optimize=True)
    print(f"Saved {out_path} ({final.width}x{final.height}, {out_path.stat().st_size / 1024:.1f} KiB)")


def render_mistral5_charts(out_path: Path = MISTRAL5_OUT_PATH) -> None:
    kwargs = dict(
        lamq6=MISTRAL5_LAMQ6,
        upstream=MISTRAL5_UPSTREAM,
        subtitle="Mistral 5 Nano  ·  24 GB quant (24gb_mac)  ·  M6 Mac mini, 24 GB",
        upstream_name="Upstream 2de6663",
        missing_label="—",
        missing_muted=True,
        show_mistral_mascot=True,
    )
    render_chart(out_path, palette=MISTRAL_LIGHT, **kwargs)
    render_chart(out_path.with_name("benchmarks-mistral5-dark.png"), palette=MISTRAL_DARK, **kwargs)
    render_chart(out_path.with_name("benchmarks-mistral5-mobile.png"), palette=MISTRAL_LIGHT, narrow=True, **kwargs)
    render_chart(
        out_path.with_name("benchmarks-mistral5-mobile-dark.png"), palette=MISTRAL_DARK, narrow=True, **kwargs
    )


if __name__ == "__main__":
    render_chart()
    render_chart(OUT_PATH.with_name("benchmarks-dark.png"), palette=DARK)
    render_chart(OUT_PATH.with_name("benchmarks-mobile.png"), narrow=True)
    render_chart(OUT_PATH.with_name("benchmarks-mobile-dark.png"), palette=DARK, narrow=True)
    render_mistral5_charts()
