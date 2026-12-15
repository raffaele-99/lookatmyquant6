"""Generate a clean editorial decode-speed benchmark chart for README.md."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "docs" / "assets" / "benchmarks.png"

# Exact measured best speculative decode speeds (tok/s) from docs/benchmarks.md (24 GB M6 Mac mini).
CONTEXTS = ["4K", "16K", "32K", "64K", "128K", "256K"]

SERIES = [
    {
        "name": "11.8 GB",
        "ram": "13.3–16.4 GB RAM",
        "tag": "Fastest",
        "values": [71.7, 62.6, 60.0, 58.7, 56.0, 49.0],
        "color": (217, 90, 54),      # Editorial terracotta coral
        "label_offsets": [(-24, 0), (-24, 0), (-24, 0), (-24, 0), (26, 0), (-24, 0)],
    },
    {
        "name": "14.0 GB",
        "ram": "15.6–18.5 GB RAM",
        "tag": "Highest quality",
        "values": [55.0, 51.3, 49.7, 54.8, 56.9, 39.5],
        "color": (46, 102, 229),     # Crisp cobalt indigo
        "label_offsets": [(24, 0), (24, 0), (24, 0), (24, 0), (-26, 0), (26, -14)],
        "asterisk_idx": 5,
    },
    {
        "name": "3.5+17.1 GB Split",
        "ram": "7.9–11.2 GB RAM",
        "tag": "Low RAM (4 GB cache)",
        "values": [38.5, 28.7, 28.7, 30.4, 23.7, 13.7],
        "color": (19, 138, 110),     # Deep emerald teal
        "label_offsets": [(24, 0), (24, 0), (24, 0), (-24, 0), (-24, 0), (-24, 0)],
    },
]


def _pchip_curve(xs: np.ndarray, ys: np.ndarray, samples_per_seg: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise Cubic Hermite Interpolating Polynomial (smooth, zero-overshoot)."""
    n = len(xs)
    h = np.diff(xs)
    delta = np.diff(ys) / h
    d = np.zeros(n, dtype=np.float64)

    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    # Endpoints (non-centered three-point shape-preserving formula)
    d0 = ((2 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d0 * delta[0] <= 0:
        d0 = 0.0
    elif delta[0] * delta[1] < 0 and abs(d0) > abs(3 * delta[0]):
        d0 = 3 * delta[0]
    d[0] = d0

    dn = ((2 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if dn * delta[-1] <= 0:
        dn = 0.0
    elif delta[-1] * delta[-2] < 0 and abs(dn) > abs(3 * delta[-1]):
        dn = 3 * delta[-1]
    d[-1] = dn

    out_x: list[float] = []
    out_y: list[float] = []
    for k in range(n - 1):
        t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(k == n - 2))
        h00 = 2 * t**3 - 3 * t**2 + 1
        h10 = t**3 - 2 * t**2 + t
        h01 = -2 * t**3 + 3 * t**2
        h11 = t**3 - t**2
        seg_x = xs[k] + t * h[k]
        seg_y = h00 * ys[k] + h10 * h[k] * d[k] + h01 * ys[k + 1] + h11 * h[k] * d[k + 1]
        out_x.extend(seg_x.tolist())
        out_y.extend(seg_y.tolist())
    return np.array(out_x), np.array(out_y)


def _font(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    hn = "/System/Library/Fonts/HelveticaNeue.ttc"
    mono = "/System/Library/Fonts/SFNSMono.ttf"
    if weight == "mono":
        return ImageFont.truetype(mono, size, index=0)
    idx = {"regular": 0, "bold": 1, "light": 7, "medium": 10}.get(weight, 0)
    return ImageFont.truetype(hn, size, index=idx)


def render_chart(out_path: Path = OUT_PATH) -> None:
    # Render at 2x resolution and downsample with Lanczos for razor-sharp antialiasing.
    S = 2
    W, H = 1600 * S, 880 * S

    BG = (250, 249, 245, 255)          # Warm paper off-white
    CARD_BORDER = (228, 224, 216, 255)
    INK = (24, 24, 27, 255)
    MUTED = (107, 114, 128, 255)
    SUBTLE = (148, 152, 160, 255)
    GRID = (232, 228, 220, 255)
    AXIS_LINE = (204, 200, 192, 255)

    img = Image.new("RGBA", (W, H), BG)
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle outer frame
    draw.rounded_rectangle(
        [10 * S, 10 * S, W - 10 * S, H - 10 * S],
        radius=20 * S,
        fill=BG,
        outline=CARD_BORDER,
        width=2 * S,
    )

    # Typography
    f_title = _font(36 * S, "bold")
    f_sub = _font(19 * S, "regular")
    f_axis = _font(17 * S, "medium")
    f_tick = _font(17 * S, "regular")
    f_val = _font(16 * S, "medium")
    f_series = _font(20 * S, "bold")
    f_series_sub = _font(15 * S, "regular")
    f_footer = _font(14 * S, "regular")

    # Header
    pad_l = 104 * S
    pad_r = 355 * S  # Room for crisp right-hand direct series labels
    pad_t = 164 * S
    pad_b = 128 * S

    draw.text((76 * S, 48 * S), "Qwen4-35B-A3B Decode Speed by Context Length", font=f_title, fill=INK)
    draw.text(
        (76 * S, 98 * S),
        "24 GB Apple M6 Mac mini  ·  Best speculative decode (MTP / DFlash2)  ·  q8_0 KV",
        font=f_sub,
        fill=MUTED,
    )

    plot_x0, plot_y0 = pad_l, pad_t
    plot_x1, plot_y1 = W - pad_r, H - pad_b
    plot_w = plot_x1 - plot_x0
    plot_h = plot_y1 - plot_y0

    y_min, y_max = 0.0, 82.0
    xs_idx = np.arange(len(CONTEXTS), dtype=np.float64)

    def to_px(xi: float, yv: float) -> tuple[float, float]:
        px = plot_x0 + (xi / (len(CONTEXTS) - 1)) * plot_w
        py = plot_y1 - ((yv - y_min) / (y_max - y_min)) * plot_h
        return px, py

    # Horizontal gridlines & Y ticks
    for y_tick in (0, 20, 40, 60, 80):
        _, py = to_px(0, y_tick)
        line_col = AXIS_LINE if y_tick == 0 else GRID
        draw.line([(plot_x0, py), (plot_x1, py)], fill=line_col, width=(2 if y_tick == 0 else 1) * S)
        lbl = f"{y_tick}"
        bbox = draw.textbbox((0, 0), lbl, font=f_tick)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((plot_x0 - 18 * S - tw, py - th * 0.62), lbl, font=f_tick, fill=MUTED)

    # Y-axis unit header above top tick
    draw.text((plot_x0 - 38 * S, plot_y0 - 26 * S), "tok/s", font=f_axis, fill=MUTED)

    # Subtle vertical ticks & X labels
    for i, ctx in enumerate(CONTEXTS):
        px, _ = to_px(i, 0)
        draw.line([(px, plot_y1), (px, plot_y1 + 8 * S)], fill=AXIS_LINE, width=2 * S)
        bbox = draw.textbbox((0, 0), ctx, font=f_axis)
        tw = bbox[2] - bbox[0]
        draw.text((px - tw / 2, plot_y1 + 18 * S), ctx, font=f_axis, fill=INK)

    # X-axis title
    x_title = "Context Length (tokens)"
    xb = draw.textbbox((0, 0), x_title, font=f_sub)
    draw.text(((plot_x0 + plot_x1) / 2 - (xb[2] - xb[0]) / 2, plot_y1 + 52 * S), x_title, font=f_sub, fill=MUTED)

    # Soft translucent area fills under each smooth curve (drawn back-to-front)
    for s in SERIES:
        ys = np.array(s["values"], dtype=np.float64)
        cx, cy = _pchip_curve(xs_idx, ys, samples_per_seg=48)
        pts = [to_px(x, y) for x, y in zip(cx, cy)]
        poly = [(pts[0][0], plot_y1), *pts, (pts[-1][0], plot_y1)]
        r, g, b = s["color"]
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay, "RGBA")
        odraw.polygon(poly, fill=(r, g, b, 15))
        img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img, "RGBA")

    # Smooth curves + hollow ring markers + exact point labels
    end_positions: list[tuple[float, dict]] = []
    for s in SERIES:
        ys = np.array(s["values"], dtype=np.float64)
        cx, cy = _pchip_curve(xs_idx, ys, samples_per_seg=48)
        pts = [to_px(x, y) for x, y in zip(cx, cy)]
        r, g, b = s["color"]
        col = (r, g, b, 255)

        # Draw crisp stroke
        draw.line(pts, fill=col, width=4 * S, joint="curve")

        # Hollow ring markers + exact numeric value callouts
        ast_idx = s.get("asterisk_idx")
        for i, yv in enumerate(s["values"]):
            px, py = to_px(i, yv)
            rad = 7.5 * S
            draw.ellipse([px - rad, py - rad, px + rad, py + rad], fill=BG, outline=col, width=int(round(3.5 * S)))

            dy_px, dx_extra = s["label_offsets"][i]
            val_txt = f"{yv:.1f}*" if (ast_idx is not None and i == ast_idx) else f"{yv:.1f}"
            vb = draw.textbbox((0, 0), val_txt, font=f_val)
            vw, vh = vb[2] - vb[0], vb[3] - vb[1]
            dx = (4 if i == 0 else (-2 if i == len(CONTEXTS) - 1 else 0)) + dx_extra
            ty = py + dy_px * S - (vh / 2)
            draw.text((px - vw / 2 + dx * S, ty), val_txt, font=f_val, fill=col)

        end_positions.append((to_px(len(CONTEXTS) - 1, s["values"][-1])[1], s))

    # Right-hand direct series callouts (sorted top-to-bottom with guaranteed minimum spacing)
    end_positions.sort(key=lambda pair: pair[0])
    min_gap = 94 * S
    placed_ys: list[float] = []
    for raw_y, _ in end_positions:
        y_pos = raw_y
        if placed_ys and y_pos - placed_ys[-1] < min_gap:
            y_pos = placed_ys[-1] + min_gap
        placed_ys.append(y_pos)

    label_x = plot_x1 + 36 * S
    for (raw_y, s), ly in zip(end_positions, placed_ys):
        r, g, b = s["color"]
        col = (r, g, b, 255)
        # Subtle connector tick from curve endpoint to right-hand label
        draw.line(
            [(plot_x1 + 12 * S, raw_y), (label_x - 10 * S, ly)],
            fill=(r, g, b, 110),
            width=2 * S,
        )
        # Color pill dot + checkpoint title + RAM & role subtitle
        dot_r = 6 * S
        draw.ellipse([label_x, ly - dot_r, label_x + 2 * dot_r, ly + dot_r], fill=col)
        tx = label_x + 22 * S
        draw.text((tx, ly - 15 * S), s["name"], font=f_series, fill=INK)
        draw.text((tx, ly + 13 * S), s["ram"], font=f_series_sub, fill=col)
        draw.text((tx, ly + 33 * S), s["tag"], font=f_series_sub, fill=MUTED)

    # Subtle footer footnote
    draw.text(
        (76 * S, H - 46 * S),
        "* 14.0 GB uses DFlash2 at 256K (native MTP exceeds the 24 GB Metal working set). Full tables: docs/benchmarks.md",
        font=f_footer,
        fill=SUBTLE,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = img.convert("RGB").resize((W // S, H // S), Image.Resampling.LANCZOS)
    final.save(out_path, format="PNG", optimize=True)
    print(f"Saved {out_path} ({final.size[0]}x{final.size[1]}, {out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    render_chart()
