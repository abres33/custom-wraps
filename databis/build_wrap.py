#!/usr/bin/env python3
"""Build the Databis custom wraps (v2) for Tesla Model Y (pre-2025) and
Model 3 (pre-2024) as SVG masters, then export PNGs.

Style follows databis.io: dark #1a1a28 base, the site's red-tinted cannabis
leaf photography fading into the dark, soft #e5063e radial glows and a
red-to-transparent hairline. Logos are the official Databis(R) SVG artwork
(BRANDING/2026_Sept_DatabisBranding/01 Logo Registered Trademark/svg),
inlined unchanged apart from namespacing their internal class/id names so
several logos can share one document. They are only scaled and turned so
they read upright on the car body.

Pipeline:  SVG master (1024 viewBox, fully scalable)
        -> Chromium render at 4096 px  (<name>_4096.png, for print/Adobe)
        -> Lanczos downsample to 1024 px (<name>.png, for the Tesla app)

Usage:
    python3 build_wrap.py --logos <dir> --leaves <leaf image> --out <dir>

--logos holds the three official SVGs, named:
    09_portrait_inverted_colour.svg
    14_landscape_inverted_colour.svg
    04_mark_inverted_colour.svg
--leaves is the databis.io footer leaf image (2880x2056).
Requires numpy, pillow, scipy and Playwright with Chromium.
"""
import argparse
import base64
import io
import os
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
N = 1024
EXPORT = 4096

# Databis palette (Brand Guidelines, Sept 2026) as used on databis.io
DARK = "#1a1a28"
RED = "#e5063e"

# Brand Guidelines p.5: clear space = 0.25 x the logo mark's height. The mark
# is the top 68% of the Portrait lockup and the full height of the others.
MARK_SHARE = {"portrait": 0.68, "mark": 1.0, "landscape": 1.0}
LOGO_FILES = {
    "portrait": "09_portrait_inverted_colour.svg",
    "landscape": "14_landscape_inverted_colour.svg",
    "mark": "04_mark_inverted_colour.svg",
}

MODELS = {
    "modely": dict(
        template="modely/template.png", name="Databis_ModelY",
        hood=6, rear_logo_panel=13, axis=513.0, y_range=(8.0, 946.0),
        doors_left=(7, 11), doors_right=(8, 12),          # (front door, rear door)
        # Leaf line on the driver side (template x as a function of y): the
        # whole front fender and rear quarter, the lower doors below the logo.
        leaf=dict(base=58.0, high=268.0, front_from=255.0, front_to=305.0,
                  rear_from=722.0, rear_to=772.0),
        wing_top=640.0,
        door_logo=dict(cx=145.0, cy=512.0, height=76.0),
        hood_logo=dict(kind="portrait", max_h=200.0),
        rear_logo=dict(kind="mark", max_h=84.0),
        glows=[(120, 130, 210), (175, 905, 230)],   # front fender, rear quarter
        mirror=(260, 427),
        bumper_front=(8, 148), bumper_rear=(890, 1017),
    ),
    "model3": dict(
        template="model3/template.png", name="Databis_Model3",
        hood=6, rear_logo_panel=15, axis=514.5, y_range=(131.0, 994.0),
        doors_left=(8, 14), doors_right=(7, 13),
        leaf=dict(base=70.0, high=268.0, front_from=330.0, front_to=380.0,
                  rear_from=790.0, rear_to=840.0),
        wing_top=690.0,
        door_logo=dict(cx=154.0, cy=576.0, height=76.0),
        # The hood is too narrow for the Portrait logo at its 150 px minimum
        # (136 px max with the clear space), so per the guidelines the Logo
        # Mark is used instead.
        hood_logo=dict(kind="mark", max_h=130.0),
        rear_logo=dict(kind="mark", max_h=80.0),
        glows=[(140, 240, 210), (150, 920, 230)],
        mirror=(272, 449),
        bumper_front=(25, 165), bumper_rear=(879, 1017),
    ),
}

LEAF_BLUR = 12.0          # soft edge of the leaf fade (template px)
LEAF_SCALE = 0.5          # leaf photo scale on the sides (template px per image px)
BUMPER_SCALE = 0.36       # leaf photo scale on the bumpers


def duotone_leaves(img):
    """Re-tone the site's leaf photo as a navy -> #e5063e duotone so the leaf
    highlights reach brand red and read clearly on the car."""
    a = np.asarray(img.convert("RGB")).astype(float)
    t = np.clip((a[..., 0] - 10.0) / 130.0, 0, 1) ** 0.85
    navy = np.array([0x1A, 0x1A, 0x28], float)   # = DARK, so the photo's background disappears
    red = np.array([0xE5, 0x06, 0x3E], float)
    out = navy * (1 - t[..., None]) + red * t[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# --- template analysis --------------------------------------------------------
def panel_labels(template_path):
    a = np.array(Image.open(template_path).convert("RGBA")).astype(int)
    white = (a[..., 3] > 128) & (a[..., :3].min(-1) > 128)
    lab, _ = ndimage.label(white)
    return lab


def fit_in_panel(panel_mask, aspect, margin_frac, max_h):
    """Largest logo (height <= max_h) whose box plus clear space sits entirely
    inside the panel, on the panel's centreline. aspect = height / width."""
    ys, xs = np.where(panel_mask)
    cx = (xs.min() + xs.max()) / 2
    h = max_h
    while h > 10:
        w = h / aspect
        mg = margin_frac * h
        x0, x1 = int(np.floor(cx - w / 2 - mg)), int(np.ceil(cx + w / 2 + mg))
        valid = [cy for cy in np.arange(ys.min(), ys.max(), 0.5)
                 if (lambda y0, y1: y0 >= 0 and y1 < N and panel_mask[y0:y1, x0:x1].all())(
                     int(np.floor(cy - h / 2 - mg)), int(np.ceil(cy + h / 2 + mg)))]
        if valid:
            return cx, (min(valid) + max(valid)) / 2, h
        h -= 0.5
    raise ValueError("logo does not fit")


# --- logo inlining ------------------------------------------------------------
def load_logo_svg(path):
    src = open(path, encoding="utf-8").read()
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', src).group(1).split()]
    return src, vb


def inline_logo(src, vb, prefix, cx, cy, h, rotate):
    """Return the logo as an inline <svg>, centred on (cx, cy), h tall."""
    body = re.sub(r"<\?xml[^>]*\?>", "", src)
    # namespace ids and classes so several logos can live in one document
    body = re.sub(r'id="([^"]+)"', lambda m: f'id="{prefix}{m.group(1)}"', body)
    body = re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{prefix}{m.group(1)})", body)
    body = re.sub(r'href="#([^"]+)"', lambda m: f'href="#{prefix}{m.group(1)}"', body)
    body = re.sub(r"\.cls-(\d+)", lambda m: f".{prefix}cls-{m.group(1)}", body)
    body = re.sub(r'class="cls-(\d+)"', lambda m: f'class="{prefix}cls-{m.group(1)}"', body)
    w = h * vb[2] / vb[3]
    x, y = cx - w / 2, cy - h / 2
    body = re.sub(r"<svg\b[^>]*>",
                  f'<svg x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" '
                  f'viewBox="{" ".join(f"{v:g}" for v in vb)}" overflow="visible">',
                  body, count=1)
    return f'<g transform="rotate({rotate} {cx:.3f} {cy:.3f})">{body}</g>', (w, h)


# --- SVG building -------------------------------------------------------------
def leaf_edge(cfg, y):
    L = cfg["leaf"]
    rise = L["high"] - L["base"]
    return (L["base"] + rise * (1 - smoothstep(L["front_from"], L["front_to"], y))
            + rise * smoothstep(L["rear_from"], L["rear_to"], y))


def build_svg(model, logos_dir, leaves_path, with_logos=True):
    cfg = MODELS[model]
    lab = panel_labels(os.path.join(REPO, cfg["template"]))
    logos = {k: load_logo_svg(os.path.join(logos_dir, f)) for k, f in LOGO_FILES.items()}

    leaves = duotone_leaves(Image.open(leaves_path))
    LW, LH = leaves.size
    buf = io.BytesIO()
    leaves.save(buf, "JPEG", quality=90)
    leaves_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    # leaf zone on the driver side: everything outboard of the leaf edge
    ys = np.linspace(-60, N + 60, 400)
    xs = leaf_edge(cfg, ys)
    zone = ("M -80 -60 " + " ".join(f"L {x:.2f} {y:.2f}" for x, y in zip(xs, ys))
            + f" L -80 {N + 60} Z")
    L = cfg["leaf"]
    yh = ys[(ys >= L["front_to"]) & (ys <= L["rear_from"])]   # along the doors only
    hair = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in zip(leaf_edge(cfg, yh) + 14, yh))

    # leaves on the side: image turned so its bottom (dense growth) faces the
    # rocker; scaled to run the full length of the car
    s_side = LEAF_SCALE
    tx, ty = -10 + s_side * LH, -200
    side_leaves = (f'<use href="#leaves" transform="translate({tx:.2f} {ty:.2f}) '
                   f'rotate(90) scale({s_side:.5f})"/>')

    glows = "".join(f'<circle cx="{gx}" cy="{gy}" r="{gr}" fill="url(#glow)"/>'
                    for gx, gy, gr in cfg["glows"])
    mx, my = cfg["mirror"]
    side = f"""
  <g id="side">
    <g mask="url(#leafMask)">{side_leaves}</g>
    {glows}
    <ellipse cx="{mx}" cy="{my}" rx="70" ry="48" fill="url(#glow)"/>
    <path d="{hair}" fill="none" stroke="url(#hairGrad)" stroke-width="1.3" stroke-linecap="round"/>
  </g>
  <use href="#side" transform="translate({2 * cfg['axis']:.2f} 0) scale(-1 1)"/>"""

    # bumpers: leaves growing up from the lower lip, fading toward the body
    fb0, fb1 = cfg["bumper_front"]
    rb0, rb1 = cfg["bumper_rear"]
    s_b = BUMPER_SCALE
    bw, bh = s_b * LW, s_b * LH
    front = f"""
  <g mask="url(#frontMask)">
    <use href="#leaves" transform="translate({512 + bw / 2:.2f} {fb0 - 60 + bh:.2f}) rotate(180) scale({s_b})"/>
  </g>
  <ellipse cx="512" cy="{fb0 - 40}" rx="420" ry="190" fill="url(#glow)"/>"""
    rear = f"""
  <g mask="url(#rearMask)">
    <use href="#leaves" transform="translate({512 - bw / 2:.2f} {rb1 + 60 - bh:.2f}) scale({s_b})"/>
  </g>
  <ellipse cx="512" cy="{rb1 + 40}" rx="420" ry="190" fill="url(#glow)"/>"""

    # --- logos ---------------------------------------------------------------
    placed, parts = {}, []

    def put(key, kind, cx, cy, h, rot):
        src, vb = logos[kind]
        svg, (w, hh) = inline_logo(src, vb, f"{key}-", cx, cy, h, rot)
        parts.append(svg)
        if rot % 180:
            w, hh = hh, w
        placed[key] = dict(kind=kind, box=(cx - w / 2, cy - hh / 2, cx + w / 2, cy + hh / 2))

    def put_split(key, cx, cy, h, rot, doors):
        """Landscape logo spanning both doors, split at the door gap.

        On the car the front door's rear edge meets the rear door's front
        edge, but in the template they're separated by a gap that is never
        shown. The part of the logo on the rear door is therefore moved back
        by the gap width (a slight shear, since the gap widens toward the
        beltline), so the lettering runs straight across the shut line.
        """
        src, vb = logos["landscape"]
        w = h * vb[2] / vb[3]                       # logo length, along the car
        # Fit the two door edges across the logo's own band (the doors' rounded
        # top corners lie outside it and would skew the fit). Within the band
        # both edges, and so the gap width, are straight to within ~1 px.
        band = np.arange(int(np.floor(cx - h / 2)), int(np.ceil(cx + h / 2)) + 1)
        fe = np.array([np.where(lab[:, c] == doors[0])[0].max() for c in band], float)
        rs = np.array([np.where(lab[:, c] == doors[1])[0].min() for c in band], float)
        fe_b, fe_a = np.polyfit(band, fe + 0.5, 1)   # +0.5: pixel edge, not pixel centre
        rs_b, rs_a = np.polyfit(band, rs - 0.5, 1)
        b, a = rs_b - fe_b, rs_a - fe_a               # gap width = a + b * x
        cols = np.array([band[0] - 30, band[-1] + 30], float)
        mid = (fe_a + rs_a) / 2 + (fe_b + rs_b) / 2 * cols
        top = cy - w / 2 - 60
        bot = cy + w / 2 + 80
        front_poly = " ".join([f"{cols[0]},{top}", f"{cols[-1]},{top}"]
                              + [f"{c},{m:.2f}" for c, m in zip(cols[::-1], mid[::-1])])
        rear_poly = " ".join([f"{c},{m:.2f}" for c, m in zip(cols, mid)]
                             + [f"{cols[-1]},{bot}", f"{cols[0]},{bot}"])
        svg, _ = inline_logo(src, vb, f"{key}a-", cx, cy, h, rot)
        svg_b, _ = inline_logo(src, vb, f"{key}b-", cx, cy, h, rot)
        parts.append(
            f'<clipPath id="{key}-front" clipPathUnits="userSpaceOnUse"><polygon points="{front_poly}"/></clipPath>'
            f'<clipPath id="{key}-rear" clipPathUnits="userSpaceOnUse"><polygon points="{rear_poly}"/></clipPath>'
            f'<g clip-path="url(#{key}-front)">{svg}</g>'
            f'<g clip-path="url(#{key}-rear)"><g transform="matrix(1 {b:.6f} 0 1 0 {a:.4f})">{svg_b}</g></g>')
        gap = a + b * cx
        placed[key] = dict(kind="landscape", gap=gap, front_edge=(fe_a, fe_b), rear_edge=(rs_a, rs_b),
                           box=(cx - h / 2, cy - w / 2, cx + h / 2, cy + w / 2 + gap))

    hl = cfg["hood_logo"]
    vb = logos[hl["kind"]][1]
    cx, cy, h = fit_in_panel(lab == cfg["hood"], vb[3] / vb[2], 0.25 * MARK_SHARE[hl["kind"]], hl["max_h"])
    put("hood", hl["kind"], cx, cy, h, 180)          # upright seen from the front
    hood_clear_top = cy - h / 2 - 0.25 * MARK_SHARE[hl["kind"]] * h
    dl = cfg["door_logo"]
    put_split("doorL", dl["cx"], dl["cy"], dl["height"], 90, cfg["doors_left"])       # driver side
    put_split("doorR", 2 * cfg["axis"] - dl["cx"], dl["cy"], dl["height"], -90, cfg["doors_right"])
    rl = cfg["rear_logo"]
    vb = logos[rl["kind"]][1]
    cx, cy, h = fit_in_panel(lab == cfg["rear_logo_panel"], vb[3] / vb[2], 0.25 * MARK_SHARE[rl["kind"]], rl["max_h"])
    put("rear", rl["kind"], cx, cy, h, 0)
    rear_clear_bottom = cy + h / 2 + 0.25 * h

    # hood glow from the front edge, ending before the logo's clear space
    hood_ys = np.where(lab == cfg["hood"])[0]
    gy = hood_ys.min() - 4
    gry = (hood_clear_top - 6 - gy) / 0.66
    hood = (f'<ellipse cx="512" cy="{gy:.1f}" rx="{2.6 * gry:.1f}" ry="{gry:.1f}" fill="url(#glowSoft)"/>'
            if gry >= 40 else "")      # too tight to read as a glow: leave the hood clean

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="{N}" height="{N}" viewBox="0 0 {N} {N}">
  <title>Databis wrap - {model}</title>
  <defs>
    <image id="leaves" width="{LW}" height="{LH}" preserveAspectRatio="none" href="{leaves_uri}"/>
    <radialGradient id="glow">
      <stop offset="0.07" stop-color="{RED}" stop-opacity="0.5"/>
      <stop offset="0.66" stop-color="{RED}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="glowSoft">
      <stop offset="0" stop-color="{RED}" stop-opacity="0.45"/>
      <stop offset="0.66" stop-color="{RED}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="hairGrad" gradientUnits="userSpaceOnUse" x1="0" y1="{L['front_to']}" x2="0" y2="{L['rear_from']}">
      <stop offset="0" stop-color="{RED}" stop-opacity="0"/>
      <stop offset="0.5" stop-color="{RED}" stop-opacity="0.8"/>
      <stop offset="1" stop-color="{RED}" stop-opacity="0"/>
    </linearGradient>
    <filter id="soft" filterUnits="userSpaceOnUse" x="-200" y="-200" width="{N + 400}" height="{N + 400}">
      <feGaussianBlur stdDeviation="{LEAF_BLUR}"/>
    </filter>
    <filter id="feather" filterUnits="userSpaceOnUse" x="-200" y="-200" width="{N + 400}" height="{N + 400}">
      <feGaussianBlur stdDeviation="22"/>
    </filter>
    <mask id="leafMask" maskUnits="userSpaceOnUse" x="-200" y="-200" width="{N + 400}" height="{N + 400}">
      <path d="{zone}" fill="#fff" filter="url(#soft)"/>
    </mask>
    <linearGradient id="fadeDown" gradientUnits="userSpaceOnUse" x1="0" y1="{fb0 + 55}" x2="0" y2="{fb1 - 2}">
      <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <mask id="frontMask" maskUnits="userSpaceOnUse" x="0" y="-100" width="{N}" height="400">
      <rect x="250" y="-100" width="524" height="400" fill="url(#fadeDown)" filter="url(#feather)"/>
    </mask>
    <linearGradient id="fadeUp" gradientUnits="userSpaceOnUse" x1="0" y1="{max(rb1 - 20, rear_clear_bottom + 65):.1f}" x2="0" y2="{rear_clear_bottom + 50:.1f}">
      <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <mask id="rearMask" maskUnits="userSpaceOnUse" x="0" y="0" width="{N}" height="{N + 200}">
      <rect x="250" y="{rb0 - 100}" width="524" height="400" fill="url(#fadeUp)" filter="url(#feather)"/>
      <!-- rear bumper ends and the liftgate's side wings, well clear of the rear logo -->
      <rect x="230" y="{cfg['wing_top']}" width="170" height="600" fill="#fff" filter="url(#feather)"/>
      <rect x="624" y="{cfg['wing_top']}" width="170" height="600" fill="#fff" filter="url(#feather)"/>
    </mask>
  </defs>
  <rect width="{N}" height="{N}" fill="{DARK}"/>
  {side}
  {front}
  {rear}
  {hood}
  {''.join(parts) if with_logos else ''}
</svg>
"""
    return svg, placed, lab


def export(svg_path, png_path, size):
    js = f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch();
  const p = await b.newPage({{ viewport: {{ width: {N}, height: {N} }}, deviceScaleFactor: {size / N} }});
  await p.goto('file://{svg_path}');
  await p.waitForTimeout(300);
  await p.screenshot({{ path: '{png_path}', clip: {{ x: 0, y: 0, width: {N}, height: {N} }} }});
  await b.close();
}})();"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
        f.write(js)
    subprocess.run(["node", f.name], check=True)
    os.unlink(f.name)


def build(model, logos_dir, leaves, out_dir):
    cfg = MODELS[model]
    svg, placed, lab = build_svg(model, logos_dir, leaves)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(os.path.abspath(out_dir), cfg["name"])
    open(base + ".svg", "w", encoding="utf-8").write(svg)
    export(base + ".svg", base + "_4096.png", EXPORT)
    big = Image.open(base + "_4096.png").convert("RGB")
    big.save(base + "_4096.png", optimize=True)
    big.resize((N, N), Image.LANCZOS).save(base + ".png", optimize=True)
    return base, placed, lab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logos", required=True)
    ap.add_argument("--leaves", required=True)
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--model", choices=list(MODELS) + ["all"], default="all")
    a = ap.parse_args()
    for m in (MODELS if a.model == "all" else [a.model]):
        base, placed, _ = build(m, a.logos, a.leaves, a.out)
        for ext in (".svg", "_4096.png", ".png"):
            print(f"{base}{ext}: {os.path.getsize(base + ext) / 1024:.0f} KB")
        for k, v in placed.items():
            print(f"   {k:6s} {v['kind']:9s} box={tuple(round(c) for c in v['box'])}")
