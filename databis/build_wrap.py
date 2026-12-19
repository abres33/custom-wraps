#!/usr/bin/env python3
"""Build the Databis custom wraps for Tesla Model Y (pre-2025) and
Model 3 (pre-2024) as SVG masters, then export PNGs.

Style follows databis.io: dark #1a1a28 base, the site's cannabis leaf
photography (re-toned to brand red) over the whole body, fading through a
soft #e5063e glow into dark space around each logo. The fades follow the
distance from each logo's clear space, not panel shapes. Logos are the official Databis(R) SVG artwork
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
        hood=6, axis=513.0, y_range=(8.0, 946.0),
        doors_left=(7, 11), doors_right=(8, 12),          # (front door, rear door)
        fenders=(3, 2),                                   # (driver, passenger)
        # passenger_seam_u: on the passenger side the mark faces the rear, so the
        # logo is placed with the door gap in the empty space between the mark
        # and the D (logo units from the mark's end; that space runs 130-200),
        # so no letter crosses the gap. Values chosen by scanning for the
        # largest worst-case clearance (shut line to D and to mark, S to the
        # door's visible leading edge). The driver side keeps cy.
        door_logo=dict(cx=145.0, cy=512.0, height=76.0, passenger_seam_u=170.0),
        hood_logo=dict(kind="portrait", max_h=200.0),
        glows=[(85, 190, 170), (175, 905, 230)],    # front wheel arch, rear quarter
        mirror=(260, 427),
        bumper_front=(8, 148), bumper_rear=(890, 1017),
    ),
    "model3": dict(
        template="model3/template.png", name="Databis_Model3",
        hood=6, axis=514.5, y_range=(131.0, 994.0),
        doors_left=(8, 14), doors_right=(7, 13),
        fenders=(3, 2),
        # Shorter front door: at the full 76 px the shut line could not clear
        # both the D and the door's leading edge, so the Model 3 wordmark is
        # 5% smaller (72.2 px, ~285 px long) on both sides.
        door_logo=dict(cx=154.0, cy=576.0, height=72.2, passenger_seam_u=174.5),
        # The hood is too narrow for the Portrait logo at its 150 px minimum
        # (136 px max with the clear space), so per the guidelines the Logo
        # Mark is used instead.
        hood_logo=dict(kind="mark", max_h=130.0),
        glows=[(105, 290, 170), (150, 920, 230)],
        mirror=(272, 449),
        bumper_front=(25, 165), bumper_rear=(879, 1017),
    ),
}

# Around each logo there is a dark pocket: the smallest ellipse that holds
# the logo's whole clear space (so it is flat dark, and has no straight
# edges or corners). Outside it, by distance d in template px:
#   leaves build up from d = 10 to 120, and a soft red glow rises over the
#   first 50 px and fades out by 170: leaves -> red glow -> dark.
LEAF_FADE = (10.0, 120.0)
GLOW_RISE = 50.0
GLOW_FALL = (70.0, 170.0)
GLOW_PEAK = 0.4
MASK_RES = 2048
SEAM_BLEND = 70.0         # fender band (template px) that takes on the hood edge's look
# The 3D doors' edges curl into the shut line, so about 2.5 px of texture next
# to each door edge is never seen from the side. Measured on the car (a ~5 px
# sliver went missing from the letter at the gap), so the logo's rear-door part
# is shifted by the template gap plus this much.
DOOR_EDGE_HIDDEN = 5.0
SEAM_LEAF = 0.5           # the hood edge sits over a sparser part of the leaf photo, so at
                          # the same mask value it shows about half the leaves of the fender
LEAF_SCALE = 0.5          # leaf photo scale on the sides (template px per image px)
BUMPER_SCALE = 0.36       # leaf photo scale on the bumpers


def match_hood_seams(masks, lab, cfg):
    """Make each front fender's top edge match the hood edge it meets.

    On the car the hood's side edges meet the tops of the front fenders,
    but in the template those pieces are far apart, so a fade that is smooth
    in the flat image would still jump at that seam. Along each fender's top
    edge the masks copy the adjoining hood edge's values, then blend back to
    their own values over SEAM_BLEND px down the fender.
    """
    k = MASK_RES // N
    L2 = np.kron(lab, np.ones((k, k), int))
    hood = L2 == cfg["hood"]
    rows_h = np.where(hood.any(1))[0]
    X = np.arange(MASK_RES)[None, :]
    out = [m.copy() for m in masks]
    for side, fid in zip((1, -1), cfg["fenders"]):          # 1: driver (template left)
        fen = L2 == fid
        rows_f = np.where(fen.any(1))[0]
        if side == 1:
            xh = hood[rows_h].argmax(1) + 3 * k                         # just inside the hood's left edge
            xe = np.array([np.where(fen[y])[0].max() for y in rows_f])  # fender's top (inboard) edge
        else:
            xh = MASK_RES - 1 - hood[rows_h][:, ::-1].argmax(1) - 3 * k
            xe = np.array([np.where(fen[y])[0].min() for y in rows_f])
        # front of fender <-> front of hood, rear <-> rear (linear along the car)
        yh = rows_h.min() + (rows_f - rows_f.min()) * (np.ptp(rows_h) / np.ptp(rows_f))
        dist = (xe[:, None] - X) * side                       # px from the fender's top edge
        w = smoothstep(0, SEAM_BLEND * k, dist)
        f = fen[rows_f]
        for o, m, scale in zip(out, masks, (SEAM_LEAF, 1.0)):
            edge = scale * np.interp(yh, rows_h, m[rows_h, xh])
            blended = edge[:, None] * (1 - w) + m[rows_f] * w
            o[rows_f] = np.where(f, blended, o[rows_f])   # keep the other side's changes
    return out


def fade_masks(placed, lab, cfg):
    """Greyscale mask images (data URIs) for the leaves and the red glow.

    Both depend only on the distance to the dark pocket around the nearest
    logo, never on panel shapes, so no fade edge lines up with a door or
    hood seam.
    """
    g = (np.arange(MASK_RES) + 0.5) * N / MASK_RES
    X, Y = np.meshgrid(g, g)
    d = np.full(X.shape, np.inf)
    for key, v in placed.items():
        x0, y0, x1, y1 = v["box"]
        if key.startswith("door"):
            markh = x1 - x0                         # turned 90 deg: logo height runs along x
        else:
            markh = (y1 - y0) * MARK_SHARE[v["kind"]]
        mg = 0.25 * markh
        x0, y0, x1, y1 = x0 - mg, y0 - mg, x1 + mg, y1 + mg
        # smallest ellipse holding the clear-space box: semi-axes sqrt(2) x half-size
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        A, B = (x1 - x0) / 2 * np.sqrt(2), (y1 - y0) / 2 * np.sqrt(2)
        u, v = (X - cx) / A, (Y - cy) / B
        r = np.hypot(u, v)
        grad = np.hypot(u / A, v / B) / np.maximum(r, 1e-9)   # |grad r|
        d = np.minimum(d, np.maximum(r - 1, 0) / grad)       # ~ distance outside the ellipse
    leaf = smoothstep(*LEAF_FADE, d)
    glow = GLOW_PEAK * smoothstep(0, GLOW_RISE, d) * (1 - smoothstep(*GLOW_FALL, d))
    leaf, glow = match_hood_seams((leaf, glow), lab, cfg)
    # Final rule: nothing enters a logo's pocket (which holds its clear space),
    # whatever else (seam blending, glows) put there.
    keep_out = smoothstep(0, 12, d)
    leaf, glow = leaf * keep_out, glow * keep_out

    def uri(a):
        buf = io.BytesIO()
        Image.fromarray(np.round(a * 255).astype(np.uint8), "L").save(buf, "PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return uri(leaf), uri(glow), uri(keep_out)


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
def build_svg(model, logos_dir, leaves_path, with_logos=True):
    cfg = MODELS[model]
    lab = panel_labels(os.path.join(REPO, cfg["template"]))
    logos = {k: load_logo_svg(os.path.join(logos_dir, f)) for k, f in LOGO_FILES.items()}

    leaves = duotone_leaves(Image.open(leaves_path))
    LW, LH = leaves.size
    buf = io.BytesIO()
    leaves.save(buf, "JPEG", quality=90)
    leaves_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    # --- leaf layers ----------------------------------------------------------
    # The site's leaf photo laid over the whole body: on each side turned so
    # the dense growth faces the rocker, on the bumpers growing up from the
    # lower lips. Every copy is opaque with a #1a1a28 background, so they're
    # combined with "lighten": the background vanishes and only leaves add up.
    ax = cfg["axis"]
    s_side = LEAF_SCALE
    tx, ty = -10 + s_side * LH, -200
    side_img = (f'<use href="#leaves" transform="translate({tx:.2f} {ty:.2f}) '
                f'rotate(90) scale({s_side:.5f})"/>')
    fb0, fb1 = cfg["bumper_front"]
    rb0, rb1 = cfg["bumper_rear"]
    s_b = BUMPER_SCALE
    bw, bh = s_b * LW, s_b * LH
    blend = 'style="mix-blend-mode:lighten"'
    leaf_layers = f"""
    <g mask="url(#halfL)" {blend}>{side_img}</g>
    <g mask="url(#halfR)" {blend}><g transform="translate({2 * ax:.2f} 0) scale(-1 1)">{side_img}</g></g>
    <g mask="url(#frontFade)" {blend}><use href="#leaves" transform="translate({512 + bw / 2:.2f} {fb0 - 60 + bh:.2f}) rotate(180) scale({s_b})"/></g>
    <g mask="url(#rearFade)" {blend}><use href="#leaves" transform="translate({512 - bw / 2:.2f} {rb1 + 60 - bh:.2f}) scale({s_b})"/></g>"""

    # red light over the wheel arches and mirrors (the site's card glow), both sides
    mx, my = cfg["mirror"]
    glow_spots = [(gx, gy, gr, gr) for gx, gy, gr in cfg["glows"]] + [(mx, my, 70, 48)]
    glows = "".join(f'<ellipse cx="{x:.1f}" cy="{y}" rx="{rx}" ry="{ry}" fill="url(#glow)"/>'
                    for gx, y, rx, ry in glow_spots for x in (gx, 2 * ax - gx))

    # --- logos ---------------------------------------------------------------
    placed, parts = {}, []

    def put(key, kind, cx, cy, h, rot):
        src, vb = logos[kind]
        svg, (w, hh) = inline_logo(src, vb, f"{key}-", cx, cy, h, rot)
        parts.append(svg)
        if rot % 180:
            w, hh = hh, w
        placed[key] = dict(kind=kind, box=(cx - w / 2, cy - hh / 2, cx + w / 2, cy + hh / 2))

    def put_split(key, cx, cy, h, rot, doors, seam_u=None):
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
        b, a = rs_b - fe_b, rs_a - fe_a + DOOR_EDGE_HIDDEN   # hidden width = a + b * x
        if seam_u is not None:
            # Mark at the rear end (rot -90): put the front door's last visible
            # line (its edge, less the part curled into the shut line) seam_u
            # logo units in from the mark's end.
            seam_y = fe_a + fe_b * cx - DOOR_EDGE_HIDDEN / 2
            cy = seam_y + seam_u * (h / vb[3]) - w / 2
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
        placed[key] = dict(kind="landscape", gap=gap, front_edge=(fe_a, fe_b), rear_edge=(rs_a, rs_b), cy=cy,
                           box=(cx - h / 2, cy - w / 2, cx + h / 2, cy + w / 2 + gap))

    hl = cfg["hood_logo"]
    vb = logos[hl["kind"]][1]
    cx, cy, h = fit_in_panel(lab == cfg["hood"], vb[3] / vb[2], 0.25 * MARK_SHARE[hl["kind"]], hl["max_h"])
    put("hood", hl["kind"], cx, cy, h, 180)          # upright seen from the front
    hood_clear_top = cy - h / 2 - 0.25 * MARK_SHARE[hl["kind"]] * h
    dl = cfg["door_logo"]
    put_split("doorL", dl["cx"], dl["cy"], dl["height"], 90, cfg["doors_left"])       # driver side
    put_split("doorR", 2 * cfg["axis"] - dl["cx"], dl["cy"], dl["height"], -90, cfg["doors_right"],
              seam_u=dl.get("passenger_seam_u"))
    # No rear logo: on the car the liftgate folds over its lower lip right
    # where a badge would sit, and Tesla's own badge lands on top of it.

    # hood glow from the front edge, ending before the logo's clear space
    hood_ys = np.where(lab == cfg["hood"])[0]
    gy = hood_ys.min() - 4
    gry = (hood_clear_top - 6 - gy) / 0.66
    hood = (f'<ellipse cx="512" cy="{gy:.1f}" rx="{2.6 * gry:.1f}" ry="{gry:.1f}" fill="url(#glowSoft)"/>'
            if gry >= 40 else "")      # too tight to read as a glow: leave the hood clean

    leaf_mask, glow_mask, keep_out_mask = fade_masks(placed, lab, cfg)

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
    <!-- each side's leaves stay on their own half of the car -->
    <linearGradient id="halfGradL" gradientUnits="userSpaceOnUse" x1="{ax - 40:.1f}" y1="0" x2="{ax + 40:.1f}" y2="0">
      <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="halfGradR" gradientUnits="userSpaceOnUse" x1="{ax - 40:.1f}" y1="0" x2="{ax + 40:.1f}" y2="0">
      <stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="1" stop-color="#fff"/>
    </linearGradient>
    <mask id="halfL" maskUnits="userSpaceOnUse" x="-200" y="-200" width="{N + 400}" height="{N + 400}">
      <rect x="-200" y="-200" width="{N + 400}" height="{N + 400}" fill="url(#halfGradL)"/>
    </mask>
    <mask id="halfR" maskUnits="userSpaceOnUse" x="-200" y="-200" width="{N + 400}" height="{N + 400}">
      <rect x="-200" y="-200" width="{N + 400}" height="{N + 400}" fill="url(#halfGradR)"/>
    </mask>
    <!-- the bumper leaf images fade out toward the middle of the car, so their edges never show -->
    <linearGradient id="frontGrad" gradientUnits="userSpaceOnUse" x1="0" y1="{fb1 + 30}" x2="0" y2="{fb1 + 230}">
      <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="rearGrad" gradientUnits="userSpaceOnUse" x1="0" y1="{rb0 - 30}" x2="0" y2="{rb0 - 230}">
      <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
    </linearGradient>
    <mask id="frontFade" maskUnits="userSpaceOnUse" x="-200" y="-200" width="{N + 400}" height="{N + 400}">
      <rect x="-200" y="-200" width="{N + 400}" height="{N + 400}" fill="url(#frontGrad)"/>
    </mask>
    <mask id="rearFade" maskUnits="userSpaceOnUse" x="-200" y="-200" width="{N + 400}" height="{N + 400}">
      <rect x="-200" y="-200" width="{N + 400}" height="{N + 400}" fill="url(#rearGrad)"/>
    </mask>
    <!-- fades by distance from the dark pocket around each logo (see fade_masks) -->
    <mask id="leafFade" maskUnits="userSpaceOnUse" x="0" y="0" width="{N}" height="{N}">
      <image width="{N}" height="{N}" preserveAspectRatio="none" href="{leaf_mask}"/>
    </mask>
    <mask id="keepOut" maskUnits="userSpaceOnUse" x="0" y="0" width="{N}" height="{N}">
      <image width="{N}" height="{N}" preserveAspectRatio="none" href="{keep_out_mask}"/>
    </mask>
    <mask id="glowFade" maskUnits="userSpaceOnUse" x="0" y="0" width="{N}" height="{N}">
      <image width="{N}" height="{N}" preserveAspectRatio="none" href="{glow_mask}"/>
    </mask>
  </defs>
  <rect width="{N}" height="{N}" fill="{DARK}"/>
  <rect width="{N}" height="{N}" fill="{RED}" mask="url(#glowFade)"/>
  <g mask="url(#leafFade)" style="isolation:isolate">{leaf_layers}
  </g>
  <g mask="url(#keepOut)">{glows}
  {hood}</g>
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
