#!/usr/bin/env python3
"""Render the Databis custom wrap for Tesla Model 3 (pre-2024) and Model Y (pre-2025).

Logos are NOT drawn here: they are the official Databis(R) artwork files from
SharePoint (BRANDING/2026_Sept_DatabisBranding/01 Logo Registered Trademark/pdf),
rasterized to transparent PNGs and composited unchanged (only scaled, and turned
so they read upright on the 3D car body). Colours come from the Databis Brand
Guidelines (updated September 2026).

Usage:
    python3 render_wrap.py --logos <dir with rasterized logo PNGs> --out <dir>

Expected logo files in --logos (rasterized from the official PDFs):
    09_portrait_inverted_colour.png
    14_landscape_inverted_colour.png
    04_mark_inverted_colour.png
"""
import argparse
import os

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# --- Databis brand palette (Brand Guidelines, Sept 2026, p.9) ---------------
DARK = np.array([0x1A, 0x1A, 0x28], float)    # Dark Background
NEON = np.array([0x00, 0xFF, 0x8F], float)    # Neon Green
PETROL = np.array([0x08, 0x7E, 0x8B], float)  # Petrol
RED = np.array([0xE5, 0x1F, 0x4E], float)     # Inverted Logo Colour

SS = 2       # supersampling factor
N = 1024     # template / output size


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def lerp(c0, c1, t):
    t = np.asarray(t)[..., None]
    return c0 * (1 - t) + c1 * t


# --- Per-model layout -------------------------------------------------------
# Panel ids come from labelling the white areas of each Tesla template.png
# (see panel_labels()). Coordinates are template pixels (1024 space).
MODELS = {
    "modely": dict(
        template="modely/template.png",
        out="Databis_ModelY.png",
        side_left=[3, 7, 11, 14], side_right=[2, 8, 12, 15],
        doors_left=[7, 11], doors_right=[8, 12],
        hood=6, front_bumper=1, rear_bumper=16, rear_logo_panel=13,
        mirrors=[9, 10],
        axis=513.0,                      # left/right mirror axis of the template
        # side stripe edge: (base, front kick, front kick end y, rear rise, rear start y, rear end y)
        edge=(76.0, 55.0, 230.0, 175.0, 690.0, 935.0),
        door_logo=dict(cx=145.0, cy=518.0, height=76.0),
        rear_logo=dict(kind="mark", max_h=84.0),
        # Hood fits the primary Portrait logo above its 150 px guideline minimum
        hood_logo=dict(kind="portrait", max_h=200.0),
        y_range=(8.0, 946.0),
    ),
    "model3": dict(
        template="model3/template.png",
        out="Databis_Model3.png",
        side_left=[3, 8, 14, 10], side_right=[2, 7, 13, 9],
        doors_left=[8, 14], doors_right=[7, 13],
        hood=6, front_bumper=1, rear_bumper=16, rear_logo_panel=15,
        mirrors=[11, 12],
        axis=514.5,
        edge=(85.0, 55.0, 330.0, 150.0, 770.0, 985.0),
        door_logo=dict(cx=154.0, cy=584.0, height=76.0),
        rear_logo=dict(kind="mark", max_h=80.0),
        # Hood is too narrow for the Portrait logo at its 150 px minimum (it
        # tops out at 136 px with the safe area), so per the guidelines the
        # Logo Mark is used instead.
        hood_logo=dict(kind="mark", max_h=130.0),
        y_range=(131.0, 994.0),
    ),
}


def panel_labels(template_path):
    """Label each wrappable panel (opaque white area) of a Tesla template."""
    a = np.array(Image.open(template_path).convert("RGBA")).astype(int)
    white = (a[..., 3] > 128) & (a[..., :3].min(-1) > 128)
    lab, _ = ndimage.label(white)
    # Grow every panel over the outline pixels next to it, so panel seams
    # sample the panel's own design instead of a dark gap.
    dist, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    grown = lab[iy, ix]
    grown[dist > 6] = 0
    return lab, grown


# Safe area = 0.25 x the height of the logo mark within the lockup (Brand
# Guidelines p.5). The mark is the top 68% of the Portrait lockup and the
# full height of the Mark and Landscape files.
MARK_SHARE = {"portrait": 0.68, "mark": 1.0, "landscape": 1.0}


def fit_in_panel(panel_mask, aspect, margin_frac, max_h):
    """Largest logo (height <= max_h) whose box plus safe area lies entirely
    inside the panel, centred on the panel's centreline.

    aspect = logo height / width; margin = margin_frac * logo height.
    Returns (cx, cy, height) in template units.
    """
    ys, xs = np.where(panel_mask)
    cx = (xs.min() + xs.max()) / 2
    h = max_h
    while h > 10:
        w = h / aspect
        mg = margin_frac * h
        x0, x1 = int(np.floor(cx - w / 2 - mg)), int(np.ceil(cx + w / 2 + mg))
        valid = []
        for cy in np.arange(ys.min(), ys.max(), 0.5):
            y0, y1 = int(np.floor(cy - h / 2 - mg)), int(np.ceil(cy + h / 2 + mg))
            if y0 >= 0 and y1 < N and panel_mask[y0:y1, x0:x1].all():
                valid.append(cy)
        if valid:
            return cx, (min(valid) + max(valid)) / 2, h
        h -= 0.5
    raise ValueError("logo does not fit")


def load_logo(path):
    im = Image.open(path).convert("RGBA")
    bb = im.split()[3].point(lambda v: 255 if v > 8 else 0).getbbox()
    return im.crop(bb)


def place(canvas, logo, cx, cy, w=None, h=None, rotate=0):
    """Scale (keeping aspect ratio), turn by a multiple of 90 deg, and composite.

    cx, cy, w, h are in 1024-template units; w/h refer to the logo's own
    (un-turned) width/height. Returns the placed box in template units.
    """
    lw, lh = logo.size
    if w is not None:
        s = w / lw
    else:
        s = h / lh
    pw, ph = max(1, round(lw * s * SS)), max(1, round(lh * s * SS))
    im = logo.resize((pw, ph), Image.LANCZOS)
    if rotate:
        im = im.rotate(rotate, expand=True)
    x0 = round(cx * SS - im.width / 2)
    y0 = round(cy * SS - im.height / 2)
    canvas.alpha_composite(im, (x0, y0))
    return (x0 / SS, y0 / SS, (x0 + im.width) / SS, (y0 + im.height) / SS), s


def render(model, logos_dir, out_dir):
    cfg = MODELS[model]
    lab, grown = panel_labels(os.path.join(REPO, cfg["template"]))
    G = np.kron(grown, np.ones((SS, SS), int))           # labels at SS resolution
    yy, xx = np.mgrid[0:N * SS, 0:N * SS]
    X = (xx + 0.5) / SS
    Y = (yy + 0.5) / SS

    img = np.empty((N * SS, N * SS, 3))
    img[:] = DARK

    def mask(ids):
        return np.isin(G, ids)

    ymin, ymax = cfg["y_range"]
    along = np.clip((Y - ymin) / (ymax - ymin), 0, 1)     # 0 = front, 1 = rear

    # --- side livery: stacked gradient stripes following one curved edge ----
    base, fk, fk_end, rise, r0, r1 = cfg["edge"]
    edge = base + fk * (1 - smoothstep(ymin, fk_end, Y)) + rise * smoothstep(r0, r1, Y)

    for side_ids, sign in ((cfg["side_left"], 1), (cfg["side_right"], -1)):
        m = mask(side_ids)
        # distance from the body bottom, in the mirrored frame for the right side
        xs = X if sign == 1 else 2 * cfg["axis"] - X
        d = edge - xs                                     # >0 below the stripe edge
        aa = 1.0 / SS

        def band(d0, d1):
            return np.clip((d - d0) / aa + 0.5, 0, 1) * np.clip((d1 - d) / aa + 0.5, 0, 1)

        # gradient colours along the car: petrol at the front -> neon at the rear
        g1 = lerp(lerp(PETROL, NEON, 0.55), NEON, smoothstep(0.0, 0.85, along))
        g2 = lerp(PETROL, lerp(PETROL, NEON, 0.7), smoothstep(0.1, 1.0, along))
        g3 = lerp(lerp(DARK, PETROL, 0.55), PETROL, smoothstep(0.2, 1.0, along))
        # deepest fill fades back to dark toward the rocker for a grounded look
        depth = np.clip(d / 70.0, 0, 1)
        g4 = lerp(g3, lerp(DARK, PETROL, 0.25), depth)

        layers = [
            (band(-11.0, -8.0), RED),           # red pinstripe above the sweep
            (band(0.0, 11.0), g1),              # neon stripe
            (band(14.0, 27.0), g2),             # petrol->neon stripe
            (band(30.0, 1e4), g4),              # deep petrol fill
        ]
        for a, col in layers:
            a = a * m
            if col.ndim == 1:
                col = np.broadcast_to(col, img.shape)
            img = img * (1 - a[..., None]) + col * a[..., None]

    # --- front & rear bumper lips: gradient glow at the lower edge ----------
    fb = mask([cfg["front_bumper"]])
    ys = np.where(lab == cfg["front_bumper"])[0]
    t = 1 - smoothstep(ys.min(), ys.min() + 60, Y)        # lower lip = top of piece
    col = lerp(PETROL, NEON, np.clip((np.abs(X - 512) / 260), 0, 1))
    img = np.where(fb[..., None], lerp(img, col, t * 0.9), img)

    rb = mask([cfg["rear_bumper"]])
    ys = np.where(lab == cfg["rear_bumper"])[0]
    t = smoothstep(ys.max() - 45, ys.max(), Y)            # lower lip = bottom of piece
    img = np.where(rb[..., None], lerp(img, col, t * 0.9), img)

    # --- mirrors: neon->petrol gradient accent -------------------------------
    mm = mask(cfg["mirrors"])
    ys_m = np.where(np.isin(lab, cfg["mirrors"]))[0]
    t = smoothstep(ys_m.min(), ys_m.max(), Y)
    img = np.where(mm[..., None], lerp(NEON, PETROL, t), img)

    # --- hood: soft petrol vignette at the edges only (logo stays on dark) --
    hm = mask([cfg["hood"]])
    hdist = ndimage.distance_transform_edt(np.kron(lab == cfg["hood"], np.ones((SS, SS), bool))) / SS
    t = (1 - smoothstep(0, 26, hdist)) * 0.55
    img = np.where(hm[..., None], lerp(img, PETROL, t), img)

    canvas = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

    # --- official logos -------------------------------------------------------
    portrait = load_logo(os.path.join(logos_dir, "09_portrait_inverted_colour.png"))
    landscape = load_logo(os.path.join(logos_dir, "14_landscape_inverted_colour.png"))
    mark = load_logo(os.path.join(logos_dir, "04_mark_inverted_colour.png"))

    files = {"portrait": portrait, "mark": mark, "landscape": landscape}
    placed = {}
    hl = cfg["hood_logo"]
    logo = files[hl["kind"]]
    cx, cy, h = fit_in_panel(lab == cfg["hood"], logo.size[1] / logo.size[0],
                             0.25 * MARK_SHARE[hl["kind"]], hl["max_h"])
    # Hood: turned 180 deg so it reads upright when looking at the car's front
    placed["hood"] = place(canvas, logo, cx, cy, h=h, rotate=180)
    dl = cfg["door_logo"]
    # Driver side (left column): turned 90 deg clockwise, tops toward the roofline
    placed["door_left"] = place(canvas, landscape, dl["cx"], dl["cy"], h=dl["height"], rotate=-90)
    # Passenger side (right column): turned 90 deg counter-clockwise
    placed["door_right"] = place(canvas, landscape, 2 * cfg["axis"] - dl["cx"], dl["cy"],
                                 h=dl["height"], rotate=90)
    rl = cfg["rear_logo"]
    logo = files[rl["kind"]]
    cx, cy, h = fit_in_panel(lab == cfg["rear_logo_panel"], logo.size[1] / logo.size[0],
                             0.25 * MARK_SHARE[rl["kind"]], rl["max_h"])
    placed["rear"] = place(canvas, logo, cx, cy, h=h)

    out = canvas.resize((N, N), Image.LANCZOS).convert("RGB")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, cfg["out"])
    out.save(path, optimize=True)
    return path, placed, lab, landscape.size, mark.size, portrait.size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logos", required=True)
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--model", choices=list(MODELS) + ["all"], default="all")
    args = ap.parse_args()
    for m in (MODELS if args.model == "all" else [args.model]):
        path, placed, *_ = render(m, args.logos, args.out)
        print(m, "->", path, f"{os.path.getsize(path) / 1024:.0f} KB")
        for k, (box, s) in placed.items():
            print(f"   {k:11s} box={tuple(round(v) for v in box)}")
