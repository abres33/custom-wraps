# Databis Custom Wraps

Databis® livery for the Tesla Paint Shop (Toybox → Paint Shop → Wraps), styled
after [databis.io](https://databis.io).

| Upload this (1024 px) | Master files | Template | Covers |
|---|---|---|---|
| `Databis_ModelY.png` | `Databis_ModelY.svg`, `Databis_ModelY_4096.png` | [`modely/`](../modely/) | 2023 Model Y Performance (all pre-2025 Model Y) |
| `Databis_Model3.png` | `Databis_Model3.svg`, `Databis_Model3_4096.png` | [`model3/`](../model3/) | 2021 and 2022 Model 3 Long Range (all pre-2024 Model 3) |

The 2021 and 2022 Model 3 share one template here. Tesla only publishes a
separate Model 3 template for 2024+ (Highland), and a separate Performance
Model Y template only for 2025+.

## Upload
Mobile app (v4.59.0+): **Creations → Wrap → Upload**, or copy the 1024 px PNG
into a `Wraps` folder on a USB drive. Tesla accepts 512–1024 px PNGs up to
1 MB; these are about 550 KB. The `_4096.png` and `.svg` files are masters for
Adobe or print and are too large for the car.

## Design
- **Dark base** `#1a1a28`, as on the website.
- **Cannabis leaf photography** from the databis.io footer, growing up from
  the rocker panels and both bumper lips and fading into the dark, the way the
  site's hero and footer do.
- **Red `#e5063e` radial glows** (the site's card glow) over the wheel arches
  and mirrors, and along the Model Y's hood edge.
- **Hairline accent**: a thin red-to-transparent line following the leaf line
  down each side.

## Logos and brand rules
- The official SVGs from SharePoint
  `BRANDING/2026_Sept_DatabisBranding/01 Logo Registered Trademark/svg`
  (Inverted Colour versions, for the dark background), inlined unchanged. Only
  their internal class/id names are prefixed, because the three files reuse
  the same names. They're scaled and turned so they read upright on the car.
- Hood: Portrait logo on the Model Y (158 px, above the 150 px minimum). The
  Model 3 hood can't fit it at the minimum size, so it uses the Logo Mark, as
  the guidelines direct.
- Doors: Landscape logo, 300 px long (the guideline minimum), spanning both
  doors on each side.
- Rear: Logo Mark.
- Every logo has its clear space (0.25× the logo-mark height). A check render
  without logos confirms each clear-space box is flat `#1a1a28` (within 2/255),
  with no leaves, glow or hairline inside.

## Rebuilding
`build_wrap.py` writes the SVG master, renders it in Chromium at 4096 px, and
downsamples to 1024 px. The logo SVGs and the leaf image aren't committed:

```bash
python3 databis/build_wrap.py \
  --logos  <dir with 09_portrait_inverted_colour.svg, 14_landscape_inverted_colour.svg, 04_mark_inverted_colour.svg> \
  --leaves <databis.io footer leaf image, 2880x2056> \
  --out databis          # needs numpy, pillow, scipy, Playwright + Chromium
```

Layout values (leaf line, glow positions, logo sizes) are in `MODELS` at the
top of the script. `preview_outlines.png` shows both wraps with and without
Tesla's panel outlines.
