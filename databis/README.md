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
1 MB; these are about 850 KB. The `_4096.png` and `.svg` files are masters for
Adobe or print and are too large for the car.

## Design
- **Dark base** `#1a1a28`, as on the website.
- **Cannabis leaf photography** from the databis.io footer, re-toned as a
  duotone from `#1a1a28` to `#e5063e`, covering the whole body.
- **Soft dark pocket around each logo**: the smallest ellipse that holds the
  logo's clear space, so there are no straight edges or corners. Moving
  outward, the colour goes dark → soft red glow → full leaves over about
  120 px. The fades follow the distance from each logo, not panel shapes, so
  no fade edge lines up with a door or fender seam.
- **Hood-to-fender seams matched.** On the car the hood's sides meet the tops
  of the front fenders, but in the template they're far apart. So each
  fender's top edge copies the look of the hood edge it meets, then blends
  into full leaves over 70 px. Measured on the renders, the two sides of that
  seam match to within about 10/255 all along it.
- **Red `#e5063e` radial glows** (the site's card glow) over the wheel arches
  and mirrors, and along the Model Y's hood edge.

## Logos and brand rules
- The official SVGs from SharePoint
  `BRANDING/2026_Sept_DatabisBranding/01 Logo Registered Trademark/svg`
  (Inverted Colour versions, for the dark background), inlined unchanged. Only
  their internal class/id names are prefixed, because the three files reuse
  the same names. They're scaled and turned so they read upright on the car.
- Hood: Portrait logo on the Model Y (158 px, above the 150 px minimum). The
  Model 3 hood can't fit it at the minimum size, so it uses the Logo Mark, as
  the guidelines direct.
- Doors: Landscape logo, 300 px long on the Model Y (the guideline minimum),
  ~285 px on the Model 3 (see below), spanning both
  doors on each side and **split at the door gap**. In the template the front
  and rear doors are separated by a 10–14 px gap that the car never shows,
  while on the car their edges meet. So the part of the logo on the rear door
  is moved back by the measured gap width (a slight shear, because the gap
  widens toward the beltline) plus 5 px. Those 5 px are texture the 3D doors'
  edges hide as they curl into the shut line (about 2.5 px each side),
  measured from on-car screenshots where a ~5 px sliver of a letter went
  missing.
  - Tesla's model still draws the shut line itself as a thin dark line, so
    any letter crossing it shows a cut. **Passenger side:** the mark faces
    the rear, so the logo is placed with the shut line in the empty space
    between the mark and the D. No letter crosses it, and the mark sits
    clear of the curve over the rear wheel. The position was chosen by
    scanning for the largest worst-case clearance (shut line to the D and to
    the mark, S to the door's visible leading edge): ~11 px on the Model Y.
    The Model 3's front door is shorter, so its wordmark is 5% smaller
    (~285 px long, on both sides), which gives ≥ 8.7 px clearance. **Driver side:** the
    mark faces forward, and at full size the wordmark can't fit on the rear
    door, so the shut line crosses the T. Both are known trade-offs of
    keeping the full size on the driver side.
  - `preview_door_gap_closed.png` simulates all four door logos as the car
    shows them: gap closed, shut line drawn. In the flat PNG this shows up as a doubled slice of letter inside the
  gap. That's expected. `preview_door_gap_closed.png` shows all four door
  logos with the gap closed, the way the car displays them.
- Rear: no logo. On the car the liftgate folds over its lower lip right
  where a badge would sit, and Tesla's own badge lands on top of it, so the
  rear carries just the leaves and glow.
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
