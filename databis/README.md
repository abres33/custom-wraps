# Databis Custom Wraps

Databis® livery for the Tesla Paint Shop (Toybox → Paint Shop → Wraps).

| File | Template | Covers |
|---|---|---|
| `Databis_ModelY.png` | [`modely/`](../modely/) | 2023 Model Y Performance (all pre-2025 Model Y) |
| `Databis_Model3.png` | [`model3/`](../model3/) | 2021 and 2022 Model 3 Long Range (all pre-2024 Model 3) |

The 2021 and 2022 Model 3 share one template here. Tesla only publishes a
separate Model 3 template for 2024+ (Highland), and a separate Performance
Model Y template only for 2025+.

## Upload
Mobile app (v4.59.0+): **Creations → Wrap → Upload**, or copy the PNG into a
`Wraps` folder on a USB drive. Both files are 1024×1024 PNGs, about 120 KB each,
so they're within Tesla's 1 MB / 30-character-name limits.

## Brand compliance
- **Logos:** official artwork from SharePoint
  `BRANDING/2026_Sept_DatabisBranding/01 Logo Registered Trademark/pdf`, used
  unmodified (only scaled, and turned so each reads upright on the car body).
  The *Inverted Colour* variants are used because the wrap is on the Dark
  Background colour (Brand Guidelines p.8).
  - Hood: Portrait logo on the Model Y (158 px, above the 150 px minimum).
    The Model 3 hood is too narrow for the Portrait logo at its minimum size,
    so it uses the Logo Mark, as the guidelines direct.
  - Doors: Landscape logo, 300 px long (the guideline minimum), spanning both doors.
  - Rear: Logo Mark.
  - Each logo has a clear space of at least 0.25× the logo-mark height, sits
    inside its panel, and is on plain dark background, never on the gradients.
- **Colours (p.9):** Dark Background `#1a1a28`, Petrol `#087e8b`, Neon Green
  `#00ff8f`, Inverted Logo Colour `#e51f4e` (pinstripe). The gradients blend
  only between brand colours.

## Regenerating
`render_wrap.py` rebuilds both wraps from the Tesla templates. The logo PNGs
aren't committed; rasterize the official PDFs with transparency first:

```bash
pdftocairo -png -transp -singlefile -r 600 "09 - Databis - Logo Portrait - Inverted Colour.pdf" logos/09_portrait_inverted_colour
pdftocairo -png -transp -singlefile -r 600 "14 - Databis - Logo Landscape - Inverted Colour.pdf" logos/14_landscape_inverted_colour
pdftocairo -png -transp -singlefile -r 600 "04 - Databis - Logo Mark - Inverted Colour.pdf" logos/04_mark_inverted_colour
python3 databis/render_wrap.py --logos logos --out databis   # needs numpy, pillow, scipy
```

`preview_outlines.png` shows both wraps with and without Tesla's panel outlines.
