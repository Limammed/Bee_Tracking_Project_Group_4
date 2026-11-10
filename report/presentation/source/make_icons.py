"""Render the Font Awesome Free icons used in the pipelines -> assets/icons/<name>_<color>.png.

Icons: Font Awesome Free (https://fontawesome.com), license CC BY 4.0.

    pip install fontawesomefree cairosvg
    python report/presentation/source/make_icons.py
"""
import os
from pathlib import Path

import cairosvg
import fontawesomefree

ICONS = ["layer-group", "diagram-project", "crosshairs", "filter", "vector-square", "crop-simple", "tags",
         "film", "magnifying-glass", "chart-line", "link", "fingerprint", "sliders", "circle-half-stroke",
         "draw-polygon", "route", "database", "list-check", "chart-pie", "clone", "expand"]
COLORS = {"navy": "#1D3557", "amber": "#F4A300", "teal": "#2A9D8F", "slate": "#6B7280"}
SRC = Path(fontawesomefree.__file__).parent / "static/fontawesomefree/svgs/solid"
OUT = Path(__file__).parent / "assets/icons"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ICONS:
        svg = (SRC / f"{name}.svg").read_text()
        for cname, hexcol in COLORS.items():
            colored = svg.replace("<svg ", f'<svg fill="{hexcol}" ', 1)
            cairosvg.svg2png(bytestring=colored.encode(), write_to=str(OUT / f"{name}_{cname}.png"), output_height=256)
    print(f"{len(ICONS) * len(COLORS)} icons -> {OUT}")


if __name__ == "__main__":
    main()
