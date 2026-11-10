"""Approximate renderer for QA without LibreOffice (NOT a faithful PowerPoint render).

Text is laid out with DejaVu Sans, which is ~8-10 % wider than Arial, so a box that fits here
fits in PowerPoint/Canva too (conservative). Reports text that overflows its box or the slide.
"""
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Emu

DPI = 110
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fc = {}


def font(pt, bold):
    k = (round(pt * DPI / 72), bold)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONT_B if bold else FONT_R, k[0])
    return _fc[k]


def px(emu):
    return int(Emu(emu).inches * DPI)


def rgb(c, default=(0, 0, 0)):
    try:
        return tuple(bytes.fromhex(str(c.rgb)))
    except Exception:
        return default


def layout_tf(tf, width_px):
    """Return list of lines: (segments[(text, font, color)], height)."""
    lines = []
    for p in tf.paragraphs:
        words = []
        bullet = p._p.pPr is not None and p._p.pPr.find(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None
        size_line = 12
        for r in p.runs:
            f = r.font
            size = f.size.pt if f.size else 18
            size_line = max(size_line, size)
            fnt = font(size, bool(f.bold))
            col = rgb(f.color) if f.color and f.color.type is not None else (0, 0, 0)
            for i, part in enumerate(r.text.split("\n")):
                if i:
                    words.append(("\n", fnt, col))
                for w in part.split(" "):
                    words.append((w + " ", fnt, col))
        indent = int(0.22 * DPI) if bullet else 0
        cur, cur_w = [], indent
        lh = int(size_line * DPI / 72 * 1.2)
        out = []
        for w, fnt, col in words:
            if w == "\n":
                out.append(cur); cur, cur_w = [], indent; continue
            ww = fnt.getlength(w)
            if cur and cur_w + ww - fnt.getlength(" ") > width_px:
                out.append(cur); cur, cur_w = [], indent
            cur.append((w, fnt, col)); cur_w += ww
        out.append(cur)
        for j, segs in enumerate(out):
            lines.append((segs, lh, indent, bullet and j == 0))
        sa = p.space_after.pt if p.space_after is not None else 0
        lines.append(([], int(sa * DPI / 72), 0, False))
    return lines


def draw_text(d, tf, x, y, w, h, align_center=False, anchor="t", name="", problems=None, sw=0, shp_h=None):
    ml = px(tf.margin_left) if tf.margin_left is not None else int(0.1 * DPI)
    mr = px(tf.margin_right) if tf.margin_right is not None else int(0.1 * DPI)
    mt = px(tf.margin_top) if tf.margin_top is not None else int(0.05 * DPI)
    lines = layout_tf(tf, w - ml - mr)
    total = sum(l[1] for l in lines[:-1]) if lines else 0
    a = str(tf.vertical_anchor) if tf.vertical_anchor is not None else ""
    cy = y + mt
    if "MIDDLE" in a or anchor == "m":
        cy = y + (h - total) // 2
    for segs, lh, ind, bul in lines:
        lw = sum(f.getlength(t) for t, f, _ in segs)
        cx = x + ml + ind
        if segs and align_center:
            cx = x + (w - lw) // 2
        if segs and str(tf.paragraphs[0].alignment).startswith("RIGHT"):
            cx = x + w - mr - lw
        if bul:
            d.text((x + ml, cy), "•", font=segs[0][1], fill=segs[0][2])
        for t, f, c in segs:
            d.text((cx, cy), t, font=f, fill=c)
            cx += f.getlength(t)
        cy += lh
    if problems is not None and total > h + 2:
        problems.append(f"  overflow {total - h:+d}px  '{name}': {tf.text[:50]!r}")
    if problems is not None and y + total > sw:
        problems.append(f"  off-slide bottom '{name}'")
    return total


def draw_chart(d, ch, x, y, w, h):
    """Rough chart drawing (bars / XY lines) using the chart's own axis limits."""
    d.rectangle([x, y, x + w, y + h], outline=(230, 230, 230))
    try:
        title = ch.chart_title.text_frame.text if ch.has_title else ""
    except Exception:
        title = ""
    d.text((x + 10, y + 6), title, font=font(13, True), fill=(31, 41, 55))
    va = ch.value_axis
    lo = va.minimum_scale or 0
    hi = va.maximum_scale or 1
    px0, py0, px1, py1 = x + 45, y + 35, x + w - 10, y + h - (55 if ch.has_legend else 30)
    def Y(v):
        return py1 - (v - lo) / (hi - lo) * (py1 - py0)
    plot = ch.plots[0]
    series = list(plot.series)
    cols = []
    for s in series:
        try:
            c = rgb(s.format.fill.fore_color)
        except Exception:
            try:
                c = rgb(s.format.line.color)
            except Exception:
                c = (120, 120, 120)
        cols.append(c)
    if "XY" in str(ch.chart_type) or "SCATTER" in str(ch.chart_type):
        xa = ch.category_axis
        xlo, xhi = xa.minimum_scale or 0, xa.maximum_scale or 100
        for s, c in zip(series, cols):
            pts = [(px0 + (xv - xlo) / (xhi - xlo) * (px1 - px0), Y(yv)) for xv, yv in zip(s.iter_values() if False else [float(v) for v in s._element.xpath('./c:xVal//c:v/text()')], s.values)]
            if len(pts) > 1:
                d.line(pts, fill=c, width=3)
    else:
        cats = list(plot.categories)
        cw = (px1 - px0) / len(cats)
        bw = cw * 0.75 / len(series)
        for ci, cat in enumerate(cats):
            for si, s in enumerate(series):
                v = s.values[ci]
                c = cols[si]
                try:
                    pc = s.points[ci].format.fill
                    if pc.type == 1:
                        c = rgb(pc.fore_color)
                except Exception:
                    pass
                bx = px0 + ci * cw + cw * 0.125 + si * bw
                d.rectangle([bx, Y(v), bx + bw - 3, py1], fill=c)
                d.text((bx, Y(v) - 16), f"{v:.2f}", font=font(9, False), fill=(31, 41, 55))
            d.text((px0 + ci * cw + cw * 0.2, py1 + 4), str(cat), font=font(10, False), fill=(31, 41, 55))
    if ch.has_legend:
        lx = x + 20
        for s, c in zip(series, cols):
            d.rectangle([lx, y + h - 24, lx + 12, y + h - 12], fill=c)
            d.text((lx + 16, y + h - 27), s.name, font=font(10, False), fill=(31, 41, 55))
            lx += 30 + font(10, False).getlength(s.name)


def render(path, outdir):
    prs = Presentation(path)
    W, H = px(prs.slide_width), px(prs.slide_height)
    outdir = Path(outdir); outdir.mkdir(exist_ok=True)
    for n, slide in enumerate(prs.slides, 1):
        bgc = (255, 255, 255)
        try:
            bgc = rgb(slide.background.fill.fore_color)
        except Exception:
            pass
        img = Image.new("RGB", (W, H), bgc)
        d = ImageDraw.Draw(img)
        problems = []
        for shp in slide.shapes:
            x, y, w, h = px(shp.left), px(shp.top), px(shp.width), px(shp.height)
            if x + w > W + 1 or y + h > H + 1 or x < 0 or y < 0:
                problems.append(f"  outside slide: '{shp.name}' ({x},{y},{w},{h})")
            st = shp.shape_type
            if shp.__class__.__name__ == "Connector":
                x1, y1, x2, y2 = px(shp.begin_x), px(shp.begin_y), px(shp.end_x), px(shp.end_y)
                col = rgb(shp.line.color, (150, 150, 150))
                L = max(abs(x2 - x1), 1)
                for k in range(0, L, 10):
                    d.line([(x1 + k, y1), (min(x1 + k + 6, x2), y2)], fill=col, width=2)
                d.polygon([(x2, y2), (x2 - 9, y2 - 5), (x2 - 9, y2 + 5)], fill=col)
                continue
            if st == MSO_SHAPE_TYPE.PICTURE or (st == MSO_SHAPE_TYPE.MEDIA):
                try:
                    blob = shp.image.blob if st == MSO_SHAPE_TYPE.PICTURE else None
                    if blob is None:
                        rid = shp._element.xpath(".//a:blip/@r:embed")[0]
                        blob = slide.part.related_part(rid).blob
                    im = Image.open(BytesIO(blob)).convert("RGBA")
                    _bg = Image.new("RGBA", im.size, (255, 255, 255, 255)); _bg.alpha_composite(im); im = _bg.convert("RGB")
                    if st == MSO_SHAPE_TYPE.PICTURE:
                        W0, H0 = im.size
                        im = im.crop((int(shp.crop_left * W0), int(shp.crop_top * H0),
                                      int(W0 * (1 - shp.crop_right)), int(H0 * (1 - shp.crop_bottom))))
                    im = im.resize((w, h))
                    img.paste(im, (x, y))
                except Exception as e:
                    d.rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=3)
                    problems.append(f"  image error {shp.name}: {e}")
                if st == MSO_SHAPE_TYPE.MEDIA:
                    cx, cy = x + w // 2, y + h // 2
                    d.polygon([(cx - 25, cy - 30), (cx - 25, cy + 30), (cx + 35, cy)], fill=(255, 255, 255))
            elif shp.has_chart if hasattr(shp, "has_chart") else False:
                draw_chart(d, shp.chart, x, y, w, h)
            elif shp.has_table if hasattr(shp, "has_table") else False:
                tbl = shp.table
                cy = y
                for r in tbl.rows:
                    rh = px(r.height)
                    cx = x
                    for ci, cell in enumerate(r.cells):
                        cwid = px(tbl.columns[ci].width)
                        try:
                            fc = rgb(cell.fill.fore_color, (255, 255, 255))
                        except Exception:
                            fc = (255, 255, 255)
                        d.rectangle([cx, cy, cx + cwid, cy + rh], fill=fc, outline=(210, 210, 210))
                        th = draw_text(d, cell.text_frame, cx, cy, cwid, rh, align_center=ci > 0, anchor="m")
                        if th > rh + 2:
                            problems.append(f"  table cell overflow '{shp.name}' r? c{ci}: {cell.text!r}")
                        cx += cwid
                    cy += rh
                if cx - x > w + 3:
                    problems.append(f"  table wider than frame '{shp.name}': {cx - x} > {w}")
            else:
                if st == MSO_SHAPE_TYPE.AUTO_SHAPE:
                    fill = None
                    try:
                        if shp.fill.type == 1:
                            fill = rgb(shp.fill.fore_color)
                    except Exception:
                        pass
                    line = None
                    try:
                        if shp.line.fill.type == 1:
                            line = rgb(shp.line.color)
                    except Exception:
                        pass
                    kind = str(shp.auto_shape_type)
                    lw = max(1, int(shp.line.width.pt * DPI / 72)) if line else 0
                    if "ARROW" in kind:
                        d.polygon([(x, y + h * .25), (x + w * .6, y + h * .25), (x + w * .6, y), (x + w, y + h / 2),
                                   (x + w * .6, y + h), (x + w * .6, y + h * .75), (x, y + h * .75)], fill=fill)
                    elif "OVAL" in kind:
                        d.ellipse([x, y, x + w, y + h], fill=fill, outline=line, width=lw)
                    else:
                        d.rounded_rectangle([x, y, x + w, y + h], radius=int(min(w, h) * 0.08) if "ROUNDED" in kind else 0,
                                            fill=fill, outline=line, width=lw)
                if shp.has_text_frame and shp.text_frame.text.strip():
                    center = shp.text_frame.paragraphs[0].alignment is not None and "CENTER" in str(shp.text_frame.paragraphs[0].alignment)
                    draw_text(d, shp.text_frame, x, y, w, h, align_center=center, name=shp.name, problems=problems, sw=H)
        img.save(outdir / f"slide{n}.png")
        print(f"slide {n}: " + ("OK" if not problems else "\n" + "\n".join(problems)))


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
