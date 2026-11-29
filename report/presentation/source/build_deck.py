"""Build report/presentation/VISION_Project_Presentation.pptx with native, Canva-editable elements (python-pptx).

White slides, two colors (navy + amber) and grays, little text: the results are shown with native
charts / tables (editable) and real project images (separate picture elements). The tracking video
is an embedded movie. Every number is read from the project's result files.

    pip install python-pptx pillow
    python report/presentation/source/build_deck.py

Needs report/presentation/bytetrack_tracking_demo.mp4 (not in git: *.mp4 is ignored; shared on Drive)
and source/filter_stats.json (from filter_stats.py).
"""
import csv
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
A = HERE / "assets"
ICONS = A / "icons"            # Font Awesome Free (CC BY 4.0), rendered by make_icons.py
REPO = HERE.parents[2]          # report/presentation/source -> repo root
OUT = HERE.parent               # report/presentation/
VIDEO = OUT / "bytetrack_tracking_demo.mp4"
FRCNN_EX = str(REPO / "detection/faster_rcnn/results/val_results/{}/examples/03_bee_263.jpg")  # 30-epoch runs
FR80_DIR = REPO / "detection/faster_rcnn/results/val_80ep/original_80ep"   # selected Faster R-CNN: 80 epochs
FR80_EX = FR80_DIR / "examples/03_bee_263.jpg"

# ---------------------------------------------------------------- palette: navy + amber + grays
INK = RGBColor(0x1F, 0x29, 0x37)
NAVY = RGBColor(0x1D, 0x35, 0x57)
NAVY_L = RGBColor(0x8F, 0xA6, 0xC1)
AMBER = RGBColor(0xF4, 0xA3, 0x00)
AMBER_L = RGBColor(0xF9, 0xD2, 0x7F)
MUTED = RGBColor(0x6B, 0x72, 0x80)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
# pipeline colour roles: input = MUTED (slate), preprocessing = AMBER, detection = NAVY, tracking = TEAL
TINT = {NAVY: RGBColor(0xE4, 0xEB, 0xF3), AMBER: RGBColor(0xFE, 0xF3, 0xDA),
        TEAL: RGBColor(0xE0, 0xF2, 0xEF), MUTED: RGBColor(0xEF, 0xF0, 0xF2)}
ICON_COLOR = {NAVY: "navy", AMBER: "amber", TEAL: "teal", MUTED: "slate"}
GRAY = RGBColor(0xB8, 0xBE, 0xC6)
LIGHT = RGBColor(0xF3, 0xF4, 0xF6)
LINE = RGBColor(0xE5, 0xE7, 0xEB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
N_SLIDES = 11


# ---------------------------------------------------------------- helpers
def text(slide, x, y, w, h, paras, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space_after=4):
    """paras: str | list of (str | list of runs). A run is (text, {bold, color, size})."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for t, o in (para if isinstance(para, list) else [(para, {})]):
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size = FONT, Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.color.rgb = o.get("color", color)
    return box


def shape(slide, kind, x, y, w, h, fill=LIGHT, line=None, name=None, radius=0.12):
    shp = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def box(slide, x, y, w, h, title, sub=None, fill=NAVY, tcolor=WHITE, scolor=None, tsize=14, ssize=11,
        name=None, line=None):
    """Rounded box with centred title (+ subtitle) in the shape's own text frame (one element)."""
    shp = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, line=line, name=name or f"Box {title}")
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(tsize), True, tcolor
    if sub:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = sub
        r2.font.name, r2.font.size, r2.font.color.rgb = FONT, Pt(ssize), scolor or tcolor
    return shp


def connector(slide, x1, y1, x2, y2, color=GRAY, dashed=True, head=True):
    """Thin (dashed) line with a small arrowhead at the end."""
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(1.25)
    if dashed:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if head:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    c.name = "Connector"
    return c


def icon(slide, name, color, cx, cy, size):
    """Icon picture centred on (cx, cy), height = size, aspect kept."""
    path = ICONS / f"{name}_{ICON_COLOR[color]}.png"
    w, h = Image.open(path).size
    iw = size * w / h
    pic = slide.shapes.add_picture(str(path), Inches(cx - iw / 2), Inches(cy - size / 2), Inches(iw), Inches(size))
    pic.name = f"Icon {name}"
    return pic


def stage(slide, cx, cy, d, icon_name, title, desc=None, color=NAVY, tw=1.9, tsize=13, plain=False):
    """Outlined circle + icon, title above, short description below. plain = white fill, thin line, small text."""
    c = shape(slide, MSO_SHAPE.OVAL, cx - d / 2, cy - d / 2, d, d, fill=WHITE if plain else TINT[color], line=color,
              name=f"Stage {title}")
    c.line.width = Pt(1.25 if plain else 1.5)
    icon(slide, icon_name, color, cx, cy, d * (0.4 if plain else 0.38))
    text(slide, cx - tw / 2, cy - d / 2 - 0.3, tw, 0.25, title, size=tsize, bold=True,
         color=INK if plain else color, align=PP_ALIGN.CENTER, name=f"Stage title {title}")
    if desc:
        text(slide, cx - tw / 2, cy + d / 2 + 0.08, tw, 0.45, desc, size=10, color=MUTED,
             align=PP_ALIGN.CENTER, name=f"Stage text {title}")


def pipeline(slide, x0, x1, cy, steps, d=0.68, tw=None, tsize=11, plain=False):
    """steps: [(icon, title, desc, color)] evenly spaced between x0 and x1, joined by dashed connectors."""
    n = len(steps)
    step = (x1 - x0) / n
    centers = [x0 + (i + 0.5) * step for i in range(n)]
    for i, (ic, t, desc, col) in enumerate(steps):
        stage(slide, centers[i], cy, d, ic, t, desc, color=col, tw=tw or min(step - 0.1, 2.1), tsize=tsize,
              plain=plain)
        if i < n - 1:
            nxt = steps[i + 1][3]
            cn = connector(slide, centers[i] + d / 2 + 0.08, cy, centers[i + 1] - d / 2 - 0.08, cy,
                           color=GRAY if plain else nxt)
            if plain:
                cn.line.width = Pt(1)
    return centers


def picture(slide, path, x, y, w, h, name=None):
    """Picture filling the w x h frame, cropped (not stretched) to the frame's aspect ratio."""
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    iw, ih = Image.open(path).size
    img_r, box_r = iw / ih, w / h
    if img_r > box_r:      # too wide: crop left/right
        c = (1 - box_r / img_r) / 2
        pic.crop_left = pic.crop_right = c
    elif img_r < box_r:    # too tall: crop top/bottom
        c = (1 - img_r / box_r) / 2
        pic.crop_top = pic.crop_bottom = c
    if name:
        pic.name = name
    return pic


def chip(slide, x, y, w, label, fill=LIGHT, color=INK, size=11, h=0.34, bold=False):
    shp = shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=fill, radius=0.5, name=f"Chip {label}")
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.color.rgb, r.font.bold = FONT, Pt(size), color, bold
    return shp


def stat(slide, x, y, w, value, label, color=NAVY, vsize=28, name=None):
    text(slide, x, y, w, 0.55, value, size=vsize, bold=True, color=color, name=name or f"Stat {value}")
    text(slide, x, y + vsize / 72 + 0.18, w, 0.45, label, size=11, color=MUTED)


def table(slide, x, y, w, h, rows, col_w, size=12, name=None):
    gt = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        gt.name = name
    tbl = gt.table
    for i, cw in enumerate(col_w):
        tbl.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(h / len(rows))
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(val)
            run.font.name, run.font.size = FONT, Pt(size)
            run.font.bold = r == 0 or c == 0
            run.font.color.rgb = WHITE if r == 0 else INK
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (WHITE if r % 2 else LIGHT)
    return gt


def style_chart(ch, title=None, legend=True, size=10):
    ch.font.name, ch.font.size = FONT, Pt(size)
    ch.font.color.rgb = INK
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        r = ch.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(11), True, FONT, INK
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size, ch.legend.font.name = Pt(10), FONT


def value_axis(ax, lo, hi, fmt="0.0", major=None, gridlines=True):
    ax.minimum_scale, ax.maximum_scale = lo, hi
    if major:
        ax.major_unit = major
    ax.has_major_gridlines = gridlines
    if gridlines:
        ax.major_gridlines.format.line.color.rgb = LINE
    ax.tick_labels.font.size = Pt(9)
    ax.tick_labels.font.color.rgb = MUTED
    ax.tick_labels.number_format, ax.tick_labels.number_format_is_linked = fmt, False
    ax.format.line.fill.background()


def bar_chart(slide, x, y, w, h, categories, series, colors, title=None, lo=0, hi=1, fmt="0.00",
              label_fmt="0.000", legend=True, point_colors=None, name=None, label_size=9, major=None):
    cd = CategoryChartData()
    cd.categories = categories
    for s_name, vals in series:
        cd.add_series(s_name, vals)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name or (title or "Chart")
    ch = gf.chart
    style_chart(ch, title, legend)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -5
    plot.vary_by_categories = False
    for ser, col in zip(plot.series, colors):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    if point_colors:
        for i, col in enumerate(point_colors):
            pt = plot.series[0].points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = col
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = label_fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.name = Pt(label_size), FONT
    dl.font.color.rgb = INK
    value_axis(ch.value_axis, lo, hi, fmt, major)
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(10)
    ca.format.line.color.rgb = LINE
    return gf


def header(slide, n, title, message):
    """Slide number in an amber circle + title + one-line key message."""
    c = shape(slide, MSO_SHAPE.OVAL, 0.6, 0.5, 0.42, 0.42, fill=AMBER, name="Section number")
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"{len(prs.slides) - 1:02d}"
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(11), True, INK
    text(slide, 1.2, 0.44, 11.5, 0.5, title, size=24, bold=True, color=INK, name="Title")
    text(slide, 1.2, 0.95, 11.5, 0.35, message, size=13, color=MUTED, name="Key message")


def footer(slide, n):
    text(slide, 0.6, 7.05, 8, 0.25, "Bee tracking in infrared hive videos  ·  VISION  ·  Group 4",
         size=9, color=GRAY, name="Footer")
    text(slide, 12.15, 7.05, 0.6, 0.25, f"{len(prs.slides)} / {N_SLIDES}", size=9, color=GRAY, align=PP_ALIGN.RIGHT,
         name="Slide number")


def new_slide():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    return s


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


# ---------------------------------------------------------------- data (real results)
fstats = json.loads((HERE / "filter_stats.json").read_text())
fr = {v: json.loads((REPO / f"detection/faster_rcnn/results/val_results/{v}/metrics_val.json").read_text())
      for v in ("original", "filtered")}


def yolo_metrics(v):
    rows = {r["split"]: r for r in csv.DictReader(open(REPO / f"detection/yolo_model/results/{v}/yolov8n_bee/final_metrics.csv"))}
    return ({k: float(x) for k, x in rows[s].items() if k != "split"} for s in ("val", "test"))


yo, yo_test = yolo_metrics("original")
yf, _ = yolo_metrics("filtered")
DET = {
    "YOLOv8n · original": dict(map=yo["mAP50-95"], m50=yo["mAP50"], p=yo["precision"], r=yo["recall"], f1=yo["F1"]),
    "YOLOv8n · CLAHE": dict(map=yf["mAP50-95"], m50=yf["mAP50"], p=yf["precision"], r=yf["recall"], f1=yf["F1"]),
    "Faster R-CNN · original": dict(map=fr["original"]["map50_95"], m50=fr["original"]["map50"],
                                    p=fr["original"]["precision"], r=fr["original"]["recall"], f1=fr["original"]["f1"]),
    "Faster R-CNN · CLAHE": dict(map=fr["filtered"]["map50_95"], m50=fr["filtered"]["map50"],
                                 p=fr["filtered"]["precision"], r=fr["filtered"]["recall"], f1=fr["filtered"]["f1"]),
}
yolo_log = [{k.strip(): v for k, v in r.items()} for r in
            csv.DictReader(open(REPO / "detection/yolo_model/results/original/yolov8n_bee/results.csv"))]
# Faster R-CNN, original images, 80 epochs (30 + 50 continued): used in the YOLO vs Faster R-CNN comparison.
# The CLAHE comparison (slide 5) stays on the two 30-epoch runs (`fr`, same training length for both variants).
fr80 = json.loads((FR80_DIR / "metrics_val.json").read_text())
fr80_ms = json.loads((FR80_DIR / "predict_info.json").read_text())["inference_ms"]
frcnn_log = list(csv.DictReader(open(REPO / "detection/faster_rcnn/results/train_result/original/80ep_full/train_log.csv")))
assert len(frcnn_log) == 80 and fr80["checkpoint_epoch"] == int(max(frcnn_log, key=lambda r: float(r["val_map50_95"]))["epoch"])

TRACK = {}
for line in (REPO / "tracking/yolo/tracking_eval/summary.txt").read_text().splitlines():
    p = line.split()
    if p and p[0] in ("bytetrack", "botsort"):
        TRACK[{"bytetrack": "ByteTrack", "botsort": "BoT-SORT"}[p[0]]] = dict(
            idf1=float(p[1]), mota=float(p[2]), idsw=int(p[3]), p=float(p[4]), r=float(p[5]), f1=float(p[6]),
            fps=float(p[9]), ids=int(p[10]))
assert set(TRACK) == {"ByteTrack", "BoT-SORT"}, "tracking summary format changed"
BT = TRACK["ByteTrack"]

SPLIT = json.loads((REPO / "data/splits/split_info.json").read_text())
CONT = json.loads((REPO / "data/processed/continuous/meta.json").read_text())

# ================================================================ 1 — title + pipeline
s = new_slide()
text(s, 0.6, 0.7, 10, 0.3, "VISION PROJECT  ·  IMT MINES ALÈS  ·  GROUP 4", size=11, bold=True, color=AMBER, name="Kicker")
text(s, 0.6, 1.05, 12, 0.8, "Tracking Bees in Infrared Hive Videos", size=34, bold=True, color=INK, name="Title")
text(s, 0.6, 1.78, 12, 0.4, "Detecting every bee and following it over time", size=16, color=MUTED, name="Subtitle")

steps = [("Acquisition", "IR video", A / "raw_frame.jpg"),
         ("Preprocessing", "filters · CLAHE", A / "filter_clahe.png"),
         ("Detection", "YOLOv8n · Faster R-CNN", A / "yolo_original_072.jpg"),
         ("Tracking", "ByteTrack · BoT-SORT", A / "tracking_zoom.jpg")]
iw, ih, gap, y0 = 1.8, 1.35, 0.78, 3.0
for i, (t, sub, img) in enumerate(steps):
    x = 0.6 + i * (iw + gap)
    picture(s, img, x, y0, iw, ih, name=f"Pipeline image {t}")
    text(s, x, y0 + ih + 0.12, iw, 0.3, t, size=13, bold=True, align=PP_ALIGN.CENTER)
    text(s, x, y0 + ih + 0.42, iw, 0.3, sub, size=10, color=MUTED, align=PP_ALIGN.CENTER)
    connector(s, x + iw + 0.1, y0 + ih / 2, x + iw + gap - 0.1, y0 + ih / 2)
x = 0.6 + 4 * (iw + gap)
res = shape(s, MSO_SHAPE.ROUNDED_RECTANGLE, x, y0, iw, ih, fill=WHITE, line=NAVY, radius=0.06, name="Pipeline result")
res.line.width = Pt(1.25)
text(s, x, y0 + 0.3, iw, 0.5, f"{BT['idf1']:.3f}", size=28, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
text(s, x, y0 + 0.85, iw, 0.3, "IDF1 (ByteTrack)", size=10, color=MUTED, align=PP_ALIGN.CENTER)
text(s, x, y0 + ih + 0.12, iw, 0.3, "Evaluation", size=13, bold=True, align=PP_ALIGN.CENTER)
text(s, x, y0 + ih + 0.42, iw, 0.3, "MOT metrics", size=10, color=MUTED, align=PP_ALIGN.CENTER)

for i, lab in enumerate(["985 labelled tiles", "2 detectors × 2 inputs", "2 trackers", "31 s real video"]):
    chip(s, 0.6 + i * 3.08, 5.6, 2.85, lab, size=10, h=0.32)
footer(s, 1)
notes(s, "Problem: follow individual bees in infrared hive videos. Frames are grayscale and crowded (about 88 "
         "labelled bees per frame on the tracking clip), and bees look almost identical. The pipeline, left to right, "
         "with real images from the project: a raw frame of M01C02, the CLAHE-filtered tile, a YOLOv8n prediction, the "
         "tracker output with IDs and trails, and the evaluation (IDF1 0.795 for ByteTrack). Data: 985 labelled tiles "
         "split once 689 / 148 / 148 (same split for both detectors); tracking evaluated on 305 labelled frames of a "
         "31-second clip.")

# ================================================================ 1b — data preparation
s = new_slide()
header(s, 0, "Data preparation", "One fixed split, shared by every model")
sp = SPLIT["splits"]
pipeline(s, 1.4, 11.93, 2.55, [
    ("database", "Raw tiles", f"{SPLIT['total_images']} images", NAVY),
    ("list-check", "Label check", "YOLO format", NAVY),
    ("chart-pie", "Stratified split", "70 / 15 / 15", NAVY),
    ("clone", "Two variants", "original · CLAHE", NAVY),
    ("expand", "Model input", "640 / 800 px", NAVY)], d=0.72, tsize=11, plain=True)

text(s, 1.4, 3.75, 6, 0.3, "Train / validation / test", size=11, bold=True, color=INK, name="Split title")
total = SPLIT["total_images"]
x = 1.4
for lab, key, fill, tcol in (("Train", "train", NAVY, WHITE), ("Val", "val", NAVY_L, WHITE), ("Test", "test", LINE, INK)):
    w = 10.53 * sp[key]["images"] / total
    seg = shape(s, MSO_SHAPE.RECTANGLE, x, 4.08, w - 0.03, 0.42, fill=fill, name=f"Split {lab}")
    tf = seg.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"{lab}  {sp[key]['images']}"
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(11), True, tcol
    text(s, x, 4.57, w - 0.03, 0.25, f"{round(100 * sp[key]['images'] / total)} %", size=10, color=MUTED,
         align=PP_ALIGN.CENTER)
    x += w
text(s, 1.4, 4.9, 10.53, 0.3, "Stratified by tile size and bee density  ·  test used only for the final result",
     size=10, color=MUTED, align=PP_ALIGN.CENTER, name="Split note")

shape(s, MSO_SHAPE.RECTANGLE, 1.4, 5.45, 10.53, 0.01, fill=LINE, name="Separator")
text(s, 1.4, 5.65, 6, 0.3, "Data augmentation (train only)", size=11, bold=True, color=INK, name="Augmentation title")
for j, (model, aug) in enumerate([("YOLOv8n", "mosaic · flips · HSV · scale"),
                                  ("Faster R-CNN", "flips · brightness / contrast")]):
    text(s, 1.4 + j * 5.3, 6.02, 5.2, 0.3, [[(model + "   ", {"bold": True, "color": NAVY}), (aug, {"color": MUTED})]],
         size=11, name=f"Augmentation {model}")
footer(s, 0)
notes(s, "How the data was prepared, in order. (1) Raw data: 985 labelled image tiles from Roboflow, 312 or 640 "
         "pixels, one bee class. (2) Every image must have a label file in YOLO format (class, centre, width, "
         "height); the script stops if one is missing or malformed. (3) One stratified split, 70 / 15 / 15 with seed "
         "42, stratified by tile size and number of bees per tile (low / mid / high), so the three parts contain the "
         "same mix of easy and crowded tiles: 689 / 148 / 148 images (8,529 / 1,958 / 1,907 boxes). The lists are "
         "committed with a checksum and never regenerated: both detectors and both variants use exactly the same "
         "images. (4) Two dataset variants are built from the same split: the original tiles (byte-for-byte "
         "copies) and the CLAHE-filtered tiles (saved as lossless grayscale PNG, same labels). (5) Each model then "
         "reads them in its own input format: YOLOv8n at 640 px, Faster R-CNN resized to a short side of 800 px "
         "with pixel boxes. Augmentation is applied to the training split only. Validation is used for every choice "
         "(filter, model, confidence threshold); test only for the final result. The tracking data is separate: 305 "
         "consecutive full frames whose polygon labels were converted to boxes, removing 74 duplicate boxes.")

# ================================================================ 2 — preprocessing
s = new_slide()
header(s, 0, "Image preprocessing: filter comparison", "CLAHE raises contrast, but the honeycomb gains as much as the bees")
filters = [("none", "Original"), ("clahe", "CLAHE"), ("unsharp", "Unsharp"), ("bilateral", "Bilateral"),
           ("gamma", "Gamma 0.8"), ("clahe_unsharp", "CLAHE + unsharp")]
tw, tg = 1.55, 0.3
x0 = 0.6 + (12.13 - 6 * tw - 5 * tg) / 2
for i, (key, name) in enumerate(filters):
    x = x0 + i * (tw + tg)
    picture(s, A / f"filter_{key}.png", x, 1.7, tw, tw, name=f"Filter {name}")
    if key == "clahe":
        fr_ = shape(s, MSO_SHAPE.RECTANGLE, x - 0.04, 1.66, tw + 0.08, tw + 0.08, fill=None, line=AMBER, name="CLAHE frame")
        fr_.line.width = Pt(2.25)
    text(s, x, 1.7 + tw + 0.08, tw, 0.3, name, size=11, bold=key == "clahe",
         color=AMBER if key == "clahe" else INK, align=PP_ALIGN.CENTER)
names = [n for _, n in filters]
pc = [AMBER if k == "clahe" else GRAY for k, _ in filters]
bar_chart(s, 0.85, 3.95, 5.55, 2.6, names, [("RMS contrast", [fstats[k]["rms"] for k, _ in filters])], [GRAY],
          title="Contrast (RMS)", lo=0, hi=60, fmt="0", label_fmt="0.0", legend=False, point_colors=pc,
          name="Contrast chart", major=20)
bar_chart(s, 6.93, 3.95, 5.55, 2.6, names, [("Separation", [fstats[k]["d"] for k, _ in filters])], [GRAY],
          title="Bee / background separation", lo=0, hi=1, fmt="0.0", label_fmt="0.00", legend=False,
          point_colors=pc, name="Separation chart", major=0.5)
footer(s, 2)
notes(s, "All six images are real outputs of common/preprocessing.py on validation tile bee_072. The two charts are "
         "averages over the 148 validation tiles: RMS contrast (std of the pixels) and bee/background separation "
         "(difference between the mean intensity inside and outside the labelled bee boxes, divided by the pooled "
         "std). CLAHE was chosen visually because it corrects the uneven infrared lighting locally and gives the "
         "largest contrast gain of a single filter (+20 %, edge detail x3.7) without the noise of CLAHE+unsharp. "
         "These measurements were made afterwards to explain the result: CLAHE also amplifies the comb texture, so "
         "the separation between bees and background drops from 0.83 to 0.50. The decisive test is retraining the "
         "detectors with and without CLAHE (two slides later).")

# ================================================================ 3 — detectors
s = new_slide()
header(s, 2, "Two detector families", "Same kind of input, two ways to find the bees")
yolo_min = float(yolo_log[-1]["time"]) / 60
frcnn_min = sum(float(r["epoch_time_s"]) for r in frcnn_log) / 60
rows3 = [("YOLOv8n", "one-stage · 3.0 M parameters", A / "filter_none.png", A / "yolo_original_072.jpg",
          [("layer-group", "Backbone", "CSP / C2f"), ("diagram-project", "Neck", "FPN + PAN"),
           ("crosshairs", "Head", "anchor-free"), ("filter", "NMS", "keep best boxes")]),
         ("Faster R-CNN", "two-stage · 43 M parameters", A / "frcnn_input_263.jpg", FR80_EX,
          [("layer-group", "Backbone", "ResNet-50 + FPN"), ("vector-square", "RPN", "region proposals"),
           ("crop-simple", "RoI Align", "crop features"), ("tags", "Head", "class + box")])]
IMG, D3 = 1.1, 0.66
for i, (name, kind, inp, outp, blocks) in enumerate(rows3):
    col = NAVY if i == 0 else AMBER
    cy = 2.4 + i * 1.75
    text(s, 0.6, cy - 0.33, 1.9, 0.35, name, size=15, bold=True, color=col, name=f"{name} name")
    text(s, 0.6, cy + 0.02, 1.9, 0.45, kind, size=10, color=MUTED)
    picture(s, inp, 2.6, cy - IMG / 2, IMG, IMG, name=f"{name} input tile")
    centers = pipeline(s, 4.15, 10.95, cy, [(ic, t, d_, col) for ic, t, d_ in blocks], d=D3)
    connector(s, 2.6 + IMG + 0.1, cy, centers[0] - D3 / 2 - 0.08, cy, color=col)
    connector(s, centers[-1] + D3 / 2 + 0.08, cy, 11.5 - 0.1, cy, color=col)
    picture(s, outp, 11.5, cy - IMG / 2, IMG, IMG, name=f"{name} prediction")
    if i == 0:
        shape(s, MSO_SHAPE.RECTANGLE, 0.6, cy + 0.85, 12.13, 0.01, fill=LINE, name="Row separator")
text(s, 2.6, 4.75, IMG, 0.25, "input tile", size=9, color=MUTED, align=PP_ALIGN.CENTER)
text(s, 11.5, 4.75, IMG, 0.25, "prediction", size=9, color=MUTED, align=PP_ALIGN.CENTER)
rows = [["", "YOLOv8n", "Faster R-CNN"], ["Stages", "1", "2"], ["Parameters", "3.0 M", "43 M"],
        ["Training (T4)", f"100 epochs · {yolo_min:.0f} min", f"{len(frcnn_log)} epochs · {frcnn_min:.0f} min"]]
table(s, 0.6, 5.35, 6.8, 1.05, rows, [1.8, 2.5, 2.5], size=10, name="Detector comparison table")
text(s, 8.3, 5.35, 4, 0.3, "Considered, not tested", size=11, bold=True, color=MUTED)
for j, alt in enumerate(["SSD", "RetinaNet", "YOLOv5", "DETR"]):
    c = chip(s, 8.3 + (j % 2) * 2.05, 5.7 + (j // 2) * 0.4, 1.9, alt, fill=WHITE, color=MUTED, size=10, h=0.3)
    c.line.color.rgb = GRAY
    c.line.width = Pt(1)
footer(s, 3)
notes(s, "We picked one detector from each family and show each on a real tile (YOLO: bee_072, Faster R-CNN: "
         "bee_263; input on the left, real prediction on the right). YOLOv8n is single-stage: one network pass "
         "(backbone, FPN/PAN neck, anchor-free head, then NMS keeps the best boxes); it is very light (3.0 M "
         "parameters). Faster R-CNN (torchvision ResNet-50 FPN v2, COCO-pretrained) is two-stage: the Region "
         "Proposal Network proposes candidate regions, RoI Align extracts their features, and the head classifies "
         "them and refines the boxes; it is heavier (43 M parameters). Training on a Colab T4: YOLOv8n 100 epochs, "
         "Faster R-CNN 80 epochs: a first 30-epoch run, continued for 50 more epochs with a second learning-rate "
         "cycle (times in the table). SSD, RetinaNet, other YOLO versions and DETR were NOT "
         "implemented or tested.")

# ================================================================ 4 — 4 configurations
s = new_slide()
header(s, 3, "Four trained configurations", "CLAHE gives no gain for either detector")
im = 1.95
text(s, 1.75, 1.62, im, 0.3, "Original", size=12, bold=True, align=PP_ALIGN.CENTER)
text(s, 1.75 + im + 0.12, 1.62, im, 0.3, "CLAHE", size=12, bold=True, color=AMBER, align=PP_ALIGN.CENTER)
grid = [("YOLOv8n", A / "yolo_original_072.jpg", A / "yolo_filtered_072.jpg"),
        ("Faster\nR-CNN", FRCNN_EX.format("original"), FRCNN_EX.format("filtered"))]
for r, (model, p0, p1) in enumerate(grid):
    y = 1.98 + r * (im + 0.12)
    text(s, 0.6, y + im / 2 - 0.3, 1.1, 0.6, model, size=12, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    for c, p in enumerate((p0, p1)):
        picture(s, p, 1.75 + c * (im + 0.12), y, im, im,
                name=f"{model.replace(chr(10), ' ')} {'CLAHE' if c else 'original'} prediction")
text(s, 0.6, 6.15, 6.0, 0.4, "Real validation predictions. Faster R-CNN: green = correct, red = false, blue = missed. Faster R-CNN: both variants 30 epochs.",
     size=9, color=MUTED, name="Image caption")
cats = ["mAP50-95", "mAP50", "F1"]
ser = [(k, [m["map"], m["m50"], m["f1"]]) for k, m in DET.items()]
bar_chart(s, 6.9, 1.7, 5.6, 4.7, cats, ser, [NAVY, NAVY_L, AMBER, AMBER_L], title="Validation (148 tiles)",
          lo=0.5, hi=1.0, fmt="0.0", label_fmt="0.000", name="Detection chart", label_size=8, major=0.1)
footer(s, 4)
notes(s, "Same split, same 148 validation tiles for the four runs. The images are real predictions: the YOLO pair is "
         "tile bee_072 without and with CLAHE, the Faster R-CNN pair is tile bee_263 (one of its hardest tiles). "
         "Exact values (mAP50-95 / mAP50 / F1): YOLOv8n original 0.617 / 0.900 / 0.851; YOLOv8n CLAHE 0.613 / 0.896 / "
         "0.855; Faster R-CNN original 0.582 / 0.892 / 0.867; Faster R-CNN CLAHE 0.577 / 0.886 / 0.865. Messages: (1) "
         "CLAHE: -0.004 mAP50-95 for both detectors, so no gain; (2) at IoU 0.5 both find the bees equally well, but "
         "YOLOv8n's boxes are better aligned (+0.035 mAP50-95); (3) Faster R-CNN has a slightly higher F1. YOLO "
         "metrics come from Ultralytics, Faster R-CNN from our pycocotools-equivalent evaluator: gaps below ~0.01 "
         "are not meaningful. The y axis starts at 0.5. The two Faster R-CNN variants here are the 30-epoch runs "
         "(same training for both, so the filter comparison is fair); only the original variant was then trained "
         "to 80 epochs, which gave only +0.001 mAP50-95 (training curve on the next slide).")

# ================================================================ 5 — decision
s = new_slide()
header(s, 4, "Selected detector: YOLOv8n, original images", "Best box precision, 14× lighter, no filtering step")
cd = XyChartData()
for label, log, key in (("YOLOv8n", yolo_log, "metrics/mAP50-95(B)"), ("Faster R-CNN", frcnn_log, "val_map50_95")):
    sr = cd.add_series(label)
    for r in log:
        sr.add_data_point(int(float(r["epoch"])), float(r[key]))
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(0.6), Inches(1.7), Inches(7.0), Inches(4.5), cd)
gf.name = "Training curves chart"
ch = gf.chart
style_chart(ch, "Validation mAP50-95 during training")
for sr, col in zip(ch.plots[0].series, (NAVY, AMBER)):
    sr.smooth = False
    sr.format.line.color.rgb = col
    sr.format.line.width = Pt(2)
value_axis(ch.value_axis, 0, 0.7, "0.0", 0.1)
xa = ch.category_axis
value_axis(xa, 0, 100, "0", 20, gridlines=False)
xa.has_title = True
xa.axis_title.text_frame.text = "epoch"
xa.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
text(s, 0.6, 6.28, 7.0, 0.3, "Each curve uses its own framework's validation metric.", size=9, color=MUTED, name="Chart note")

# Same runs and values as the previous slide (original images; Faster R-CNN = the 30-epoch run), so the
# numbers on the two slides are identical. The 80-epoch continuation is only shown by the training curve.
yo_m, fr_m = DET["YOLOv8n · original"], DET["Faster R-CNN · original"]
ser = [("YOLOv8n", [yo_m["map"], yo_m["m50"], yo_m["f1"]]),
       ("Faster R-CNN", [fr_m["map"], fr_m["m50"], fr_m["f1"]])]
bar_chart(s, 7.85, 1.7, 4.65, 4.5, ["mAP50-95", "mAP50", "F1"], ser, [NAVY, AMBER],
          title="Validation, original images (148 tiles)", lo=0.5, hi=1.0, fmt="0.0", label_fmt="0.000",
          name="Original images comparison chart", label_size=9, major=0.1)
text(s, 7.85, 6.28, 4.65, 0.5,
     ["Same runs as the previous slide  ·  Faster R-CNN 80 epochs: +0.001",
      f"3.0 M vs 43 M parameters  ·  ≈ 13 vs ≈ {fr80_ms:.0f} ms / image (T4)"],
     size=9, color=MUTED, name="Comparison note", space_after=1)
footer(s, 5)
notes(s, "Right chart: the same runs and values as the previous slide, original images only, on the 148 validation tiles: "
         f"YOLOv8n {yo_m['map']:.3f} / {yo_m['m50']:.3f} / {yo_m['f1']:.3f}, Faster R-CNN (30-epoch run) "
         f"{fr_m['map']:.3f} / {fr_m['m50']:.3f} / {fr_m['f1']:.3f} (mAP50-95 / mAP50 / F1). The y axis starts at 0.5. "
         "Why YOLOv8n without CLAHE. (1) The filter brings no gain for either model (previous slide), so we keep the simpler "
         "pipeline without an extra step on every video frame. (2) Unfiltered, YOLOv8n has the higher mAP50-95 "
         f"({yo_m['map']:.3f} vs {fr_m['map']:.3f}): the gap is at strict IoU thresholds, i.e. box placement, which matters because the "
         "trackers match boxes by IoU. (3) It is 14x smaller and runs at about 13 ms per image on a T4 "
         f"(Ultralytics log: pre-process + inference + post-process); Faster R-CNN takes about {fr80_ms:.0f} ms per "
         "image on the same T4 (model call on a loaded image; same architecture for the 30- and 80-epoch models), about 4x slower. The left chart shows the training curves "
         "(YOLOv8n 100 epochs, still improving at the end; Faster R-CNN 80 epochs, best at epoch "
         f"{fr80['checkpoint_epoch']}: continuing the same run from 30 to 80 epochs gave only +0.001 mAP50-95, so it does not "
         "change the comparison; Faster R-CNN had levelled off at about 0.58). Trade-off: Faster R-CNN has a slightly higher precision, recall and F1, but that gap "
         "(<= 0.02) is within the evaluator difference. The choice was made on validation only; the "
         "test result of the selected model is on the next slide.")

# ================================================================ 5b — test set
s = new_slide()
header(s, 5, "YOLOv8n on the test set", "Chosen on validation, then run on the 148 unseen test tiles: results stay close")
im = 2.35
for c, (lab, pth) in enumerate([("Ground truth", A / "test_labels_073.jpg"), ("YOLOv8n prediction", A / "test_pred_073.jpg")]):
    x = 0.6 + c * (im + 0.15)
    picture(s, pth, x, 1.7, im, im, name=f"Test tile {lab}")
    text(s, x, 1.7 + im + 0.06, im, 0.3, lab, size=11, bold=True, align=PP_ALIGN.CENTER,
         color=AMBER if c else INK)
text(s, 0.6, 4.45, 4.85, 0.3, "Test tile bee_073: never used for training or for the model choice", size=9,
     color=MUTED, name="Test caption")
for j, (v, lab) in enumerate([(yo_test["mAP50-95"], "mAP50-95"), (yo_test["mAP50"], "mAP50"), (yo_test["F1"], "F1")]):
    stat(s, 0.6 + j * 1.7, 5.0, 1.6, f"{v:.3f}", f"test {lab}", color=AMBER if j == 0 else NAVY, vsize=24)
cats = ["Precision", "Recall", "F1", "mAP50", "mAP50-95"]
keys = ["precision", "recall", "F1", "mAP50", "mAP50-95"]
bar_chart(s, 6.9, 1.7, 5.6, 4.7, cats, [("Validation", [yo[k] for k in keys]), ("Test", [yo_test[k] for k in keys])],
          [NAVY, AMBER], title="YOLOv8n · validation vs test", lo=0.5, hi=1.0, fmt="0.0", label_fmt="0.000",
          name="Test chart", label_size=9, major=0.1)
footer(s, 6)
notes(s, "As required by the instructions, the test set is only used for the final evaluation of the selected "
         "model. YOLOv8n (original images) on the 148 test tiles: precision 0.910, recall 0.813, F1 0.859, mAP50 "
         "0.901, mAP50-95 0.595 (validation: 0.873, 0.831, 0.851, 0.900, 0.617). The test result is close to "
         "validation, slightly lower in mAP50-95 as expected after choosing on validation, so the model "
         "generalises to unseen images. Left: a real test tile, ground-truth boxes vs the model's predictions with "
         "confidence scores.")

# ================================================================ 6 — tracking method
s = new_slide()
header(s, 6, "Multi-object tracking", "The detector finds the bees; the tracker gives each one an identity")
pipeline(s, 0.6, 12.73, 2.35, [("film", "Frame t", "1920 × 1200", MUTED),
                               ("magnifying-glass", "YOLOv8n", "boxes + scores", NAVY),
                               ("chart-line", "Kalman filter", "predict positions", TEAL),
                               ("link", "IoU + Hungarian", "match boxes", TEAL),
                               ("fingerprint", "Track IDs", "update · new · lost", TEAL)])
ZW = 4.8
picture(s, A / "tracking_zoom.jpg", 0.6, 3.4, ZW, ZW * 360 / 576, name="Tracking zoom")
text(s, 0.6, 3.4 + ZW * 360 / 576 + 0.06, 6.0, 0.3, "Real output: box colour + number = one bee, line = its last 30 frames",
     size=9, color=MUTED, name="Zoom caption")
for i, (t, d_) in enumerate([("ByteTrack", "associates high-score boxes first,\nthen low-score boxes (hidden bees)"),
                             ("BoT-SORT", "ByteTrack + camera-motion\ncompensation")]):
    y = 3.4 + i * 1.25
    box(s, 6.1, y, 6.2, 1.05, t, d_, fill=TINT[TEAL], tcolor=TEAL, scolor=MUTED, tsize=13, ssize=10, name=f"{t} card")
for j, c in enumerate(["Ultralytics", "conf 0.25", "imgsz 1920", "lost after 30 frames"]):
    chip(s, 6.1 + [0, 1.2, 2.3, 3.45][j], 6.0, [1.1, 1.0, 1.05, 1.55][j], c, size=9, h=0.3)
footer(s, 7)
notes(s, "The detector has no memory: for each frame it outputs boxes and scores, no identity. The tracker links "
         "them over time. Every frame, a Kalman filter predicts where each tracked bee should be; predictions and "
         "new detections are compared by IoU and paired with the Hungarian algorithm; matched tracks keep their ID, "
         "unmatched detections start new tracks, and unmatched tracks are kept 'lost' for 30 frames before deletion. "
         "Both trackers come from Ultralytics (model.track) with conf 0.25 and imgsz 1920 on full frames. ByteTrack "
         "makes a second association pass with low-score boxes to recover partly hidden bees (note: conf 0.25 limits "
         "that pass). BoT-SORT adds camera-motion compensation, which does not help here because the camera is "
         "fixed. Challenges: crowding, near-identical bees, the 640 px tiles vs full-frame scale gap.")

# ================================================================ 7 — video
s = new_slide()
header(s, 7, "Demo: YOLOv8n + ByteTrack", "31 s of real hive video  ·  930 frames  ·  1920 × 1200  ·  30 fps")
vh = 4.85
vw = vh * 1280 / 800
mv = s.shapes.add_movie(str(VIDEO), Inches((13.333 - vw) / 2), Inches(1.7), Inches(vw), Inches(vh),
                        poster_frame_image=str(OUT / "tracking_poster.jpg"), mime_type="video/mp4")
mv.name = "Tracking video (ByteTrack)"
footer(s, 8)
notes(s, "Play the video: the real output of tracking/yolo/track_crop.py with ByteTrack on 31 seconds of "
         "M01C02_final.mp4 (15:15 to 15:46, 930 frames), re-encoded to H.264 1280x800. Each coloured box with a "
         "number is one tracked bee; the line is its trajectory over the last 30 frames; thin green boxes are the "
         "annotated bees on labelled frames. Point out bees keeping the same number across the clip, and a crowded "
         "area where an ID changes (ID switch), which leads to the next slide. If the video does not play after "
         "import into Canva, replace it with the separate file bytetrack_tracking_demo.mp4.")

# ================================================================ 8 — tracking results
s = new_slide()
header(s, 8, "Tracking results", "Both trackers reach IDF1 ≈ 0.79; most errors happen in crowded areas")
cats = ["IDF1", "MOTA", "Precision", "Recall"]
bar_chart(s, 0.6, 1.7, 5.9, 3.45, cats, [(k, [m["idf1"], m["mota"], m["p"], m["r"]]) for k, m in TRACK.items()],
          [NAVY, AMBER], title="305 labelled frames", lo=0, hi=1, fmt="0.0", label_fmt="0.00",
          name="Tracking chart", major=0.25)
rows = [["", "ID switches", "Unique IDs", "FPS*"]] + \
       [[k, m["idsw"], m["ids"], f"{m['fps']:.2f}"] for k, m in TRACK.items()]
table(s, 0.6, 5.35, 5.9, 0.9, rows, [1.8, 1.4, 1.4, 1.3], size=10, name="Tracking table")
text(s, 0.6, 6.3, 5.9, 0.3, "*detection on full frames + video writing included", size=8, color=MUTED, name="FPS note")
fw = 5.0
picture(s, A / "failure_switch_zoom.jpg", 7.3, 1.7, fw, fw * 380 / 608, name="Failure case: ID switch")
fy = 1.7 + fw * 380 / 608 + 0.12
text(s, 7.3, fy, fw, 0.3, "Failure case: ID switch in a crowded corner", size=11, bold=True, name="Failure title")
for j, (lab, col) in enumerate([("label", RGBColor(0x2E, 0xA0, 0x43)), ("tracker", RGBColor(0xD6, 0x28, 0x28)),
                                ("ID switch", RGBColor(0xD0, 0x2D, 0xD0))]):
    x = 7.3 + j * 1.45
    shape(s, MSO_SHAPE.RECTANGLE, x, fy + 0.42, 0.18, 0.18, fill=None, line=col, name=f"Legend {lab}").line.width = Pt(1.5)
    text(s, x + 0.27, fy + 0.39, 1.1, 0.3, lab, size=10, color=MUTED)
footer(s, 9)
notes(s, "Evaluation with motmetrics on the 305 labelled frames of the clip (26,891 labelled bees). ByteTrack: IDF1 "
         "0.795, MOTA 0.728, 63 ID switches, 180 unique IDs. BoT-SORT: IDF1 0.793, MOTA 0.732, 57 ID switches, 175 "
         "IDs. The two are nearly identical because BoT-SORT only adds camera-motion compensation and the camera is "
         "fixed. FPS includes detection at 1920 px and writing the video. Failure case (real frame 483, ByteTrack): "
         "in a crowded corner bee 280 changes from ID 152 to ID 165 (magenta); green boxes without a red one are "
         "labelled bees the detector missed at the frame edge. Caveat: the ground-truth identities were made by "
         "linking labelled boxes automatically (IoU >= 0.3), so IDF1 and ID switches are approximate.")

# ================================================================ 9 — conclusion
s = new_slide()
header(s, 9, "Conclusion", "What we achieved, and where we go next")
text(s, 0.6, 1.65, 4, 0.3, "Achieved", size=13, bold=True, color=NAVY)
for j, a in enumerate(["Fair comparison, same split", "CLAHE tested by retraining",
                       f"YOLOv8n · test mAP50-95 {yo_test['mAP50-95']:.3f}", "2 trackers · MOT metrics · video"]):
    chip(s, 0.6 + j * 3.08, 2.0, 2.9, a, fill=LIGHT, size=10, h=0.36)

text(s, 0.6, 2.7, 12, 0.3, "Next step: a per-frame pipeline to reduce ID switches and improve detection",
     size=13, bold=True, color=NAVY)
centers = pipeline(s, 0.6, 12.73, 3.75, [("film", "Frame", "IR video", MUTED),
                                        ("sliders", "CLAHE", "local contrast", AMBER),
                                        ("circle-half-stroke", "LMSF mask + Otsu", "bee / background", AMBER),
                                        ("draw-polygon", "Morphological", "refinement", AMBER),
                                        ("magnifying-glass", "YOLOv8n", "detection", NAVY),
                                        ("route", "Tracker", "IDs over time", TEAL)], d=0.66)
step = 12.13 / 6
bx0, bx1 = centers[1] - step / 2 + 0.1, centers[3] + step / 2 - 0.1
shape(s, MSO_SHAPE.RECTANGLE, bx0, 4.5, bx1 - bx0, 0.015, fill=AMBER, name="Planned bracket")
text(s, bx0, 4.56, bx1 - bx0, 0.3, "planned: applied to every frame before detection", size=10,
     color=AMBER, align=PP_ALIGN.CENTER, name="Planned label")

text(s, 0.6, 5.3, 12.13, 0.6, "Thank you for your attention", size=30, bold=True, align=PP_ALIGN.CENTER, name="Thank you")
text(s, 0.6, 5.95, 12.13, 0.4, "Questions?", size=15, color=AMBER, align=PP_ALIGN.CENTER, name="Questions")
footer(s, 10)
notes(s, "Achieved: one shared split for a fair detector comparison; the CLAHE filter tested by retraining (no gain, "
         "explained by the contrast measurement); YOLOv8n chosen on validation, test mAP50-95 0.595; a working "
         "tracking pipeline with two trackers, MOT metrics and output videos. Next step (planned, not implemented "
         "yet): a preprocessing pipeline applied to every frame before detection and tracking: CLAHE for local "
         "contrast, then an LMSF mask with Otsu thresholding to separate bees from the background, then "
         "morphological refinement of the mask, before the frame is fed to YOLOv8n and the tracker. The goal is to "
         "reduce ID switches and missed bees in crowded areas. Thank the jury.")

out = OUT / "VISION_Project_Presentation.pptx"
assert len(prs.slides) == N_SLIDES, len(prs.slides)
prs.save(out)
print("saved", out, out.stat().st_size // 1024, "KB")
