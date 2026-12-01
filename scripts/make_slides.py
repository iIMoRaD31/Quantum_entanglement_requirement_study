#!/usr/bin/env python
"""Progress-presentation deck (slides/progress_deck.pptx), built only from saved results.

Reads: the config, CLAUDE.md (H1 wording), the result tables, the locked prediction file, the
circuit-check and analysis logs, and the project code (circuit builder, cleaning rules, ordering
comparison). It never runs, re-runs or changes an experiment and writes only under slides/.

Every number on a slide comes from those files. A missing value is printed as a WARNING and shown
on the slide as a visible "[MISSING: ...]" marker; a figure that cannot be built becomes a
labelled placeholder box. The run ends with the list of warnings and the files used.

Run from the project root:
    .venv/bin/python scripts/make_slides.py
Render for a visual check:
    soffice --headless --convert-to pdf --outdir slides slides/progress_deck.pptx
    pdftoppm -png -r 80 slides/progress_deck.pdf slides/render/slide
"""
from __future__ import annotations

import datetime as dt
import difflib
import glob
import json
import math
import re
import subprocess
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from lxml import etree  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

# =============================================================================================
# CONFIG: every path, file name and fixed label used by this script. {train} and {k} are filled
# from configs/default.yaml (split.train_per_class, compression.k).
# =============================================================================================
ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "config": "configs/default.yaml",
    "claude_md": "CLAUDE.md",
    "data_summary": "results/tables/01b_data_summary.csv",
    "headroom": "results/tables/03_headroom_train{train}.csv",
    "measures": "results/tables/04_measures_train{train}_k{k}.csv",
    "predictions": "results/predictions/predictions_*.json",      # glob; the locked file
    "capability": "results/tables/05_capability_k{k}.csv",
    "circuit_log": "results/logs/05_circuit_checks.log",
    "runs": "results/runs.csv",
    "task_topology": "results/tables/07_task_topology.csv",
    "required": "results/tables/07_required_capability.csv",
    "ordering_tests": "results/tables/07_ordering_tests.csv",
    "analysis_log": "results/logs/07_analyze.log",
    "train_code": "src/qnlp_c1/train.py",
}
OUT_PPTX = "slides/progress_deck.pptx"
FIG_DIR = "slides/figs"
LOCK_TAG = "predictions-locked"
COURSE = "EGR 4402 Capstone Design"
PLACEHOLDERS = {"name": "[NAME]", "supervisor": "[SUPERVISOR]", "institution": "[INSTITUTION]", "date": "[DATE]"}
DECK_TITLE = "Predicting the Entangling Capability a Text-Classification Task Needs"
DECK_SUBTITLE = "from the nonlinearity of its decision boundary · progress presentation"
CIRCUIT_DRAW_TOPOLOGY = "circular"   # topology drawn with Qiskit's matplotlib drawer on the circuit slide

# ---- palette: defined once. Topology colors validated with the dataviz palette checker
# (all pairs; 'none' is a deliberate neutral gray for the no-entanglement baseline).
NAVY, ACCENT, ACCENT2 = "1B2A49", "2A78D6", "EB6834"
BG, CARD, GRID, MUTED = "F4F5F7", "FFFFFF", "D5DAE1", "5B6577"
TINT, TINT2 = "E3EEFB", "FDE9E0"
TOPO_COLOR = {"none": "4B5563", "linear": "2A78D6", "circular": "EB6834", "full": "1BAF7A"}
TOPO_MARKER = {"none": "o", "linear": "s", "circular": "^", "full": "D"}
FONT = "Arial"              # Liberation Sans (installed) is metric-compatible, so the PDF render keeps the layout
MPL_FONT = "Liberation Sans"

# ---- geometry (inches)
SW, SH, MX = 13.333, 7.5, 0.6
CW = SW - 2 * MX
TOP = 1.45                  # first content row

WARNINGS: list[str] = []
FIX_NOTES: list[str] = []
WORDS: dict[int, int] = {}


def warn(msg: str) -> None:
    print(f"WARNING: {msg}")
    WARNINGS.append(msg)


def missing(label: str) -> str:
    warn(f"missing value: {label}")
    return f"[MISSING: {label}]"


def hexc(h: str) -> str:
    return "#" + h


def sgn(v: float, spec: str = "+.4f") -> str:
    """Signed number with a typographic minus sign."""
    return format(v, spec).replace("-", "−")


# =============================================================================================
# Loading
# =============================================================================================

def load_inputs() -> dict:
    cfg_path = ROOT / FILES["config"]
    if not cfg_path.exists():
        sys.exit(f"config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text())
    fill = {"train": cfg["split"]["train_per_class"], "k": cfg["compression"]["k"]}
    paths = {}
    for key, rel in FILES.items():
        rel = rel.format(**fill)
        if "*" in rel:
            hits = sorted(glob.glob(str(ROOT / rel)))
            if len(hits) > 1:
                warn(f"{len(hits)} prediction files found; using the earliest (the original lock): {hits}")
            paths[key] = Path(hits[0]) if hits else ROOT / rel
        else:
            paths[key] = ROOT / rel
    missing_files = [f"{k}: {p}" for k, p in paths.items() if not p.exists()]
    print("Input files:")
    for k, p in paths.items():
        state = "ok" if p.exists() else "MISSING"
        print(f"  {state:7s} {k:15s} {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    for m in missing_files:
        warn(f"input file missing -> {m}")

    def read(key, fn):
        p = paths[key]
        if not p.exists():
            return None
        try:
            return fn(p)
        except Exception as exc:  # a broken file becomes a warning, not a crash
            warn(f"could not read {p}: {exc}")
            return None

    data = {
        "cfg": cfg, "paths": paths,
        "claude_md": read("claude_md", lambda p: p.read_text()),
        "data_summary": read("data_summary", pd.read_csv),
        "headroom": read("headroom", pd.read_csv),
        "measures": read("measures", pd.read_csv),
        "pred": read("predictions", lambda p: json.loads(p.read_text())),
        "capability": read("capability", pd.read_csv),
        "circuit_log": read("circuit_log", lambda p: p.read_text()),
        "runs": read("runs", pd.read_csv),
        "task_topology": read("task_topology", pd.read_csv),
        "required": read("required", pd.read_csv),
        "ordering_tests": read("ordering_tests", pd.read_csv),
        "analysis_log": read("analysis_log", lambda p: p.read_text()),
        "train_code": read("train_code", lambda p: p.read_text()),
    }
    return data


def git_lock_info(pred: dict | None) -> dict:
    """Tag, commit and commit date of the locked prediction (read-only git queries)."""
    info = {"tag": LOCK_TAG, "commit": None, "date": None}
    try:
        commit = subprocess.run(["git", "rev-list", "-n", "1", LOCK_TAG], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        date = subprocess.run(["git", "log", "-1", "--format=%cI", commit], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        info.update(commit=commit[:7], date=date)
    except Exception as exc:
        warn(f"git tag {LOCK_TAG!r} not readable ({exc}); using the prediction file's timestamp")
        if pred and pred.get("created_utc"):
            info["date"] = pred["created_utc"]
    return info


def short(display: str) -> tuple[str, str]:
    """'Enron-Spam (Enron office email vs spam)' -> ('Enron-Spam', '(Enron office email vs spam)')."""
    if " (" in display:
        a, b = display.split(" (", 1)
        return a, "(" + b
    return display, ""


# =============================================================================================
# pptx helpers
# =============================================================================================

def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def set_bg(slide, color: str) -> None:
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(color)


def _style_run(run, size, color, bold=False, italic=False, font=FONT, sub=False):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    if sub:
        run.font._rPr.set("baseline", "-25000")


SUB_RE = re.compile(r"_\{([^}]*)\}")


def emit_runs(p, text: str, size, color, bold, italic) -> int:
    """Add runs to paragraph p; '_{...}' becomes a real subscript run. Returns the word count."""
    for sym in ("τ", "k", "n", "N", "L"):   # keep "τ = +0.18" on one line
        text = text.replace(f"{sym} = ", f"{sym} = ")
    pos, pieces = 0, []
    for m in SUB_RE.finditer(text):
        if m.start() > pos:
            pieces.append((text[pos:m.start()], False))
        pieces.append((m.group(1), True))
        pos = m.end()
    if pos < len(text):
        pieces.append((text[pos:], False))
    for piece, sub in pieces:
        r = p.add_run()
        r.text = piece
        _style_run(r, size, color, bold, italic, sub=sub)
    return len(SUB_RE.sub(lambda m: m.group(1), text).split())


def _set_bullet(p, color: str, indent_in: float = 0.24) -> None:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent_in))))
    pPr.set("indent", str(-int(Inches(indent_in))))
    for tag in ("a:buClr", "a:buFont", "a:buChar", "a:buNone"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(buClr, qn("a:srgbClr")).set("val", color)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", FONT)
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def add_text(slide, x, y, w, h, paras, size=16, color=NAVY, bold=False, align="l", anchor="t",
             margin=0.0, space_after=4, line_spacing=None, count=True, name=None):
    """paras: list of str, or of lists of (text, {size,color,bold,italic}) runs, or of dicts with
    keys runs/bullet/size/space_after/align."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    _fill_tf(tf, paras, size, color, bold, align, space_after, line_spacing, count, slide)
    return box


def _fill_tf(tf, paras, size, color, bold, align, space_after, line_spacing, count, slide):
    words = 0
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        opts = {}
        if isinstance(para, dict):
            opts = para
            runs = para["runs"]
        else:
            runs = para
        if isinstance(runs, str):
            runs = [(runs, {})]
        p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[opts.get("align", align)]
        p.space_after = Pt(opts.get("space_after", space_after))
        if line_spacing:
            p.line_spacing = line_spacing
        for text, st in runs:
            words += emit_runs(p, text, st.get("size", opts.get("size", size)), st.get("color", color),
                               st.get("bold", bold), st.get("italic", False))
        if opts.get("bullet"):
            _set_bullet(p, opts.get("bullet_color", ACCENT))
    if count and slide is not None:
        idx = slide_index(slide)
        WORDS[idx] = WORDS.get(idx, 0) + words


def slide_index(slide) -> int:
    return list(slide.part.package.presentation_part.presentation.slides).index(slide) + 1


def strip_style(shape) -> None:
    """Drop the default <p:style> (theme fill, line and shadow): every look is set explicitly instead."""
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


def add_box(slide, x, y, w, h, fill=CARD, line=GRID, line_w=1.0, radius=0.08, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
            paras=None, size=14, color=NAVY, bold=False, align="c", anchor="m", margin=0.08, count=False, dash=False):
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    strip_style(shp)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(line_w)
        if dash:
            ln = shp.line._get_or_add_ln()
            etree.SubElement(ln, qn("a:prstDash")).set("val", "dash")
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if paras:
        _fill_tf(tf, paras, size, color, bold, align, 2, None, count, slide)
    return shp


def _arrow_ends(line_shape, head=False, tail=True):
    ln = line_shape.line._get_or_add_ln()
    for tag, on in (("a:headEnd", head), ("a:tailEnd", tail)):
        if on:
            el = etree.SubElement(ln, qn(tag))
            el.set("type", "triangle")
            el.set("w", "med")
            el.set("len", "med")


def add_arrow(slide, x1, y1, x2, y2, color=MUTED, width=1.5, head=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    strip_style(c)
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    _arrow_ends(c, head=head, tail=True)
    return c


def add_polyline_arrow(slide, points, color=MUTED, width=1.5):
    fb = slide.shapes.build_freeform(Inches(points[0][0]), Inches(points[0][1]), scale=1.0)
    fb.add_line_segments([(Inches(px), Inches(py)) for px, py in points[1:]], close=False)
    shp = fb.convert_to_shape()
    strip_style(shp)
    shp.fill.background()
    shp.line.color.rgb = rgb(color)
    shp.line.width = Pt(width)
    shp.shadow.inherit = False
    _arrow_ends(shp, tail=True)
    return shp


def add_picture(slide, path, x, y, w=None, h=None, label="figure"):
    """Insert a PNG; on failure a dashed placeholder box that says what is missing."""
    try:
        if path is None or not Path(path).exists():
            raise FileNotFoundError(path)
        kw = {}
        if w is not None:
            kw["width"] = Inches(w)
        if h is not None:
            kw["height"] = Inches(h)
        return slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    except Exception as exc:
        warn(f"figure '{label}' not inserted: {exc}")
        add_box(slide, x, y, w or 4, h or 3, fill=CARD, line=ACCENT2, dash=True,
                paras=[f"[FIGURE MISSING: {label}]"], size=16, color=ACCENT2, bold=True)
        return None


def table_style_none(gf) -> None:
    tbl = gf._element.graphic.graphicData.tbl
    tblPr = tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # "No Style, No Grid": every color set per cell
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")


def cell_borders(cell, bottom=GRID, top=None, width_pt=0.75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for el in tcPr.findall(qn(tag)):
            tcPr.remove(el)
    for i, (tag, color) in enumerate((("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom))):
        el = etree.Element(qn(tag))
        if color is None:
            el.set("w", "0")
            etree.SubElement(el, qn("a:noFill"))
        else:
            el.set("w", str(int(Pt(width_pt))))
            fill = etree.SubElement(el, qn("a:solidFill"))
            etree.SubElement(fill, qn("a:srgbClr")).set("val", color)
        tcPr.insert(i, el)


def add_table(slide, x, y, col_w, rows, row_h=0.42, size=13, header_size=None, header_fill=NAVY,
              zebra=True, aligns=None, header_rows=1, name=None, header_h=None):
    """rows: list of rows; a cell is a str, or a list of paragraphs (str or run lists), or a dict
    {text|paras, bold, color, fill, size, italic}."""
    nr, nc = len(rows), len(col_w)
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr))
    if name:
        gf.name = name
    table_style_none(gf)
    tbl = gf.table
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    hs = header_size or size
    for i, row in enumerate(rows):
        is_head = i < header_rows
        tbl.rows[i].height = Inches(header_h if (is_head and header_h) else row_h)
        for j in range(nc):
            spec = row[j] if j < len(row) else ""
            if not isinstance(spec, dict):
                spec = {"paras": spec if isinstance(spec, list) else [spec]}
            if "text" in spec:
                spec["paras"] = [spec["text"]]
            cell = tbl.cell(i, j)
            fill = spec.get("fill") or (header_fill if is_head else (("F8F9FB" if (i - header_rows) % 2 else CARD) if zebra else CARD))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(fill)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            color = spec.get("color", "FFFFFF" if is_head else NAVY)
            al = spec.get("align") or (aligns[j] if aligns else ("l" if j == 0 else "c"))
            paras = []
            for para in spec["paras"]:   # a "\n" inside a plain string starts a new paragraph
                paras.extend(para.split("\n") if isinstance(para, str) else [para])
            for k, para in enumerate(paras):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[al]
                p.space_after = Pt(0)
                runs = [(para, {})] if isinstance(para, str) else para
                for text, st in runs:
                    emit_runs(p, text, st.get("size", spec.get("size", hs if is_head else size)),
                              st.get("color", color), st.get("bold", spec.get("bold", is_head)),
                              st.get("italic", spec.get("italic", False)))
            cell_borders(cell, bottom=GRID if not is_head else header_fill)
    return gf


def two_line_name(display: str, size=13, sub_size=11) -> list:
    a, b = short(display)
    paras = [[(a, {"bold": True, "size": size})]]
    if b:
        paras.append([(b, {"size": sub_size, "color": MUTED})])
    return paras


def chrome(slide, number: int, tag: str, title: str) -> None:
    """Background, section tag, title, footer and slide number: identical on every content slide."""
    set_bg(slide, BG)
    add_text(slide, SW - MX - 5.0, 0.22, 5.0, 0.3, [tag.upper()], size=11, color=ACCENT, bold=True,
             align="r", count=False, name="section tag")
    add_text(slide, MX, 0.5, CW, 0.75, [title], size=30, color=NAVY, bold=True, anchor="t", count=False,
             name="title")
    add_text(slide, MX, 7.02, 7.0, 0.3, [f"{COURSE}  ·  {PLACEHOLDERS['date']}"], size=11, color=MUTED,
             count=False, name="footer")
    add_text(slide, SW - MX - 1.0, 7.02, 1.0, 0.3, [str(number)], size=11, color=MUTED, align="r",
             count=False, name="slide number")


def notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


# =============================================================================================
# Figures (matplotlib, sized to their slide box so the point sizes are real)
# =============================================================================================

def mpl_setup() -> None:
    plt.rcParams.update({
        "font.family": MPL_FONT, "font.size": 14, "axes.labelsize": 15, "xtick.labelsize": 14,
        "ytick.labelsize": 14, "legend.fontsize": 14, "axes.edgecolor": hexc(GRID),
        "axes.labelcolor": hexc(NAVY), "xtick.color": hexc(MUTED), "ytick.color": hexc(MUTED),
        "text.color": hexc(NAVY), "axes.linewidth": 1.0, "figure.facecolor": "none",
        "axes.facecolor": "none", "mathtext.fontset": "dejavusans",
    })


def save(fig, path: Path) -> Path:
    """Transparent PNG, so the chart sits on the slide background without a visible rectangle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, transparent=True)
    plt.close(fig)
    return path


def clean_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=hexc(GRID), linewidth=0.8)
        ax.set_axisbelow(True)


def fig_cnot_cost(path, n, layers, topologies, edge_list):
    counts = [len(edge_list(t, n)) for t in topologies]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    y = np.arange(len(topologies))[::-1]
    ax.barh(y, counts, color=[hexc(TOPO_COLOR[t]) for t in topologies], height=0.6)
    for yi, c in zip(y, counts):
        ax.text(c + 0.3, yi, f"{c} per layer · {c * layers} in circuit", va="center", fontsize=14, color=hexc(NAVY))
    ax.set_yticks(y, topologies)
    ax.set_xlim(0, max(counts) * 2.25 if max(counts) else 1)
    ax.set_xlabel(f"CNOT gates ({n} qubits, {layers} layers)")
    ax.tick_params(axis="y", colors=hexc(NAVY), length=0)
    clean_axes(ax, grid_axis=None)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return save(fig, path)


def _ring(ax, n, edges, color, r=1.0, node_r=0.2, fs=12, node_face="white", node_edge=NAVY, label=True,
          arrows=True):
    """Qubits on a circle (qubit 0 at the top, clockwise); one arrow per CNOT, control -> target."""
    from matplotlib.patches import Circle
    ang = [math.pi / 2 - 2 * math.pi * i / n for i in range(n)]
    pos = [(r * math.cos(a), r * math.sin(a)) for a in ang]
    for c, t in edges:
        (x0, y0), (x1, y1) = pos[c], pos[t]
        d = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        start = (x0 + ux * node_r * 1.1, y0 + uy * node_r * 1.1)   # stop at the node rims (data units)
        end = (x1 - ux * node_r * 1.15, y1 - uy * node_r * 1.15)
        ax.annotate("", xy=end, xytext=start, zorder=1,
                    arrowprops=dict(arrowstyle="-|>" if arrows else "-", color=hexc(color), lw=1.6,
                                    mutation_scale=11, shrinkA=0, shrinkB=0))
    for i, (px, py) in enumerate(pos):
        ax.add_patch(Circle((px, py), node_r, facecolor=node_face, edgecolor=hexc(node_edge), lw=1.4, zorder=2))
        if label:
            ax.text(px, py, str(i), ha="center", va="center", fontsize=fs, color=hexc(NAVY), zorder=3)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_entanglers(path, n, topologies, edge_list, size=(8.6, 1.95)):
    fig, axes = plt.subplots(1, len(topologies), figsize=size)
    for ax, t in zip(axes, topologies):
        e = edge_list(t, n)
        _ring(ax, n, e, TOPO_COLOR[t], node_r=0.14, label=False, node_face=hexc(NAVY))
        ax.set_title(f"{t} · {len(e)} CNOT{'s' if len(e) != 1 else ''}", fontsize=14, color=hexc(NAVY), pad=3)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.01, wspace=0.05)
    return save(fig, path)


def fig_title_motif(path, n, edge_list):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    _ring(ax, n, edge_list("full", n), "8FB8EA", node_r=0.16, node_face="none", node_edge="8FB8EA", label=False,
          arrows=False)
    fig.subplots_adjust(0, 0, 1, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, transparent=True)
    plt.close(fig)
    return path


def fig_circuit(path, n, topology, build_circuit, edge_list):
    """Qiskit matplotlib drawing: encoding + ONE ansatz layer (the second layer is identical with new weights)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    qc, xp, wp = build_circuit(n, 1, topology)
    theta, phi = ParameterVector("θ", n), ParameterVector("φ", n)
    # weight order of circuits.py: w[i] = theta_i (RY), w[n + i] = phi_i (RZ) in layer 0
    qc = qc.assign_parameters({**{wp[i]: theta[i] for i in range(n)}, **{wp[n + i]: phi[i] for i in range(n)}})
    n_rot = 2 * n
    d = QuantumCircuit(n)
    for idx, inst in enumerate(qc.data):
        if idx == 0:
            d.barrier(label="encode")
        if idx == n:
            d.barrier(label="layer")
        if idx == n + n_rot:
            d.barrier(label="entangle")
        d.append(inst.operation, inst.qubits, inst.clbits)
    d.barrier(label="readout")
    # The drawer's gate boxes have a fixed height: 19/13 pt is the largest text that still fits inside them.
    style = {"name": "bw", "fontsize": 19, "subfontsize": 13, "backgroundcolor": "none",
             "linecolor": hexc(NAVY), "textcolor": hexc(NAVY), "gatetextcolor": hexc(NAVY),
             "barrierfacecolor": hexc(GRID),
             "displaycolor": {"ry": [hexc(TINT), hexc(NAVY)], "rz": [hexc(TINT), hexc(NAVY)],
                              "cx": [hexc(NAVY), "#FFFFFF"]}}
    with plt.rc_context({"mathtext.fontset": "dejavusans", "font.family": "DejaVu Sans"}):
        fig = d.draw("mpl", fold=-1, plot_barriers=True, style=style)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220, bbox_inches="tight", transparent=True)
    natural_w = fig.get_size_inches()[0]
    plt.close(fig)
    return path, natural_w


def fig_capability(path, cap: pd.DataFrame, topologies):
    cap = cap.set_index("topology").reindex(topologies)
    fig, ax = plt.subplots(figsize=(7.3, 4.6))
    x = np.arange(len(topologies))
    ax.bar(x, cap["capability"], width=0.6, color=[hexc(TOPO_COLOR[t]) for t in topologies], zorder=2)
    ax.errorbar(x, cap["capability"], yerr=cap["sd"], fmt="none", ecolor=hexc(NAVY), elinewidth=1.4,
                capsize=6, zorder=3)
    for xi, t in zip(x, topologies):
        v, s = cap.loc[t, "capability"], cap.loc[t, "sd"]
        ax.text(xi, v + s + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=15, color=hexc(NAVY),
                fontweight="bold")
    ax.set_xticks(x, [f"{t}\n{int(cap.loc[t, 'cnots_per_layer'])} CNOTs/layer" for t in topologies])
    ax.tick_params(axis="x", colors=hexc(NAVY), length=0)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Meyer–Wallach capability Q (mean ± SD)")
    clean_axes(ax)
    fig.tight_layout()
    return save(fig, path)


def fig_accuracy(path, tt: pd.DataFrame, tasks, topologies, names, chance, no_signal):
    fig, ax = plt.subplots(figsize=(6.1, 4.75))
    offs = np.linspace(-0.27, 0.27, len(topologies))
    for k, t in enumerate(topologies):
        sub = tt[tt.topology == t].set_index("task").reindex(tasks)
        ax.errorbar(np.arange(len(tasks)) + offs[k], sub["test_acc_mean"], yerr=sub["test_acc_sd"],
                    fmt=TOPO_MARKER[t], color=hexc(TOPO_COLOR[t]), markersize=8, elinewidth=1.4, capsize=3,
                    label=t, zorder=3, markeredgecolor="white", markeredgewidth=0.8)
    ax.axhline(chance, color=hexc(MUTED), linestyle="--", linewidth=1.3, zorder=1)
    ax.axhline(no_signal, color=hexc(ACCENT2), linestyle=":", linewidth=1.6, zorder=1)
    ax.text(-0.42, chance - 0.008, f"chance {chance:.2f}", ha="left", va="top", fontsize=14,
            color=hexc(MUTED))
    ax.text(-0.42, no_signal + 0.008, f"no-signal threshold {no_signal:.2f}", ha="left",
            va="bottom", fontsize=14, color=hexc(ACCENT2))
    ax.set_xticks(np.arange(len(tasks)), [short(names[t])[0] for t in tasks])
    ax.tick_params(axis="x", colors=hexc(NAVY), length=0)
    ax.set_xlim(-0.5, len(tasks) - 0.5)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("test accuracy (mean ± SD over seeds)")
    clean_axes(ax)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, handletextpad=0.2,
              columnspacing=0.9, fontsize=14)
    fig.tight_layout()
    return save(fig, path)


def fig_required_vs_pred(path, tasks, names, required, req_topo, combined, gap, capability):
    """Required capability (y, ordinal: one level per topology, labelled with its value) against each locked score."""
    fig, axes = plt.subplots(1, 2, figsize=(5.95, 4.1), sharey=True)
    levels = sorted(set(capability.values()))
    level_of = {v: i for i, v in enumerate(levels)}
    names_at = {v: "/".join(t for t, c in capability.items() if c == v) for v in levels}
    ylev = {t: level_of[min(levels, key=lambda v: abs(v - required[t]))] for t in tasks}
    for ax, (score, xlabel) in zip(axes, ((combined, "combined score\n(main)"),
                                          (gap, "gap: SVM − LR\n(secondary)"))):
        xs = np.array([score[t] for t in tasks])
        span = xs.max() - xs.min() or 1
        for t in tasks:
            ax.scatter(score[t], ylev[t], s=90, color=hexc(ACCENT), zorder=3, edgecolor="white", lw=1)
        # labels centred above each point; a second point on the same level gets its label below
        seen_levels = set()
        for t in sorted(tasks, key=lambda t: score[t]):
            below = ylev[t] in seen_levels
            seen_levels.add(ylev[t])
            ax.annotate(short(names[t])[0], (score[t], ylev[t]), xytext=(0, -11 if below else 11),
                        textcoords="offset points", ha="center", va="top" if below else "bottom",
                        fontsize=14, color=hexc(NAVY))
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_xlim(xs.min() - 0.3 * span, xs.max() + 0.3 * span)
        ax.locator_params(axis="x", nbins=4)
        clean_axes(ax)
    axes[0].set_yticks(range(len(levels)), [f"{names_at[v]} {v:.3f}" for v in levels], fontsize=13)
    axes[0].set_ylabel("required capability (ordered levels)", fontsize=14)
    axes[0].set_ylim(-0.5, len(levels) - 0.5)
    fig.tight_layout()
    return save(fig, path)


def eq_png(latex: str, path: Path, fontsize=20, color=NAVY) -> tuple[Path, float, float]:
    """Equation rendered with matplotlib mathtext (STIX fonts), sized so that 1 pt = 1 pt on the slide."""
    with plt.rc_context({"mathtext.fontset": "stix", "font.family": "STIXGeneral"}):
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.patch.set_alpha(0)
        fig.text(0, 0, latex, fontsize=fontsize, color=hexc(color))
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return path, w / 300, h / 300


# =============================================================================================
# Derived values (all from the loaded files)
# =============================================================================================

def derive(D: dict) -> dict:
    cfg = D["cfg"]
    V: dict = {}
    V["tasks"] = list(cfg["tasks"])
    V["topologies"] = list(cfg["circuit"]["topologies"])
    V["names"] = {t: cfg["datasets"][t]["display_name"] for t in V["tasks"]}
    V["k"] = int(cfg["compression"]["k"])
    V["L"] = int(cfg["circuit"]["layers"])
    V["split"] = cfg["split"]
    V["train"] = cfg["train"]
    V["gate"] = float(cfg["headroom"]["min_rbf_svm_acc"])
    V["no_signal"] = float(cfg["analysis"]["no_signal_acc"])
    V["primary"] = cfg["compression"]["primary_variant"]
    V["cv_folds"] = int(cfg["nonlinearity"]["cv_folds"])

    # H1, verbatim from CLAUDE.md
    m = re.search(r"\*\*H1\.\*\*\s*(.+)", D["claude_md"] or "")
    V["h1"] = m.group(1).replace("*", "").strip() if m else missing("H1 sentence in CLAUDE.md")

    # parameter counts from the code
    try:
        from qnlp_c1.circuits import n_quantum_params
        from qnlp_c1.simulator import TorchVQC
        counts = {t: sum(p.numel() for p in TorchVQC(V["k"], V["L"], t).parameters()) for t in V["topologies"]}
        V["n_q"] = n_quantum_params(V["k"], V["L"])
        V["n_total"] = counts
        V["n_c"] = V["k"] + 1
        if len(set(counts.values())) != 1:
            warn(f"parameter counts differ across topologies: {counts}")
        if D["runs"] is not None and set(D["runs"]["n_params"]) != set(counts.values()):
            warn(f"runs.csv n_params {set(D['runs']['n_params'])} != code {set(counts.values())}")
    except Exception as exc:
        warn(f"parameter count from code failed: {exc}")
        V["n_q"] = V["n_c"] = None
        V["n_total"] = {}

    # equivalence check (torch vs Qiskit), from the circuit-check log
    diffs = [float(x) for x in re.findall(r"max \|<Z> torch - <Z> Qiskit\| = ([0-9.eE+-]+)", D["circuit_log"] or "")]
    V["equiv_max"] = max(diffs) if diffs else None
    if not diffs:
        missing("torch vs Qiskit equivalence result (05 log)")

    # loss / optimizer as written in train.py
    code = D["train_code"] or ""
    V["loss_name"] = "BCE with logits" if "BCEWithLogitsLoss" in code else missing("loss in train.py")
    V["opt_name"] = "Adam" if "optim.Adam" in code else missing("optimizer in train.py")

    # capability
    cap = D["capability"]
    V["cap"] = dict(zip(cap["topology"], cap["capability"])) if cap is not None else {}
    V["cap_n"] = int(cap["n_samples"].iloc[0]) if cap is not None else None

    # accuracy table: 07 CSV, cross-checked against runs.csv
    tt = D["task_topology"]
    if tt is not None and D["runs"] is not None:
        r = D["runs"].groupby(["task", "topology"])["test_acc"].agg(["mean", "count"])
        for _, row in tt.iterrows():
            rm = r.loc[(row.task, row.topology)]
            if abs(rm["mean"] - row.test_acc_mean) > 1e-9 or rm["count"] != row.n_seeds:
                warn(f"07 table vs runs.csv mismatch for {row.task}/{row.topology}")
    V["n_seeds"] = int(tt["n_seeds"].min()) if tt is not None else None
    V["seeds"] = sorted(D["runs"]["seed"].unique()) if D["runs"] is not None else []

    # paired differences vs none with seed-bootstrap intervals, from the analysis log
    V["paired"] = {}
    log = D["analysis_log"] or ""
    section = log.split("Required capability per task")[0]
    cur = None
    for line in section.splitlines():
        for t in V["tasks"]:
            if line.strip().startswith(V["names"][t]):
                cur = t
        m = re.match(r"\s+(\w+)\s+- none: ([+-]\d\.\d+)\s+seed-bootstrap 95% \[([+-]\d\.\d+), ([+-]\d\.\d+)\]", line)
        if m and cur:
            V["paired"][(cur, m.group(1))] = tuple(float(v) for v in m.group(2, 3, 4))
    if len(V["paired"]) != len(V["tasks"]) * (len(V["topologies"]) - 1):
        warn(f"paired differences parsed for {len(V['paired'])} task/topology pairs only")
    return V


# =============================================================================================
# Slides
# =============================================================================================

def s_title(prs, V, figs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(s, NAVY)
    add_picture(s, figs.get("motif"), SW - 4.9, 1.55, w=4.2, label="title motif")
    add_text(s, MX, 1.7, 7.6, 1.9, [DECK_TITLE], size=36, color="FFFFFF", bold=True, count=False)
    add_text(s, MX, 3.6, 7.6, 0.6, [DECK_SUBTITLE], size=18, color="BCD3F2", count=False)
    add_text(s, MX, 4.75, 7.6, 1.3, [
        [(PLACEHOLDERS["name"], {"bold": True})],
        [("Supervisor: ", {"color": "BCD3F2"}), (PLACEHOLDERS["supervisor"], {})],
        [(PLACEHOLDERS["institution"], {})]], size=18, color="FFFFFF", count=False)
    add_text(s, MX, 7.02, 8.0, 0.3, [f"{COURSE}  ·  {PLACEHOLDERS['date']}"], size=11, color="BCD3F2", count=False)
    notes(s, "This progress presentation covers contribution 1 of the capstone: predicting, before any quantum "
             "training, how much entangling capability a text-classification task needs, and testing that "
             "prediction against a full run. I will cover motivation, method, data, implementation and all results, "
             "including where the prediction failed. Likely question: what is new compared with a hyperparameter "
             "sweep? The task ordering is predicted and locked before training, so the claim can fail.")
    return s


def s_problem(prs, V, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "1 · Introduction & objectives", "Entanglement is costly, and its need is unknown")
    items = [("Two-qubit gates", ": the noisiest, slowest operations"),
             ("More CNOTs", ": more depth, noise and routing"),
             ("Entanglement is chosen by sweep", ", not by need")]
    y = TOP + 0.25
    for lead, rest in items:
        add_box(s, MX, y, 6.2, 0.82, fill=CARD, line=GRID, paras=[[(lead, {"bold": True}), (rest, {})]],
                size=17, align="l", margin=0.25, count=True)
        y += 1.02
    add_picture(s, figs.get("cnot"), 7.1, TOP, w=5.6, label="CNOT count per topology")
    add_box(s, MX, 5.25, CW, 1.25, fill=TINT, line=None, radius=0.1, margin=0.3, align="l", count=True, paras=[
        [("Question  ", {"bold": True, "color": ACCENT}),
         ("Can a task's nonlinearity predict, before training, the entangling capability its quantum "
          "classifier needs?", {})]], size=20)
    notes(s, "Two-qubit gates are the most error-prone operations on current hardware, and every entangling layer "
             "adds depth and, on real chips, routing overhead. In practice the entangling structure of a variational "
             "circuit is chosen by trial and error. The chart shows the CNOT cost of the four entanglers used here. "
             "Likely question: why not simply sweep? A sweep needs a full training ladder per task; a validated "
             "predictor would avoid that.")


def s_objective(prs, V, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "1 · Introduction & objectives", "Objective, research question and hypothesis")
    add_text(s, MX, TOP, CW, 0.95, [
        [("Objective  ", {"bold": True, "color": ACCENT}),
         ("Predict a task's required entangling capability before any quantum training.", {})],
        [("Research question  ", {"bold": True, "color": ACCENT}),
         ("Does decision-boundary nonlinearity predict it?", {})]], size=18, space_after=8)
    add_box(s, MX, 2.75, CW, 1.5, fill=CARD, line=GRID, radius=0.06, margin=0.3, align="l", count=True, paras=[
        [("H1  ", {"bold": True, "color": ACCENT, "size": 20}), (V["h1"], {"size": 19})]])
    labels = [("Nonlinearity predictors", "gap · L3 · N4"), ("Predicted ordering", "of the tasks"),
              ("Locked", "git tag, before training"), ("Compared", "with VQC required capability")]
    bw, gap = 2.65, (CW - 4 * 2.65) / 3
    for i, (a, b) in enumerate(labels):
        x = MX + i * (bw + gap)
        fill = ACCENT if i == 2 else CARD
        col = "FFFFFF" if i == 2 else NAVY
        sub = "FFFFFF" if i == 2 else MUTED
        add_box(s, x, 4.95, bw, 1.25, fill=fill, line=None if i == 2 else GRID,
                paras=[[(a, {"bold": True, "color": col})], [(b, {"color": sub, "size": 14})]], size=16)
        if i < 3:
            add_arrow(s, x + bw + 0.06, 5.575, x + bw + gap - 0.06, 5.575, color=MUTED, width=2)
    notes(s, "The hypothesis is about orderings across tasks: if task A is more nonlinear than task B, it should "
             "need at least as much entangling capability. The predictors are computed and locked before any quantum "
             "training, then compared with the measured required capability; a null result is a valid outcome. "
             "Likely question: why orderings and not a regression? With four tasks a fitted model is not "
             "supportable, so rank agreement is the honest test.")


def s_workflow(prs, V, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "2 · Methodology", "Pipeline: from text to a quantum classifier")
    k, L = V["k"], V["L"]
    lo, hi = V["scale"]
    row1 = [("Text", "one sentence, article or email"), ("all-mpnet-base-v2", f"frozen · {V['emb_dim']}-d"),
            ("StandardScaler", "per feature"), ("PCA", f"k = {k} components"),
            ("Min-max scaling", f"to [{lo}, {hi}]")]
    bw, by, bh = 2.08, 1.55, 0.95
    gap = (CW - 5 * bw) / 4
    xs = [MX + i * (bw + gap) for i in range(5)]
    # band marking what is fitted on the training split only
    add_box(s, xs[2] - 0.12, by - 0.12, xs[4] + bw - xs[2] + 0.24, bh + 0.52, fill=TINT, line=None, radius=0.06)
    add_text(s, xs[2], by + bh + 0.08, xs[4] + bw - xs[2], 0.3, ["fitted on the training split only"], size=13,
             color=ACCENT, bold=True, align="c", count=False)
    for i, (a, b) in enumerate(row1):
        add_box(s, xs[i], by, bw, bh, paras=[[(a, {"bold": True})], [(b, {"size": 13, "color": MUTED})]], size=15)
        if i < 4:
            add_arrow(s, xs[i] + bw + 0.04, by + bh / 2, xs[i + 1] - 0.04, by + bh / 2, width=1.75)
    # VQC container
    vy, vh = 3.3, 1.75
    vx, vw = MX, 8.95
    add_box(s, vx, vy, vw, vh, fill="EEF1F5", line=GRID, radius=0.05)
    add_text(s, vx + vw - 5.15, vy + 0.06, 5.0, 0.3, [f"Variational quantum classifier · {k} qubits"], size=13,
             color=MUTED, bold=True, align="r", count=False)
    row2 = [("Angle encoding", "RY(x_{i}) on qubit i"), (f"Ansatz × {L} layers", "RY(θ), RZ(φ) + CNOTs"),
            ("Readout", f"⟨Z_{{0}}⟩ … ⟨Z_{{{k - 1}}}⟩"), ("Linear layer", f"{k} → 1, BCE loss")]
    bw2, gap2 = 1.95, 0.27
    xs2 = [vx + 0.2 + i * (bw2 + gap2) for i in range(4)]
    for i, (a, b) in enumerate(row2):
        add_box(s, xs2[i], vy + 0.45, bw2, 1.05, fill=CARD, line=ACCENT if i == 1 else GRID, line_w=2 if i == 1 else 1,
                paras=[[(a, {"bold": True})], [(b, {"size": 13, "color": MUTED})]], size=14)
        if i < 3:
            add_arrow(s, xs2[i] + bw2 + 0.03, vy + 0.975, xs2[i + 1] - 0.03, vy + 0.975, width=1.75)
    add_text(s, xs2[1] - 0.3, vy + 1.52, bw2 + 0.6, 0.25, ["entangler topology varied"], size=12, color=ACCENT,
             bold=True, align="c", count=False)
    # features -> VQC (return path) and -> classical branch
    fx = xs[4] + bw / 2
    jy = by + bh + 0.5
    add_polyline_arrow(s, [(fx, by + bh), (fx, jy + 0.12), (xs2[0] + bw2 / 2, jy + 0.12), (xs2[0] + bw2 / 2, vy + 0.45)],
                       width=1.75)
    cx, cw = vx + vw + 0.35, SW - MX - (vx + vw + 0.35)
    add_arrow(s, fx, jy + 0.12, fx, vy + 0.02, width=1.75)
    add_box(s, cx, vy, cw, vh, fill=CARD, line=ACCENT2, line_w=1.5, radius=0.06, paras=[
        [("Nonlinearity measures", {"bold": True})], [("gap · L3 · N4", {"size": 14})],
        [("on the same features", {"size": 13, "color": ACCENT2, "bold": True})]], size=15)
    # results row: both outcomes meet in the H1 comparison
    ry, rh = 5.6, 0.8
    rx, rw = xs2[2], xs2[3] + bw2 - xs2[2]
    add_box(s, rx, ry, rw, rh, fill=CARD, line=GRID,
            paras=[[("Required capability", {"bold": True})], [("from test accuracy of the 4 topologies", {"size": 13, "color": MUTED})]], size=14)
    add_arrow(s, rx + rw / 2, vy + vh + 0.02, rx + rw / 2, ry - 0.02, width=1.75)
    add_box(s, cx, ry, cw, rh, fill=CARD, line=GRID,
            paras=[[("Predicted ordering", {"bold": True})], [("locked before training", {"size": 13, "color": MUTED})]], size=14)
    add_arrow(s, cx + cw / 2, vy + vh + 0.02, cx + cw / 2, ry - 0.02, width=1.75)
    add_arrow(s, rx + rw + 0.05, ry + rh / 2, cx - 0.05, ry + rh / 2, color=ACCENT, width=2, head=True)
    add_text(s, rx + rw - 2.0, ry + rh + 0.06, cx - rx - rw + 4.0, 0.3, ["H1 test: compare the orderings"], size=13,
             color=ACCENT, bold=True, align="c", count=False)
    notes(s, f"Text is embedded by a frozen sentence encoder and compressed to k = {k} features, one per qubit; the "
             "scaler, PCA and angle scaling are fitted on the training split only. The circuit loads each feature as a "
             "rotation angle, applies trainable layers whose CNOT entangler is the only thing varied, and reads out "
             "every qubit's Z expectation into a linear layer. The nonlinearity measures use exactly the same features "
             f"the circuit sees. Likely question: why only {k} qubits? k was set by a pre-registered headroom rule on "
             "classical accuracy and is the same for every task.")


def s_theory(prs, V, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "2 · Methodology", "Measuring nonlinearity and entanglement")
    cards = [("Task nonlinearity", "before training", ACCENT2),
             ("Circuit entangling capability", "Meyer–Wallach", ACCENT),
             ("Required capability", "after training", ACCENT)]
    cw, gap = 3.88, (CW - 3 * 3.88) / 2
    xs = [MX + i * (cw + gap) for i in range(3)]
    for x, (a, b, col) in zip(xs, cards):
        add_box(s, x, TOP, cw, 4.75, fill=CARD, line=GRID, radius=0.04)
        add_text(s, x + 0.25, TOP + 0.18, cw - 0.5, 0.75, [[(a, {"bold": True})], [(b, {"color": col, "size": 13, "bold": True})]],
                 size=16, count=False)
    eqs = figs.get("eqs", {})

    def put_eq(key, x, y, maxw):
        if key not in eqs:
            add_picture(s, None, x, y, w=maxw, h=0.5, label=f"equation {key}")
            return y + 0.6
        p, w, h = eqs[key]
        if w > maxw:
            scale = maxw / w
            if 21 * scale < 14:
                warn(f"equation {key} scaled to {21 * scale:.1f} pt")
            w, h = w * scale, h * scale
        add_picture(s, p, x, y, w=w, h=h, label=f"equation {key}")
        return y + h

    def note(x, y, w, text, h=0.62):
        add_text(s, x, y, w, h, [text], size=14, color=MUTED, count=True)
        return y + h

    x, w = xs[0] + 0.25, cw - 0.5
    y = TOP + 1.05
    y = put_eq("gap", x, y, w) + 0.06
    y = note(x, y, w, f"{V['cv_folds']}-fold CV accuracy", 0.35) + 0.2
    y = put_eq("lorena", x, y, w) + 0.06
    y = note(x, y, w, "x′: interpolated same-class points; h: linear (L3), 1-NN (N4)", 0.62) + 0.2
    y = put_eq("combined", x, y, w) + 0.06
    note(x, y, w, "r: rank across tasks, equal weights", 0.35)

    x, w = xs[1] + 0.25, cw - 0.5
    y = TOP + 1.05
    y = put_eq("mw", x, y, w) + 0.06
    y = note(x, y, w, "ρ_{k}: one-qubit state; product state 0, GHZ 1", 0.62) + 0.2
    y = put_eq("cap", x, y, w) + 0.06
    note(x, y, w, f"ansatz only, N = {V['cap_n']} random θ", 0.35)

    x, w = xs[2] + 0.25, cw - 0.5
    y = TOP + 1.05
    y = put_eq("req", x, y, w) + 0.06
    note(x, y, w, "ā: mean test accuracy over seeds; s: seed SD of the best circuit", 0.62)
    notes(s, "The gap compares a tuned RBF-SVM with a tuned logistic regression on the same features: a positive gap "
             "means curvature helps. L3 and N4, from Lorena et al., test a linear and a nearest-neighbour classifier on "
             "points interpolated between examples of the same class. Meyer–Wallach Q is 0 for product states and 1 for "
             "GHZ-type states; a circuit's capability is its mean over random parameters, and the required capability "
             "is the least-entangling circuit within one SD of the best. Likely question: why the best circuit's SD? "
             "It was fixed in advance, before any result.")


def s_choices(prs, V, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "2 · Methodology", "Methodological choices")
    n_tot = sorted(set(V["n_total"].values()))
    n_txt = str(n_tot[0]) if len(n_tot) == 1 else missing("single parameter count")
    seeds = V["train"]["seeds"]
    rows = [["Choice", "Why"],
            [[[("Only the entangler topology varies", {"bold": True})],
              [(f"{n_txt} trainable parameters for every topology", {"size": 12, "color": MUTED})]],
             "Accuracy differences come from entanglement, not model size. With ⟨Z_{i}⟩ readout, 'none' is additive, "
             "so any gain is a feature interaction."],
            [[[("Frozen sentence embedder", {"bold": True})],
              [("all-mpnet-base-v2, same for all tasks", {"size": 12, "color": MUTED})]],
             "One fixed representation: differences between tasks come from the tasks, not from fine-tuning."],
            [[[("Leak-free compression", {"bold": True})],
              [("scaler, PCA, [0, π] fitted on train only", {"size": 12, "color": MUTED})]],
             "No validation or test information reaches the features or the measures (refit inside every CV fold)."],
            [[[("Prediction locked before training", {"bold": True})],
              [(f"git tag '{LOCK_TAG}'", {"size": 12, "color": MUTED})]],
             "The ordering cannot be adjusted to the results; the test can fail."],
            [[[(f"{len(seeds)} seeds per task and topology", {"bold": True})],
              [(f"seeds {seeds[0]}–{seeds[-1]}: initialization and batch order", {"size": 12, "color": MUTED})]],
             "Separates topology effects from training noise; gives the SD used for required capability."]]
    add_table(s, MX, TOP + 0.05, [4.6, CW - 4.6], rows, row_h=0.88, size=15, header_size=15,
              aligns=["l", "l"], name="choices", header_h=0.5)
    notes(s, "Each choice removes a confound. CNOTs have no parameters, so all four circuits have the same parameter "
             "count, and with per-qubit Z readout the circuit without CNOTs is additive in the features, so a gain from "
             "entanglement is a gain from feature interactions. The prediction file was committed and tagged before "
             "the first training run. Likely question: does the frozen embedder bias the result? It fixes the "
             "representation for every task; another embedder would be a robustness check.")


def s_tasks(prs, V, D, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "3 · Data", "Four binary text-classification tasks")
    cfg = D["cfg"]
    ds = D["data_summary"].set_index("task") if D["data_summary"] is not None else None
    sp = V["split"]
    text_kind = {"ag_business_scitech": "news title + description", "sst2": "movie-review sentence",
                 "enron_spam": "email subject + body", "liar": "political statement"}
    rows = [["Task", "Text", "Classes (0 / 1)", "Source", "Per class\ntrain / val / test", "Pool*", "Max\ntokens"]]
    for t in V["tasks"]:
        dcfg = cfg["datasets"][t]
        cls = f"{dcfg['class_names'][0]} / {dcfg['class_names'][1]}"
        if t == "liar":
            cls += " (6 labels → 2)"
        src = dcfg["hf_attempts"][0]["id"] if t != "liar" else "UCSB liar_dataset.zip"
        if t == "liar":
            pass
        pool = f"{int(ds.loc[t, 'max_balanced_size']):,}" if ds is not None and t in ds.index else missing(f"pool size {t}")
        ml = cfg["embedder"]["max_length"].get(t, cfg["embedder"]["max_length"]["default"])
        rows.append([two_line_name(V["names"][t]), (text_kind[t] if t in text_kind else missing(f"text type {t}")), cls, src,
                     f"{sp['train_per_class']:,} / {sp['val_per_class']:,} / {sp['test_per_class']:,}", pool, str(ml)])
    add_table(s, MX, TOP + 0.05, [2.45, 1.85, 2.35, 2.0, 1.75, 0.95, 0.78], rows, row_h=0.72, size=13,
              header_size=12, name="tasks", header_h=0.62)
    fake = [k for k, v in cfg["datasets"]["liar"]["binary_map"].items() if v == 1]
    real = [k for k, v in cfg["datasets"]["liar"]["binary_map"].items() if v == 0]
    add_text(s, MX, 5.35, CW, 1.4, [
        [("Balanced, identical sizes for all tasks; splits disjoint. ", {}),
         ("LIAR: fake = " + ", ".join(fake) + "; real = " + ", ".join(real) + "; statement text only.", {})],
        [("* pool: largest balanced size per class after cleaning and deduplication", {"size": 12, "color": MUTED})]],
        size=14, color=NAVY, space_after=6)
    notes(s, f"Four binary tasks, exactly balanced and the same size: {sp['train_per_class']} training, "
             f"{sp['val_per_class']} validation and {sp['test_per_class']} test examples per class. The pool column "
             "shows how many examples per class were available after cleaning; SST-2 sets the ceiling. Enron-Spam is "
             "named 'Enron office email vs spam' because part of its signal is office-email style. Likely question: "
             "why keep LIAR? It is a hard, near-chance task kept as a low-signal reference point.")


CLEAN_EXAMPLES = {
    # Excerpts copied from the Step 1b log (results/logs/01b_prepare_*.log); the "after" text is
    # recomputed here with the project's own cleaning rules (src/qnlp_c1/cleaning.py).
    "ag_business_scitech": [
        ("R1 broken HTML entities", "Big Blue #39;s Blades Up Server Speed Stakes"),
        ("R2 HTML tags", "Nvidia #39;s new GeForce 6200 with <b>...</b> PCI Express"),
        ("R4 agency prefix", "We Got Survey Wrong NEW YORK (Reuters) - Chief executives in the U.S."),
        ("R5 ticker tags", "maker PeopleSoft Inc. (PSFT.O: Quote, Profile, Research) accepted"),
    ],
    "enron_spam": [
        ("E1 header lines", "regards\nmike\nfrom : ted murphy\nto : mike jordan / lon / ect @ ect\ncc :\nsubject : london risk reporting"),
        ("E5 addresses", "hello aynoway @ em . ca ,\nwe tried to contact you earlier"),
        ("E6 company token", "as large as enron is , it is refreshing"),
        ("E7 years", "not completed by june 25 , 2005 we will be forced"),
    ],
}


def _diff_runs(before: str, after: str):
    """Runs for the before/after lines: removed tokens in orange, inserted tokens in blue."""
    a, b = before.split(), after.split()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    ra, rb = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        ta, tb_ = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        if op == "equal":
            ra.append((ta + " ", {"color": MUTED}))
            rb.append((tb_ + " ", {}))
        else:
            if ta:
                ra.append((ta + " ", {"color": ACCENT2, "bold": True}))
            if tb_:
                rb.append((tb_ + " ", {"color": ACCENT, "bold": True}))
    return ra, rb


def s_cleaning(prs, V, D, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "3 · Data", "Data cleaning: remove artifacts, keep content")
    from qnlp_c1.cleaning import apply_rules, normalize_whitespace, task_rules
    cw, gap = 5.95, CW - 2 * 5.95
    for col, task in enumerate(["ag_business_scitech", "enron_spam"]):
        x = MX + col * (cw + gap)
        add_box(s, x, TOP, cw, 4.05, fill=CARD, line=GRID, radius=0.04)
        add_text(s, x + 0.2, TOP + 0.1, cw - 0.4, 0.35, [[(short(V["names"][task])[0], {"bold": True}),
                 ("  before → after", {"color": MUTED, "size": 13})]], size=16, count=False)
        try:
            rules = task_rules(D["cfg"], task)
        except Exception as exc:
            warn(f"cleaning rules for {task} not loaded: {exc}")
            rules = None
        y = TOP + 0.5
        for label, raw in CLEAN_EXAMPLES[task]:
            if rules is None:
                after = missing(f"cleaned example {label}")
            else:
                after = normalize_whitespace(apply_rules(raw, rules))
            before = normalize_whitespace(raw)
            if after == before:
                warn(f"cleaning example {label!r} unchanged by the rules")
            ra, rb = _diff_runs(before, after)
            # height from an estimate of wrapped lines (12 pt Arial: about 66 characters per 5.5 in)
            per_line = int((cw - 0.4) * 12)
            lines = 1 + math.ceil((len(before) + 8) / per_line) + math.ceil((len(after) + 7) / per_line)
            h = 0.215 * lines + 0.12
            add_text(s, x + 0.2, y, cw - 0.4, h, [
                [(label, {"bold": True, "size": 12, "color": NAVY})],
                [("before  ", {"color": ACCENT2, "bold": True, "size": 11})] + ra,
                [("after  ", {"color": ACCENT, "bold": True, "size": 11})] + rb], size=12, space_after=1, count=False)
            y += h
        if y > TOP + 4.05:
            warn(f"cleaning examples for {task} need {y - TOP:.2f} in, card is 4.05 in")
    ds = D["data_summary"]
    if ds is not None:
        ds = ds.set_index("task")
        head = [""] + [short(V["names"][t])[0] for t in V["tasks"]]
        dup = ["Exact duplicates removed"] + [f"{int(ds.loc[t, 'duplicate_rows_removed']):,}" for t in V["tasks"]]
        con = ["Conflicting-label texts removed"] + [
            f"{int(ds.loc[t, 'conflicting_texts']):,}" + (f" ({int(ds.loc[t, 'conflicting_rows_removed'])} rows)"
                                                         if int(ds.loc[t, 'conflicting_rows_removed']) else "")
            for t in V["tasks"]]
        add_table(s, MX, 5.68, [3.1, 1.45, 1.1, 1.45, 1.1], [head, dup, con], row_h=0.37, size=13, header_size=13,
                  name="dedupe")
    else:
        missing("dedupe counts (01b_data_summary.csv)")
    sp = V["split"]
    add_box(s, MX + 8.55, 5.68, CW - 8.55, 1.11, fill=TINT, line=None, radius=0.08, margin=0.18, align="l", count=True,
            paras=[[("Checks asserted", {"bold": True, "color": ACCENT})],
                   [(f"exact balance {sp['train_per_class']} / {sp['val_per_class']} / {sp['test_per_class']} per class; "
                     "disjoint splits; fitting on train only", {"size": 13})]], size=14)
    notes(s, "Cleaning targets artifacts a classifier could exploit instead of content: broken HTML, news-agency prefixes "
             "and ticker tags in AG News; email headers, addresses, company names and years in Enron-Spam. The 'after' "
             "lines on the slide are produced by the project's own cleaning functions. Then exact duplicates and texts "
             "with conflicting labels are removed, and each class is shuffled once and sliced, so splits are disjoint "
             "and balanced by construction. Likely question: is provenance fully removed? No: personal names and "
             "places remain in Enron-Spam, a documented limitation.")


def s_classical(prs, V, D, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    k = V["k"]
    chrome(s, num, "3 · Data", f"Classical reference on the VQC features (k = {k})")
    h = D["headroom"]
    cfg = D["cfg"]
    rows = [["Task", "Logistic regression\nCV accuracy ± SD", "RBF-SVM\nCV accuracy ± SD", "Gap",
             "PCA variance\nretained", f"Headroom gate\nSVM ≥ {V['gate']:.2f}"]]
    if h is None:
        rows.append([missing("headroom table")] + [""] * 5)
    else:
        sub = h[(h.k == k) & (h.variant == V["primary"])]
        for t in V["tasks"]:
            lr = sub[(sub.task == t) & (sub.model == "logreg")]
            sv = sub[(sub.task == t) & (sub.model == "rbf_svm")]
            if lr.empty or sv.empty:
                rows.append([two_line_name(V["names"][t]), missing(f"headroom {t}"), "", "", "", ""])
                continue
            lr, sv = lr.iloc[0], sv.iloc[0]
            best_svm = sv.cv_mean >= lr.cv_mean
            hl = {"fill": TINT, "bold": True}
            c_lr = {"text": f"{lr.cv_mean:.4f} ± {lr.cv_sd:.4f}", **({} if best_svm else hl)}
            c_sv = {"text": f"{sv.cv_mean:.4f} ± {sv.cv_sd:.4f}", **(hl if best_svm else {})}
            gate = sv.cv_mean >= V["gate"]
            c_gate = ({"text": "pass", "color": NAVY} if gate else
                      {"text": f"below {V['gate']:.2f} ({sv.cv_mean:.4f})", "color": ACCENT2, "bold": True, "fill": TINT2})
            rows.append([two_line_name(V["names"][t]), c_lr, c_sv, sgn(sv.cv_mean - lr.cv_mean),
                         f"{sv.variance_retained:.1%}", c_gate])
    add_table(s, MX, TOP + 0.05, [3.2, 2.15, 2.15, 1.05, 1.35, 2.23], rows, row_h=0.68, size=14, header_size=13,
              name="classical")
    nl = cfg["nonlinearity"]
    fmt = lambda xs: "{" + ", ".join(f"{v:g}" for v in xs) + "}"  # noqa: E731
    folds = cfg["headroom"]["cv_folds"]
    add_text(s, MX, 5.1, CW, 1.7, [
        [("Grids  ", {"bold": True, "color": ACCENT}), ("LR: C ∈ " + fmt(nl["lr_C"]), {}),
         ("   ·   RBF-SVM: C ∈ " + fmt(nl["svm_C"]) + ",  γ ∈ " + fmt(nl["svm_gamma"]), {})],
        [("Protocol  ", {"bold": True, "color": ACCENT}),
         (f"nested CV on the training split ({folds} outer × {folds} inner folds)", {})],
        [("Shaded: better model per task.", {"size": 13, "color": MUTED})]], size=15, space_after=8)
    notes(s, f"This is the classical reference on exactly the {k} features the circuit receives. Three tasks are far "
             f"above the {V['gate']:.2f} headroom threshold; LIAR's tuned RBF-SVM stays below it and LIAR is kept as a "
             "documented deviation, flagged everywhere. The gap column is the nonlinearity predictor used later. Likely "
             "question: is the SVM well tuned? For AG News and Enron-Spam the chosen gamma often sits at the top of the "
             "grid, so their SVM accuracy and gap may be slightly underestimated.")


def s_circuit(prs, V, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    k, L = V["k"], V["L"]
    chrome(s, num, "4 · Simulation & code", "The variational circuit")
    circ = figs.get("circuit")
    cw_in = 8.6
    if circ:
        p, natural_w = circ
        add_picture(s, p, MX, TOP - 0.05, w=cw_in, label="Qiskit circuit drawing")
    else:
        add_picture(s, None, MX, TOP, w=cw_in, h=3.3, label="Qiskit circuit drawing")
    add_text(s, MX, 4.62, cw_in, 0.35, [[(f"{CIRCUIT_DRAW_TOPOLOGY}, k = {k}: encoding + layer 1 of {L} "
                                          "(Qiskit drawer); layer 2 repeats it with new θ, φ", {})]],
             size=13, color=MUTED, count=True)
    add_picture(s, figs.get("entanglers"), MX, 5.0, w=cw_in, label="entangler schematics")
    # parameter counts
    x = MX + cw_in + 0.35
    w = SW - MX - x
    n_tot = sorted(set(V["n_total"].values()))
    tot = str(n_tot[0]) if len(n_tot) == 1 else missing("parameter total")
    add_box(s, x, TOP, w, 5.3, fill=CARD, line=GRID, radius=0.05)
    add_text(s, x + 0.25, TOP + 0.15, w - 0.5, 0.4, [[("Trainable parameters", {"bold": True})]], size=16, count=False)
    stats = [(str(V["n_q"]), f"quantum: 2·n·L = 2·{k}·{L}"), (str(V["n_c"]), f"classical: n + 1 = {k} + 1"),
             (tot, "total, identical for all four topologies")]
    y = TOP + 0.7
    for big, lab in stats:
        add_text(s, x + 0.25, y, w - 0.5, 0.75, [[(big, {"size": 40, "bold": True, "color": ACCENT})]], count=False)
        add_text(s, x + 0.25, y + 0.72, w - 0.5, 0.5, [lab], size=14, color=MUTED, count=True)
        y += 1.45
    notes(s, f"Each of the {k} features is loaded by one RY rotation. A layer applies trainable RY and RZ rotations on "
             f"every qubit, then the CNOT entangler; the layer is applied {L} times and every qubit's Z expectation is "
             "read out. The four topologies differ only in which CNOTs are applied, so the parameter count is the same "
             "for all. Likely question: why not Qiskit's built-in ansatz? Its circular mode and layer layout differ from "
             "the specification, so the circuit is built gate by gate.")


def s_code(prs, V, D, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "4 · Simulation & code", "Code structure and training setup")
    mods = [("sources · cleaning · data", "load, clean, deduplicate, balanced splits"),
            ("embed", "frozen sentence embeddings, cached"),
            ("compress", "scaler → PCA → [0, π], fitted on train"),
            ("headroom · complexity · predict", "classical baselines, measures, locked prediction"),
            ("circuits · simulator · capability", "Qiskit circuits, torch statevector, Meyer–Wallach"),
            ("train · analyze", "training loop, required capability, ordering tests")]
    bw, bh, gap = 6.7, 0.62, 0.17
    y = TOP
    for i, (m, d) in enumerate(mods):
        add_box(s, MX, y, bw, bh, fill=CARD, line=GRID, align="l", margin=0.18,
                paras=[[(m + ".py", {"bold": True, "color": ACCENT})], [(d, {"size": 13, "color": NAVY})]], size=14)
        if i < len(mods) - 1:
            add_arrow(s, MX + bw - 0.5, y + bh + 0.01, MX + bw - 0.5, y + bh + gap - 0.01, width=1.5)
        y += bh + gap
    tr = V["train"]
    cfg = D["cfg"]
    rows = [["Training (all runs)", ""],
            ["Optimizer, learning rate", f"{V['opt_name']}, {tr['lr']}"],
            ["Batch size", str(tr["batch_size"])],
            ["Max epochs, early stopping", f"{tr['max_epochs']}; patience {tr['patience']} (val. loss)"],
            ["Loss", V["loss_name"]],
            ["Initialization (θ, φ)", f"N(0, {cfg['circuit']['init_std']}²)"],
            ["Seeds", ", ".join(str(v) for v in tr["seeds"])]]
    x = MX + bw + 0.4
    add_table(s, x, TOP, [2.5, SW - MX - x - 2.5], rows, row_h=0.4, size=13, header_size=14,
              aligns=["l", "l"], name="hyperparameters")
    add_box(s, x, 4.5, SW - MX - x, 1.0, fill=CARD, line=GRID, align="l", margin=0.18, count=True, paras=[
        [("Meyer–Wallach Q  ", {"bold": True, "color": ACCENT}),
         (f"mean over {V['cap_n']} random parameter sets, θ ~ U[0, 2π), ansatz only, Qiskit Statevector", {"size": 13})]],
        size=14)
    eq = V["equiv_max"]
    eq_txt = f"{eq:.1e}" if eq is not None else missing("equivalence max difference")
    add_box(s, MX, 6.2, CW, 0.66, fill=TINT, line=None, radius=0.12, align="l", margin=0.2, count=True, paras=[
        [("Training executes the circuit gates in PyTorch (differentiable statevector simulation); circuits are "
          f"defined in Qiskit and verified against Qiskit Statevector (max |Δ⟨Z⟩| = {eq_txt}).", {})]], size=14)
    notes(s, "The code mirrors the pipeline, with every decision in one config file and resumable long jobs. Training "
             "runs the circuit gates in PyTorch so gradients come from automatic differentiation; the same circuits are "
             "defined in Qiskit, and the PyTorch results are checked against Qiskit's exact statevector before every "
             f"training launch. Hyperparameters are identical for every task and topology; the learning rate {tr['lr']} "
             "was fixed, not tuned. Likely question: how do you know the simulator is right? It agrees with Qiskit to "
             f"{eq_txt} on random inputs for all four topologies.")


def s_prediction(prs, V, D, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "5 · Results & analysis", "Locked prediction: nonlinearity ordering")
    pred = D["pred"]
    if pred is None:
        add_text(s, MX, TOP, CW, 1, [missing("locked prediction file")], size=18, color=ACCENT2)
        return
    main = pred["orderings"][pred["main_ordering"]]
    per = main["per_task"]
    ctrl = pred["measures_with_subsample_intervals"][pred["primary_variant"]]
    order = sorted(per, key=lambda t: per[t]["combined_score"])
    rows = [["Task", "gap (rank)", "L3 (rank)", "N4 (rank)", "Combined\nscore", "L2\ncontrol", "N3\ncontrol"]]
    for t in order:
        p = per[t]
        rows.append([two_line_name(V["names"][t]),
                     f"{sgn(p['gap_abs'])} ({p['rank_gap_abs']:g})", f"{p['L3']:.3f} ({p['rank_L3']:g})",
                     f"{p['N4']:.3f} ({p['rank_N4']:g})", {"text": f"{p['combined_score']:.2f}", "bold": True, "fill": TINT},
                     {"text": f"{ctrl[t]['L2']['full']:.3f}", "color": MUTED},
                     {"text": f"{ctrl[t]['N3']['full']:.3f}", "color": MUTED}])
    add_table(s, MX, TOP + 0.05, [2.3, 1.3, 1.05, 1.05, 1.1, 0.8, 0.8], rows, row_h=0.66, size=14, header_size=13,
              name="measures", header_h=0.55)

    def otext(o):
        return " < ".join(" = ".join(short(V["names"][t])[0] for t in g) for g in o["ordering_least_to_most_nonlinear"])

    ords = pred["orderings"]
    all_tasks = set(V["tasks"])
    labels = []
    for key, o in ords.items():
        left_out = sorted(all_tasks - set(o["tasks"]))
        scope = "all tasks" if not left_out else "without " + ", ".join(short(V["names"][t])[0] for t in left_out)
        kind = "combined" if o["predicted_score_name"] == "combined_score" else "gap only"
        labels.append((0 if o["role"] == "main" else 1, kind, scope, o))
    labels.sort(key=lambda r: (r[0], r[1] != "combined", r[2] != "all tasks"))
    x2 = MX + 8.65
    y = TOP + 0.05
    add_text(s, x2, y, SW - MX - x2, 0.3, [[("Orderings (least → most)", {"bold": True})]], size=14, count=False)
    lines = []
    for role, kind, scope, o in labels:
        tag = "MAIN · " if role == 0 else ""
        lines.append({"runs": [(f"{tag}{kind}, {scope}", {"bold": True, "size": 13, "color": ACCENT if role == 0 else MUTED})],
                      "space_after": 0})
        lines.append({"runs": [(otext(o), {"size": 13})], "space_after": 9})
    add_text(s, x2, y + 0.4, SW - MX - x2, 3.2, lines, size=13, count=False)
    lock = V["lock"]
    date = lock["date"][:16].replace("T", " ") if lock.get("date") else missing("lock date")
    stab = main.get("subsample_stability") or {}
    rob = (main.get("robustness_variants") or {})
    rob_tau = ", ".join(f"τ = {v['kendall_tau_vs_main']:.2f}" for v in rob.values()) or missing("robustness tau")
    other = main.get("other_k") or {}
    other_txt = "; ".join(f"k = {kk}: τ = {v['kendall_tau_vs_main']:.2f}" for kk, v in other.items()) or missing("other-k tau")
    gap_o = next((o for r, kind, scope, o in labels if kind == "gap only" and scope == "all tasks"), None)
    gap_stab = ""
    if gap_o:
        gk = "; ".join(f"k = {kk}: τ = {v['kendall_tau_vs_main']:.2f}" for kk, v in (gap_o.get("other_k") or {}).items())
        gr = ", ".join(f"{v['kendall_tau_vs_main']:.2f}" for v in (gap_o.get("robustness_variants") or {}).values())
        gap_stab = f"second pipeline τ = {gr}; {gk}."
    add_text(s, MX, 4.95, CW, 1.9, [
        [("Locked  ", {"bold": True, "color": ACCENT}),
         (f"{date} UTC · git tag '{lock['tag']}'" + (f" (commit {lock['commit']})" if lock.get("commit") else "")
          + " · before any VQC run", {})],
        [("Stability, main  ", {"bold": True, "color": ACCENT}),
         (f"{stab.get('same_ordering', '?')}/{stab.get('n', '?')} subsamples same ordering; second pipeline "
          f"(no angle scaling) {rob_tau}; {other_txt}.", {})],
        [("Stability, gap only  ", {"bold": True, "color": MUTED}), (gap_stab or missing("gap-only stability"), {"color": MUTED})],
        [("Rank 1 = least nonlinear. L3 and N4 rank the tasks like their difficulty controls L2 and N3.",
          {"size": 13, "color": MUTED})]], size=14, space_after=7)
    V["stab_line"] = (stab, rob_tau, other_txt)
    notes(s, "These are the locked values. The combined score averages the ranks of the gap, L3 and N4 and predicts "
             f"{short(V['names'][order[0]])[0]} least and {short(V['names'][order[-1]])[0]} most nonlinear. L3 and N4 "
             "order the tasks exactly like the difficulty controls L2 and N3, so before any quantum result the gap-only "
             "ordering was also locked as a secondary prediction. Likely question: is the ordering stable? The combined "
             "ordering is identical on every subsample, at the second k and without angle scaling; the gap-only "
             "ordering is less stable.")


def s_capability(prs, V, D, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    k, L = V["k"], V["L"]
    chrome(s, num, "5 · Results & analysis", "Entangling capability per topology")
    add_picture(s, figs.get("capability"), MX, TOP - 0.05, w=7.3, label="capability bar chart")
    cap = D["capability"]
    x = MX + 7.6
    w = SW - MX - x
    if cap is not None:
        c = cap.set_index("topology")
        by_cnot = c.sort_values("cnots_per_layer")
        monotone = bool(np.all(np.diff(by_cnot["capability"].to_numpy()) >= 0))
        hi, lo_ent = c["capability"].idxmax(), c[c.index != "none"]["capability"].idxmin()
        most = c["cnots_per_layer"].idxmax()
        if most == lo_ent:
            cnot_txt = (f"not monotone: {most} has the most CNOTs ({int(c.loc[most, 'cnots_per_layer'])}/layer) but "
                        f"the lowest capability of the entangling topologies ({c.loc[most, 'capability']:.3f})")
        else:
            cnot_txt = "not monotone in the number of CNOTs"
        lines = [
            [("Setup  ", {"bold": True, "color": ACCENT}),
             (f"k = {k}, L = {L}, ansatz only, {int(c['n_samples'].iloc[0])} random parameter sets; error bars = SD", {})],
            [("Highest  ", {"bold": True, "color": ACCENT}),
             (f"{hi} ({c.loc[hi, 'capability']:.3f}, {int(c.loc[hi, 'cnots_per_layer'])} CNOTs/layer)", {})],
            [("CNOT count  ", {"bold": True, "color": ACCENT}),
             ("capability rises with CNOT count" if monotone else cnot_txt, {})],
            [("none  ", {"bold": True, "color": ACCENT}), (f"exactly {c.loc['none', 'capability']:.0f}: product state", {})]]
        add_text(s, x, TOP + 0.3, w, 4.8, lines, size=16, space_after=14)
    else:
        add_text(s, x, TOP, w, 1, [missing("capability table")], size=16)
    notes(s, "Capability was computed in Qiskit on the ansatz alone, over random parameter sets. 'none' is exactly zero, "
             "as it must be for a circuit without CNOTs. Circular is highest, and full, with the most CNOTs, is the lowest "
             "of the three entangling topologies, so the ladder is not ordered by gate count; the analysis uses these "
             "measured values. Likely question: why is full lower? That was not analysed here; only the measured "
             "values enter the analysis.")


def s_accuracy(prs, V, D, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "5 · Results & analysis", "VQC test accuracy: full run")
    add_picture(s, figs.get("accuracy"), MX, TOP - 0.1, w=6.1, label="accuracy dot plot")
    tt = D["task_topology"]
    x = MX + 6.3
    if tt is None:
        add_text(s, x, TOP, 5, 1, [missing("07 task x topology table")], size=16)
        return
    rows = [["Task"] + V["topologies"]]
    flagged = []
    for t in V["tasks"]:
        sub = tt[tt.task == t].set_index("topology").reindex(V["topologies"])
        best = sub["test_acc_mean"].idxmax()
        if (sub["test_acc_mean"] < V["no_signal"]).all():
            flagged.append(t)
        row = [[[(short(V["names"][t])[0], {"bold": True})]]]
        for topo in V["topologies"]:
            m, sd = sub.loc[topo, "test_acc_mean"], sub.loc[topo, "test_acc_sd"]
            cell = {"paras": [[(f"{m:.4f}", {"bold": topo == best})], [(f"± {sd:.4f}", {"size": 11, "color": MUTED})]]}
            if topo == best:
                cell["fill"] = TINT
            row.append(cell)
        rows.append(row)
    add_table(s, x, TOP + 0.05, [1.4] + [1.08] * 4, rows, row_h=0.62, size=13, header_size=13, name="accuracy")
    tr, sp = V["train"], V["split"]
    paired = V["paired"]
    n_cmp = len(paired)
    excl = [(t, tp, d) for (t, tp), (d, lo, hi) in paired.items() if lo > 0 or hi < 0]
    max_abs = max((abs(v[0]) for v in paired.values()), default=None)
    flag_txt = ("flagged 'no signal': " + ", ".join(short(V["names"][t])[0] for t in flagged)) if flagged else \
        f"no task flagged 'no signal' (every task has a circuit ≥ {V['no_signal']:.2f})"
    diff_txt = (f"Differences to none ≤ {max_abs * 100:.1f} pts; 95% seed-bootstrap interval excludes 0 in "
                f"{len(excl)}/{n_cmp} comparisons ({sum(d > 0 for _, _, d in excl)} gains, "
                f"{sum(d < 0 for _, _, d in excl)} loss{'es' if sum(d < 0 for _, _, d in excl) != 1 else ''}).") \
        if n_cmp else missing("paired differences (07 log)")
    add_text(s, x, 4.75, SW - MX - x, 1.25, [
        [("Shaded: best topology per task; ", {"color": MUTED, "size": 13}), (flag_txt + ".", {"size": 13, "color": MUTED})],
        [(diff_txt, {"size": 14})]], size=14, space_after=6)
    cond = (f"n = {V['n_seeds']} seeds ({V['seeds'][0]}–{V['seeds'][-1]}) · k = {V['k']}, L = {V['L']} · "
            f"{V['opt_name']}, lr {tr['lr']}, batch {tr['batch_size']} · ≤ {tr['max_epochs']} epochs, early stopping "
            f"(patience {tr['patience']}) · {sp['train_per_class']}/{sp['val_per_class']}/{sp['test_per_class']} per class")
    add_text(s, MX, 6.35, CW, 0.55, [[("Conditions  ", {"bold": True, "color": ACCENT}), (cond, {})]], size=13)
    V["acc_summary"] = {"max_abs": max_abs, "excl": excl, "n_cmp": n_cmp, "flagged": flagged}
    notes(s, "Accuracy levels differ strongly between tasks, but within a task the four circuits lie within about one "
             f"percentage point. LIAR stays above the {V['no_signal']:.2f} no-signal threshold but close to chance. "
             f"Only {len(excl)} of {n_cmp} paired differences against 'none' have seed-bootstrap intervals that exclude "
             "zero, and all are below one point. Likely question: is the test set large enough to resolve such "
             "differences? That is a fair concern; a paired test on the test predictions is a possible next check.")


def s_required(prs, V, D, figs, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "5 · Results & analysis", "Required capability vs predicted ordering")
    add_picture(s, figs.get("required"), MX, TOP - 0.05, w=5.95, label="required capability vs prediction")
    ot, pred = D["ordering_tests"], D["pred"]
    x = MX + 6.15
    if ot is not None and ot.empty:
        ot = None
    w = SW - MX - x
    if ot is None or pred is None:
        add_text(s, x, TOP, w, 1, [missing("ordering tests or prediction file")], size=16)
        return
    ords = pred["orderings"]
    rows = [["Locked ordering", "n", "Kendall\nτ", "Exact", "Consistent", "Bootstrap\nexact / cons.", "Chance\nexact"]]
    info = {}
    for _, r in ot.iterrows():
        o = ords[r.ordering]
        left_out = sorted(set(V["tasks"]) - set(o["tasks"]))
        scope = "all" if not left_out else "w/o " + ", ".join(short(V["names"][t])[0] for t in left_out)
        kind = "combined" if o["predicted_score_name"] == "combined_score" else "gap only"
        n = int(r.n_tasks)
        chance = f"1/{math.factorial(n)}"
        info[r.ordering] = dict(kind=kind, scope=scope, n=n, tau=r.kendall, exact=bool(r.exact_match),
                                cons=bool(r.consistent), bex=r.boot_exact, bco=r.boot_consistent, chance=chance,
                                role=o["role"])
        label = [[(("MAIN · " if o["role"] == "main" else "") + kind, {"bold": True,
                   "color": ACCENT if o["role"] == "main" else NAVY})], [(scope, {"size": 11, "color": MUTED})]]
        yes = lambda b: {"text": "yes" if b else "no", "bold": b, "fill": TINT if b else None}  # noqa: E731
        rows.append([label, str(n), sgn(r.kendall, "+.2f"), yes(bool(r.exact_match)), yes(bool(r.consistent)),
                     f"{r.boot_exact:.2f} / {r.boot_consistent:.2f}", chance])
    order_rows = sorted(rows[1:], key=lambda rr: (0 if "MAIN" in rr[0][0][0][0] else 1))
    add_table(s, x, TOP + 0.05, [1.55, 0.35, 0.72, 0.62, 0.97, 1.03, 0.73], [rows[0]] + order_rows, row_h=0.6, size=12,
              header_size=11, name="ordering tests", header_h=0.55)
    main = next(v for v in info.values() if v["role"] == "main")
    gap_all = next((v for v in info.values() if v["kind"] == "gap only" and v["scope"] == "all"), None)
    gap_sub = next((v for v in info.values() if v["kind"] == "gap only" and v["scope"] != "all"), None)
    if main["exact"] and main["cons"]:
        verdict = (f"The pre-specified ordering matches exactly (τ = {sgn(main['tau'], '+.2f')}; chance {main['chance']}). "
                   "With so few tasks this is indicative support for H1, not proof.")
    else:
        verdict = (f"H1 not supported by the pre-specified (main) ordering: τ = {sgn(main['tau'], '+.2f')}, "
                   f"{'consistent' if main['cons'] else 'not consistent'}; consistent in {main['bco']:.0%} of seed "
                   "resamples.")
    gap_txt = ""
    if gap_all and gap_sub:
        gap_txt = (f" The secondary gap-only ordering agrees: consistent on {gap_all['n']} tasks (τ = {sgn(gap_all['tau'], '+.2f')}), "
                   f"{'exact' if gap_sub['exact'] else 'not exact'} on {gap_sub['n']} (chance {gap_sub['chance']}; "
                   f"exact in {gap_sub['bex']:.0%} of resamples). Indicative only."
                   if gap_all["cons"] else
                   f" The secondary gap-only ordering is not consistent either (τ = {sgn(gap_all['tau'], '+.2f')}).")
    add_box(s, x, 4.6, w, 2.15, fill=TINT, line=None, radius=0.06, margin=0.2, align="l", anchor="t", count=True,
            paras=[[(verdict, {"bold": True})], [(gap_txt.strip(), {"size": 14})]], size=14)
    req = D["required"]
    if req is not None:
        rq = req.set_index("task")
        items = [f"{short(V['names'][t])[0]} {rq.loc[t, 'required']:.3f} ({rq.loc[t, 'required_topology']})"
                 for t in V["tasks"]]
        half = (len(items) + 1) // 2
        add_text(s, MX, 5.75, 5.95, 1.0, [[("Measured required capability", {"bold": True, "color": ACCENT})],
                                          " · ".join(items[:half]), " · ".join(items[half:])],
                 size=13, count=True, space_after=2)
    V["verdict"] = (main, gap_all, gap_sub)
    notes(s, f"Measured required capability is plotted against the two locked scores. The pre-specified combined ordering "
             f"is not supported (Kendall {sgn(main['tau'], '+.2f')}). The secondary gap-only ordering agrees with the measured "
             f"ordering, but with {gap_sub['n'] if gap_sub else 3} tasks a random ordering matches "
             f"{gap_sub['chance'] if gap_sub else '1/6'} of the time and the exact match holds in "
             f"{gap_sub['bex']:.0%} of seed resamples, so this is indicative, not confirmation of H1. Likely question: "
             "how fragile is required capability? It rests on seed SDs of a few tenths of a point, so small changes "
             "can move a task.")


def s_discussion(prs, V, D, num):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    chrome(s, num, "6 · Discussion & next steps", "Discussion, limitations and next steps")
    pred = D["pred"]
    main, gap_all, gap_sub = V.get("verdict", (None, None, None))
    left = []

    def b(lead, rest):
        left.append({"runs": [(lead, {"bold": True}), (rest, {})], "bullet": True, "space_after": 9})

    if main:
        b("H1: ", f"main prediction not supported (τ = {sgn(main['tau'], '+.2f')}); gap-only "
          + (f"consistent (τ = {sgn(gap_all['tau'], '+.2f')}), exact on {gap_sub['n']} tasks" if gap_all and gap_all["cons"]
             else "not consistent"))
    # nonlinearity gaps: size and between-task differences vs fold SD, from the locked file
    if pred:
        per = pred["orderings"][pred["main_ordering"]]["per_task"]
        mi = pred["measures_with_subsample_intervals"][pred["primary_variant"]]
        gaps = sorted(per[t]["gap_abs"] for t in per)
        d = np.diff(gaps)
        sds = [mi[t]["gap_fold_sd"]["full"] for t in per]
        b("Near-linear tasks: ", f"gaps {sgn(min(gaps) * 100, '+.1f')} to {sgn(max(gaps) * 100, '+.1f')} pts; "
          f"neighbours differ {d.min() * 100:.1f}–{d.max() * 100:.1f} pts, fold SD {min(sds) * 100:.1f}–{max(sds) * 100:.1f} pts")
        try:
            from scipy.stats import kendalltau
            t3 = kendalltau([mi[t]["L3"]["full"] for t in per], [mi[t]["L2"]["full"] for t in per])[0]
            t4 = kendalltau([mi[t]["N4"]["full"] for t in per], [mi[t]["N3"]["full"] for t in per])[0]
            b("L3, N4 track difficulty: ", f"τ = {t3:.2f} vs L2, {t4:.2f} vs N3; hence gap-only locked as secondary")
        except Exception as exc:
            warn(f"L3/L2 tau failed: {exc}")
    if V.get("acc_summary") and V["acc_summary"]["max_abs"] is not None:
        b(f"{len(V['tasks'])} tasks: ", f"low power; effects ≤ {V['acc_summary']['max_abs'] * 100:.1f} pts")
    b("Gap interval: ", f"{V['cv_folds']} outer folds; gap held fixed in the stability check")
    h = D["headroom"]
    if h is not None:
        sub = h[(h.k == V["k"]) & (h.variant == V["primary"]) & (h.model == "rbf_svm")]
        edge = []
        for _, r in sub.iterrows():
            g = json.loads(r.grid_edge_counts).get("gamma", {})
            if g.get("max"):
                edge.append(f"{short(V['names'][r.task])[0]} {g['max']}/{g['folds']}")
        if edge:
            b("Grid edge: ", "SVM γ at its maximum in " + ", ".join(edge) + " folds")
    b("Simulation only: ", "no hardware noise")
    add_box(s, MX, TOP, 6.85, 5.35, fill=CARD, line=GRID, radius=0.04)
    add_text(s, MX + 0.25, TOP + 0.15, 6.4, 0.4, [[("Discussion and limitations", {"bold": True})]], size=17, count=False)
    add_text(s, MX + 0.25, TOP + 0.65, 6.4, 4.6, left, size=15, count=True)
    x = MX + 7.15
    w = SW - MX - x
    add_box(s, x, TOP, w, 5.35, fill=CARD, line=GRID, radius=0.04)
    add_text(s, x + 0.25, TOP + 0.15, w - 0.5, 0.4, [[("Improvements and next steps", {"bold": True})]], size=17, count=False)
    other_k = [kk for kk in D["cfg"]["nonlinearity"]["stability_ks"] if int(kk) != V["k"]]
    steps = [(f"VQC ladder at a second k ({', '.join(f'k = {kk}' for kk in other_k)})", PLACEHOLDERS["date"]),
             ("Re-verify trained circuits in Qiskit", PLACEHOLDERS["date"]),
             ("Add a more curved task, chosen before VQC results", PLACEHOLDERS["date"]),
             ("Noise simulation", PLACEHOLDERS["date"]),
             ("Contrast-pair (compositionality) analysis", PLACEHOLDERS["date"]),
             ("Written report", PLACEHOLDERS["date"])]
    y = TOP + 0.75
    for txt, date in steps:
        add_text(s, x + 0.25, y, w - 1.4, 0.62, [{"runs": [(txt, {})], "bullet": True}], size=15, count=True)
        add_text(s, x + w - 1.15, y, 0.9, 0.3, [date], size=13, color=ACCENT, bold=True, align="r", count=False)
        y += 0.74
    notes(s, "To summarize: the pre-registered prediction did not hold; the simplest predictor, the classical gap, ordered "
             "the tasks like the measurement, but the effects are tiny and the evidence is weak. The main limitations "
             "are the small number of tasks, small nonlinearity differences, and a noise-free simulation. The next steps "
             "test the gap result at a second k and on a new, more curved task chosen in advance. Likely question: what "
             "would convince you? A new task, chosen and predicted before training, whose gap ordering again matches.")


# =============================================================================================
# Main
# =============================================================================================

def build_figures(V, D) -> dict:
    from qnlp_c1.circuits import build_circuit, edge_list
    fd = ROOT / FIG_DIR
    figs: dict = {}
    k, L, topo = V["k"], V["L"], V["topologies"]

    def attempt(key, fn):
        try:
            figs[key] = fn()
            print(f"  figure {key}: ok")
        except Exception as exc:
            warn(f"figure '{key}' failed: {exc}")
            traceback.print_exc()

    attempt("motif", lambda: fig_title_motif(fd / "00_title_motif.png", k, edge_list))
    attempt("cnot", lambda: fig_cnot_cost(fd / "02_cnot_cost.png", k, L, topo, edge_list))
    attempt("circuit", lambda: fig_circuit(fd / "10_circuit_qiskit.png", k, CIRCUIT_DRAW_TOPOLOGY, build_circuit, edge_list))
    attempt("entanglers", lambda: fig_entanglers(fd / "10_entanglers.png", k, topo, edge_list))
    if D["capability"] is not None:
        attempt("capability", lambda: fig_capability(fd / "13_capability.png", D["capability"], topo))
    if D["task_topology"] is not None:
        attempt("accuracy", lambda: fig_accuracy(fd / "14_accuracy.png", D["task_topology"], V["tasks"], topo, V["names"],
                                                 V["chance"], V["no_signal"]))
    if D["required"] is not None and D["pred"] is not None:
        rq = D["required"].set_index("task")
        main = D["pred"]["orderings"][D["pred"]["main_ordering"]]
        gap = {t: main["per_task"][t]["gap_abs"] for t in V["tasks"]}
        comb = {t: main["predicted_score"][t] for t in V["tasks"]}
        attempt("required", lambda: fig_required_vs_pred(fd / "15_required_vs_predicted.png", V["tasks"], V["names"],
                                                         rq["required"].to_dict(), rq["required_topology"].to_dict(),
                                                         comb, gap, V["cap"]))
    eqs = {
        "gap": r"$\mathrm{gap} = \mathrm{Acc}_{\mathrm{CV}}(\mathrm{RBF\ SVM}) - \mathrm{Acc}_{\mathrm{CV}}(\mathrm{LR})$",
        "lorena": r"$L3,\ N4 = \frac{1}{l}\sum_{i=1}^{l}\ \mathrm{I}\left[\,h(x_i^{\prime}) \neq y_i^{\prime}\,\right]$",
        "combined": r"$s(t) = \frac{1}{3}\left[\,r_{\mathrm{gap}}(t) + r_{L3}(t) + r_{N4}(t)\,\right]$",
        "mw": r"$Q(\psi) = 2\left(1 - \frac{1}{n}\sum_{k=1}^{n}\mathrm{Tr}\,\rho_k^{2}\right)$",
        "cap": r"$C(\tau) = \frac{1}{N}\sum_{j=1}^{N} Q\left(\psi_\tau(\theta_j)\right),\ \ \theta_j \sim U[0, 2\pi)$",
        "req": r"$C_{\mathrm{req}} = \min\ \{\, C(\tau)\ :\ \bar{a}_\tau \geq \bar{a}_{\mathrm{best}} - s_{\mathrm{best}} \,\}$",
    }
    figs["eqs"] = {}
    for key, tex in eqs.items():
        try:
            figs["eqs"][key] = eq_png(tex, fd / f"05_eq_{key}.png", fontsize=21)
        except Exception as exc:
            warn(f"equation {key} failed: {exc}")
    return figs


def main() -> int:
    D = load_inputs()
    mpl_setup()
    V = derive(D)
    V["lock"] = git_lock_info(D["pred"])
    lo, hi = D["cfg"]["compression"]["scale_to"]
    V["scale"] = ("0" if lo == 0 else f"{lo:g}", "π" if abs(hi - math.pi) < 1e-9 else f"{hi:g}")
    # embedding width from the cached embedding file's shape (memory-mapped: only the header is read)
    emb_dir = ROOT / D["cfg"]["paths"]["embeddings"] / D["cfg"]["embedder"]["name"].replace("/", "__")
    emb_files = sorted(emb_dir.glob("*_pool.npy"))
    try:
        V["emb_dim"] = int(np.load(emb_files[0], mmap_mode="r").shape[1])
    except Exception as exc:
        V["emb_dim"] = missing(f"embedding dimension ({emb_dir}: {exc})")
    n_classes = {len(D["cfg"]["datasets"][t]["class_names"]) for t in V["tasks"]}
    V["chance"] = 1 / n_classes.pop() if len(n_classes) == 1 else None
    print("Figures:")
    figs = build_figures(V, D)

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
    builders = [
        lambda n: s_problem(prs, V, figs, n), lambda n: s_objective(prs, V, figs, n),
        lambda n: s_workflow(prs, V, figs, n), lambda n: s_theory(prs, V, figs, n),
        lambda n: s_choices(prs, V, figs, n), lambda n: s_tasks(prs, V, D, n),
        lambda n: s_cleaning(prs, V, D, n), lambda n: s_classical(prs, V, D, n),
        lambda n: s_circuit(prs, V, figs, n), lambda n: s_code(prs, V, D, n),
        lambda n: s_prediction(prs, V, D, n), lambda n: s_capability(prs, V, D, figs, n),
        lambda n: s_accuracy(prs, V, D, figs, n), lambda n: s_required(prs, V, D, figs, n),
        lambda n: s_discussion(prs, V, D, n),
    ]
    s_title(prs, V, figs)
    for i, fn in enumerate(builders, start=2):
        try:
            fn(i)
        except Exception as exc:
            warn(f"slide {i} failed: {exc}")
            traceback.print_exc()
    out = ROOT / OUT_PPTX
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)

    print(f"\nwrote {out.relative_to(ROOT)} ({len(prs.slides)} slides)")
    print("words per slide (body text, excluding tables, figures, diagrams, titles, footers):")
    print("  " + "  ".join(f"{i}:{WORDS.get(i, 0)}" for i in range(1, len(prs.slides) + 1)))
    print("\nresult files used (modified):")
    for key, p in D["paths"].items():
        if p.exists():
            ts = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            print(f"  {ts}  {p.relative_to(ROOT)}")
    print(f"\n{len(WARNINGS)} warning(s)")
    for w in WARNINGS:
        print(f"  - {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
