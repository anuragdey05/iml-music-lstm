import sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION

ROOT = sys.argv[1]; OUT = sys.argv[2]
FIG = ROOT + "/results/figures/"
INK = RGBColor(0x1F, 0x24, 0x33); CORAL = RGBColor(0xC8, 0x55, 0x3D); BLUE = RGBColor(0x3A, 0x6E, 0xA5)
GRAY = RGBColor(0x5B, 0x63, 0x70); TINT = RGBColor(0xF1, 0xF3, 0xF7); WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHTGRAY = RGBColor(0xB8, 0xBD, 0xC6)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation(); prs.slide_width = Inches(10); prs.slide_height = Inches(5.625)
BLANK = prs.slide_layouts[6]

def bg(slide, color):
    f = slide.background.fill; f.solid(); f.fore_color.rgb = color

def text(slide, x, y, w, h, runs, size=15, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"): setattr(tf, m, 0)
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        segs = p if isinstance(p, tuple) else (p,)
        for s in segs:
            if isinstance(s, dict): t, o = s["t"], s
            else: t, o = s, {}
            r = para.add_run(); r.text = t
            r.font.size = Pt(o.get("size", size)); r.font.name = o.get("font", font)
            r.font.bold = o.get("bold", bold); r.font.italic = o.get("italic", italic)
            r.font.color.rgb = o.get("color", color)
        para.space_after = Pt(o.get("after", 6) if segs and isinstance(segs[-1], dict) else 6)
    return tb

def bullets(slide, x, y, w, h, items, size=15, color=INK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"): setattr(tf, m, 0)
    from pptx.oxml.ns import qn
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr(); pPr.set("marL", str(Emu(Inches(0.22)))); pPr.set("indent", str(-Emu(Inches(0.22))))
        bu = pPr.makeelement(qn("a:buChar"), {"char": "•"}); pPr.append(bu)
        p.space_after = Pt(8)
        r = p.add_run(); r.text = it; r.font.size = Pt(size); r.font.name = BODY; r.font.color.rgb = color
    return tb

def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08; s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.fill.background(); s.shadow.inherit = False
    return s

def circle(slide, x, y, d, label, fill=CORAL):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.fill.background(); s.shadow.inherit = False
    tf = s.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label; r.font.size = Pt(13); r.font.bold = True; r.font.name = BODY; r.font.color.rgb = WHITE

def title(slide, t, sub=None):
    text(slide, 0.5, 0.35, 9, 0.6, t, size=28, font=HEAD, bold=True)
    if sub: text(slide, 0.5, 0.95, 9, 0.35, sub, size=14, color=GRAY, italic=True)

def footer(slide, n, speaker):
    text(slide, 0.5, 5.25, 6, 0.25, f"{speaker}", size=10, color=GRAY)
    text(slide, 8.5, 5.25, 1.0, 0.25, str(n), size=10, color=GRAY, align=PP_ALIGN.RIGHT)

def notes(slide, t): slide.notes_slide.notes_text_frame.text = t

def picture(slide, path, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    return slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)

S1, S2, S3 = "[Speaker 1]", "[Speaker 2]", "[Speaker 3]"

# 1 Title
s = prs.slides.add_slide(BLANK); bg(s, INK)
text(s, 0.7, 1.2, 8.6, 1.4, "Next-note prediction and piano music generation with an LSTM", size=34, font=HEAD, bold=True, color=WHITE)
text(s, 0.7, 2.75, 8.6, 0.4, "Can a small sequence model learn to continue real piano performances?", size=16, color=LIGHTGRAY, italic=True)
text(s, 0.7, 3.8, 8.6, 0.35, "[Group member names]", size=16, color=CORAL, bold=True)
text(s, 0.7, 4.2, 8.6, 0.35, "CS-3410 / MAT-3211 Introduction to Machine Learning  ·  Final project, Option 2  ·  December 15, 2026", size=12, color=LIGHTGRAY)
notes(s, "We treated piano music as a sequence of pitch tokens and asked how well an LSTM can predict, and then continue, real performances.")

# 2 Task and RQs
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Task and research questions", "Input: the last L pitches (0 to 127). Output: a probability for each of the 128 possible next pitches.")
rqs = [("RQ1", "Does an LSTM beat simple frequency baselines at predicting the next note?"),
       ("RQ2", "Does more context help? We compare 32 and 128 notes."),
       ("RQ3", "How does decoding change the music: greedy, or sampling at different temperatures?")]
for i, (k, v) in enumerate(rqs):
    x = 0.5 + i * 3.07
    card(s, x, 1.65, 2.86, 3.0)
    circle(s, x + 0.25, 1.9, 0.6, k, fill=[CORAL, BLUE, INK][i])
    text(s, x + 0.25, 2.75, 2.36, 1.8, v, size=15)
footer(s, 2, S1)
notes(s, "Prediction and generation use the same model; generation just feeds each prediction back in as input.")

# 3 Data
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Data: MAESTRO v3.0.0", "Recorded classical piano performances as MIDI (Hawthorne et al., 2019, CC BY-NC-SA 4.0)")
stats = [("150", "train pieces", "758k notes · 22.0 h"), ("25", "validation pieces", "118k notes · 3.7 h"), ("25", "test pieces", "79k notes · 2.1 h")]
for i, (big, lab, sub) in enumerate(stats):
    y = 1.55 + i * 1.18
    card(s, 0.5, y, 3.6, 1.0)
    text(s, 0.75, y + 0.12, 1.2, 0.75, big, size=34, font=HEAD, bold=True, color=[CORAL, BLUE, INK][i], anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.95, y + 0.2, 2.0, 0.35, lab, size=15, bold=True)
    text(s, 1.95, y + 0.55, 2.0, 0.3, sub, size=12, color=GRAY)
bullets(s, 4.6, 1.6, 4.9, 3.4, [
    "Seeded subset of the official splits, so no performance appears in two splits",
    "Notes sorted by onset; chords flattened from low to high; only pitch kept",
    "Windows built inside each piece, never across pieces",
    "About 106,000 training windows (stride 7); validation and test windows do not overlap"], size=15)
footer(s, 3, S1)
notes(s, "Why a subset: we trained on a CPU. Why windows never cross pieces: so nothing from one performance leaks into another, and the splits stay clean.")

# 4 Model
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Model: a 2-layer LSTM over pitch tokens", "About 0.9M parameters, trained with cross-entropy on the next pitch")
boxes = [("Pitch IDs", "(B, L)"), ("Embedding 64", "(B, L, 64)"), ("LSTM ×2, 256", "(B, L, 256)"), ("Last step", "(B, 256)"), ("Linear → 128", "(B, 128) logits")]
bw, gap, y = 1.56, 0.29, 1.75
for i, (a, b) in enumerate(boxes):
    x = 0.5 + i * (bw + gap)
    sh = card(s, x, y, bw, 1.25, fill=INK if i in (2,) else TINT)
    col = WHITE if i == 2 else INK
    text(s, x + 0.1, y + 0.22, bw - 0.2, 0.4, a, size=14, bold=True, color=col, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, y + 0.7, bw - 0.2, 0.35, b, size=13, color=CORAL if i != 2 else LIGHTGRAY, align=PP_ALIGN.CENTER, font="Courier New")
    if i < len(boxes) - 1:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.04), Inches(y + 0.5), Inches(gap - 0.08), Inches(0.25))
        ar.fill.solid(); ar.fill.fore_color.rgb = LIGHTGRAY; ar.line.fill.background(); ar.shadow.inherit = False
bullets(s, 0.5, 3.4, 9, 1.7, [
    "Adam, learning rate 2e-3, halved when validation loss stops improving; batch 256",
    "Dropout 0.2, gradient clipping at 1.0, early stopping with patience 3",
    "Baselines: unigram (training pitch frequencies) and bigram (next pitch given the previous one)"], size=15)
footer(s, 4, S1)
notes(s, "Walk the tensor shapes out loud: B is the batch, L the context length. The embedding turns each pitch ID into a 64-number vector, the LSTM reads the sequence, we keep only the last hidden state and map it to 128 scores, one per pitch. This is the slide the viva will come back to; see VIVA_PREP.md.")

# 5 Training curves
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Training: both models overfit after epoch 4 or 5", "Early stopping keeps the best validation epoch")
picture(s, FIG + "learning_curves.png", 0.5, 1.45, w=6.2)
card(s, 7.0, 1.55, 2.5, 3.3)
text(s, 7.2, 1.75, 2.1, 3.0, [({"t": "Best epoch", "bold": True, "size": 15},), ({"t": "4 for L = 32", "size": 15},), ({"t": "5 for L = 128", "size": 15},),
     ({"t": " ", "size": 8},), ({"t": "After that, training loss keeps falling while validation loss rises.", "size": 14, "color": GRAY},)])
footer(s, 5, S2)
notes(s, "Validation loss bottoms out at epoch 4 for the 32-note model and epoch 5 for the 128-note model, then rises while training loss keeps falling. That's overfitting, and early stopping keeps the best epoch.")

# 6 Prediction results
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "RQ1: the LSTM halves bigram perplexity", "All models scored on the same 18,937 test notes (lower perplexity is better)")
cd = CategoryChartData(); cd.categories = ["Unigram", "Bigram", "LSTM L=32", "LSTM L=128"]; cd.add_series("Perplexity", (53.5, 43.5, 26.3, 26.2))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.45), Inches(5.2), Inches(3.6), cd)
ch = gf.chart; ch.has_legend = False; ch.has_title = False
pl = ch.plots[0]; pl.gap_width = 60; pl.has_data_labels = True
dl = pl.data_labels; dl.font.size = Pt(12); dl.font.name = BODY; dl.font.color.rgb = INK; dl.number_format = "0.0"; dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END
for i, pt in enumerate(pl.series[0].points):
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = [LIGHTGRAY, LIGHTGRAY, BLUE, CORAL][i]
va = ch.value_axis; va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE6, 0xEB)
va.tick_labels.font.size = Pt(11); va.tick_labels.font.color.rgb = GRAY; va.format.line.fill.background()
ca = ch.category_axis; ca.tick_labels.font.size = Pt(11); ca.tick_labels.font.color.rgb = GRAY
rows = [("Model", "Top-1", "Top-5"), ("Unigram", "3.4%", "14.1%"), ("Bigram", "7.2%", "25.2%"), ("LSTM L=32", "12.6%", "42.7%"), ("LSTM L=128", "13.1%", "43.7%")]
tbl = s.shapes.add_table(5, 3, Inches(6.1), Inches(1.6), Inches(3.4), Inches(2.4)).table
tbl.columns[0].width = Inches(1.5); tbl.columns[1].width = Inches(0.95); tbl.columns[2].width = Inches(0.95)
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c); cell.text = v; cell.fill.solid()
        cell.fill.fore_color.rgb = INK if r == 0 else (TINT if r % 2 else WHITE)
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
        f = p.runs[0].font; f.size = Pt(13); f.name = BODY; f.bold = r == 0 or r == 4; f.color.rgb = WHITE if r == 0 else INK
text(s, 6.1, 4.25, 3.4, 0.7, "Next-note accuracy: the right pitch first, or anywhere in the top five", size=12, color=GRAY)
footer(s, 6, S2)
notes(s, "Same 18,937 test targets for every model, so the comparison is fair. Perplexity falls from 43.5 for the bigram to about 26, and top-5 accuracy rises from 25% to about 43%.")

# 7 Context length
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "RQ2: four times the context barely helps", "Same model, same test notes; only the number of notes it sees changes")
for i, (big, lab, col) in enumerate([("26.3", "perplexity with 32 notes", BLUE), ("26.2", "perplexity with 128 notes", CORAL)]):
    x = 0.5 + i * 2.55
    card(s, x, 1.6, 2.35, 2.2)
    text(s, x, 1.85, 2.35, 1.0, big, size=48, font=HEAD, bold=True, color=col, align=PP_ALIGN.CENTER)
    text(s, x + 0.2, 2.95, 1.95, 0.6, lab, size=14, color=GRAY, align=PP_ALIGN.CENTER)
text(s, 0.5, 4.05, 4.9, 0.9, "Top-1 accuracy moves from 12.6% to 13.1%.", size=15)
bullets(s, 5.8, 1.65, 3.7, 3.3, [
    "The model mostly uses local harmony and the last few notes",
    "Without timing, 128 notes can cover very different lengths of music",
    "An LSTM's memory of distant notes fades anyway"], size=15)
footer(s, 7, S2)
notes(s, "Our reading: the model mostly uses local harmony and the last few notes. Because we keep only pitch, 128 notes can mean a few seconds of fast passagework or much longer of slow music, so the extra context is not consistent.")

# 8 Generation
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "RQ3: greedy loops, temperature 1.0 fits best", "Seed: 128 real notes from a held-out test piece, then 200 generated notes")
picture(s, FIG + "pianoroll_seed0.png", 0.5, 1.4, h=3.7)
rows = [("Decoding", "Unique", "Repeats"), ("Real", "40.7", "3%"), ("Greedy", "3.3", "97%"), ("T = 0.7", "29.7", "14%"), ("T = 1.0", "45.0", "0%"), ("T = 1.3", "52.0", "0%")]
tbl = s.shapes.add_table(6, 3, Inches(6.45), Inches(1.45), Inches(3.05), Inches(2.7)).table
tbl.columns[0].width = Inches(1.15); tbl.columns[1].width = Inches(0.95); tbl.columns[2].width = Inches(0.95)
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tbl.cell(r, c); cell.text = v; cell.fill.solid()
        cell.fill.fore_color.rgb = INK if r == 0 else (TINT if r % 2 else WHITE)
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.RIGHT
        f = p.runs[0].font; f.size = Pt(12); f.name = BODY; f.bold = r in (0, 4); f.color.rgb = WHITE if r == 0 else (CORAL if r == 4 and c else INK)
text(s, 6.45, 4.3, 3.05, 0.8, "Unique pitches and share of repeated 4-note patterns, averaged over 3 seeds", size=11, color=GRAY)
footer(s, 8, S3)
notes(s, "Greedy decoding locks onto two pitches almost immediately: 97% of its 4-note patterns repeat. Temperature 1.0 matches real music's variety most closely (pitch entropy 4.91 bits against 4.88 for the real continuation). Temperature 1.3 overshoots and spans a wider range than the pieces themselves.")

# 9 Listen
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Listen: the same seed, two ways to continue it", "The quiet opening is the real seed; the louder part is the model")
for i, (name, f, col) in enumerate([("Greedy decoding", "seed0_greedy.mid", LIGHTGRAY), ("Temperature 1.0", "seed0_T1.0.mid", CORAL)]):
    x = 0.5 + i * 4.6
    card(s, x, 1.55, 4.4, 3.3)
    tri = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(x + 0.3), Inches(1.8), Inches(0.5), Inches(0.5))
    tri.rotation = 90; tri.fill.solid(); tri.fill.fore_color.rgb = col if i else GRAY; tri.line.fill.background(); tri.shadow.inherit = False
    text(s, x + 1.0, 1.82, 3.2, 0.45, name, size=18, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, 2.5, 3.8, 0.35, f"Clip: results/midi/{f} (about 10 seconds)", size=12, color=GRAY)
    text(s, x + 0.3, 3.05, 3.8, 1.6, "[Your listening note: what does it sound like?]", size=15, color=CORAL, italic=True)
footer(s, 9, S3)
notes(s, "Play about 10 seconds of each clip. Export both MIDI files to audio first (for example GarageBand or MuseScore, then MP3), insert the audio here, and test playback on the laptop you will present from. Replace the two placeholders with one line each from your own listening.")

# 10 Limitations
s = prs.slides.add_slide(BLANK); bg(s, INK)
text(s, 0.5, 0.35, 9, 0.6, "Limitations and next steps", size=28, font=HEAD, bold=True, color=WHITE)
lim = ["Pitch only: no rhythm, note length or dynamics", "Flattened chords: some 'next notes' belong to the same chord",
       "Small CPU model on a data subset; overfits after about 5 epochs", "No long-range structure: no repeated themes or form"]
nxt = ["Add duration and timing tokens", "Train on the full dataset with more regularisation", "Try a Transformer for longer context"]
text(s, 0.5, 1.2, 4.3, 0.4, "Limitations", size=16, bold=True, color=CORAL)
bullets(s, 0.5, 1.7, 4.3, 3.2, lim, size=15, color=WHITE)
text(s, 5.2, 1.2, 4.3, 0.4, "Next steps", size=16, bold=True, color=CORAL)
bullets(s, 5.2, 1.7, 4.3, 3.2, nxt, size=15, color=WHITE)
text(s, 0.5, 4.85, 9, 0.4, "Thank you. Questions?", size=18, font=HEAD, bold=True, color=LIGHTGRAY)
notes(s, "Close with what we would do with more time: add timing so the model learns rhythm, use the whole dataset, and try a Transformer. Then take questions. Every speaker should be ready for the tensor-shape and sampling questions in VIVA_PREP.md.")

prs.save(OUT)
