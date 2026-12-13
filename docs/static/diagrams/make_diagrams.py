"""Generate the architecture diagrams as inline-SVG HTML fragments.

Run ``python docs/static/diagrams/make_diagrams.py`` after editing; the
``*.svg.html`` files are included into the architecture pages with
``.. raw:: html``. Styles live in ``docs/static/custom.css``.
"""
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent


def box(x, y, w, h, title, subs=(), cls="", href=None, plain=False, label=None):
    pill = "pillar" in cls.split()
    tcls = "title" + (" plain" if plain else "") + (" pillar-text" if pill else "")
    scls = "sub" + (" pillar-text" if pill else "")
    lines = len(subs)
    top = y + h / 2 - (lines * 14) / 2 + 4
    parts = [f'<rect class="box {cls}" x="{x}" y="{y}" width="{w}" height="{h}" rx="6" ry="6"/>',
             f'<text class="{tcls}" x="{x + w / 2}" y="{top}" text-anchor="middle">{escape(title)}</text>']
    for i, s in enumerate(subs):
        parts.append(f'<text class="{scls}" x="{x + w / 2}" y="{top + 16 + i * 14}" text-anchor="middle">{escape(s)}</text>')
    body = "\n".join(parts)
    if href:
        aria = escape(label or title)
        return f'<a href="{href}" aria-label="{aria}"><title>{aria}</title>\n{body}\n</a>'
    return body


def arrow(points, cls="", label=None, lx=None, ly=None, anchor="middle"):
    d = "M " + " L ".join(f"{x} {y}" for x, y in points)
    marker = "arrow-pillar" if "pillar" in cls else "arrow"
    out = f'<path class="edge {cls}" d="{d}" marker-end="url(#{marker})"/>'
    if label:
        lcls = "edge-label" + (" pillar" if "pillar" in cls else "")
        out += f'\n<text class="{lcls}" x="{lx}" y="{ly}" text-anchor="{anchor}">{escape(label)}</text>'
    return out


def svg(width, height, body, title, desc):
    defs = """<defs>
<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrowhead" d="M 0 0 L 10 5 L 0 10 z"/></marker>
<marker id="arrow-pillar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrowhead pillar" d="M 0 0 L 10 5 L 0 10 z"/></marker>
</defs>"""
    return (f'<div class="cdiag"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-labelledby="t-{title[0]} d-{title[0]}">\n'
            f'<title id="t-{title[0]}">{escape(title[1])}</title><desc id="d-{title[0]}">{escape(desc)}</desc>\n'
            f'{defs}\n{body}\n</svg></div>\n')


# ---------------------------------------------------------------- layers
def layers():
    W = 900
    bx, bw, gap = 180, 705, 15
    bands = [
        ("Your code", "host Python", "user", [
            ("Model classes", ["fields · processes · hooks"], "../concepts/models.html", True),
            ("Configured objects", ["sweeps · sources · captures"], "../concepts/models.html#where-values-come-from", True),
            ("Experiment(...)", ["replications · window · seed"], "../concepts/experiments.html", True),
            ("Observed data", ["logs · histories · panels"], "inputs.html", True),
        ]),
        ("Public API", "stable surface", "", [
            ("cimba", ["the facade"], "packages.html#arch-pkg-cimba", False),
            ("cimba.inputs", ["sources · generators"], "packages.html#arch-pkg-inputs", False),
            ("Samples", ["statistics · pairs"], "packages.html#arch-pkg-results", False),
            ("cimba.random", ["in-model draws"], "packages.html#arch-pkg-random", False),
            ("cimba.diagrams", ["structure · processes"], "packages.html#arch-pkg-diagrams", False),
        ]),
        ("Model core", "pure Python", "", [
            ("modeling", ["the language"], "packages.html#arch-pkg-modeling", False),
            ("schema", ["ClassSchema · Assembly"], "packages.html#arch-pkg-schema", False),
            ("layout", ["records · trial image"], "packages.html#arch-pkg-layout", False),
            ("results", ["immutable outcomes"], "packages.html#arch-pkg-results", False),
        ]),
        ("Compile & run", "Numba · ctypes", "", [
            ("compiler", ["views · lowering · LLVM"], "packages.html#arch-pkg-compiler", False),
            ("experiments", ["design · rows · bind · run"], "packages.html#arch-pkg-experiments", False),
            ("engine", ["ctypes · ABI · symbols"], "packages.html#arch-pkg-engine", False),
        ]),
        ("Native runtime", "libcimba_py (C)", "native", [
            ("trial.c", ["lifecycle · window · cleanup"], "native.html#arch-native-trial", False),
            ("inputs.c", ["streams · series · exhaustion"], "native.html#arch-native-inputs", False),
            ("verbs.c · nbshim.c", ["entity & process verbs"], "native.html#arch-native-verbs", False),
            ("Cimba C engine", ["coroutines · events · entities"], "native.html#arch-native-engine", False),
        ]),
    ]
    pillar = {"cimba.inputs", "inputs.c"}
    y, bh, out = 10, 84, []
    for name, note, kind, boxes in bands:
        out.append(f'<rect class="band {kind}" x="10" y="{y}" width="{W - 20}" height="{bh}" rx="8" ry="8"/>')
        out.append(f'<text class="band-label" x="24" y="{y + 36}">{escape(name)}</text>')
        out.append(f'<text class="band-note" x="24" y="{y + 54}">{escape(note)}</text>')
        n = len(boxes)
        w = (bw - gap * (n - 1)) / n
        for i, (title, subs, href, plain) in enumerate(boxes):
            cls = "pillar" if title in pillar else ("user" if kind == "user" else ("native" if kind == "native" else ""))
            out.append(box(round(bx + i * (w + gap), 1), y + 13, round(w, 1), 58, title, subs, cls, href, plain))
        y += bh + 10
    out.append(f'<text class="band-note" x="{W - 20}" y="{y + 8}" text-anchor="end">Each layer builds on the layers below it. Click a box for details.</text>')
    return svg(W, y + 16, "\n".join(out), ("layers", "PyCimba system layers"),
               "Five layers from user code to the native runtime. The input-modeling pillar, "
               "cimba.inputs and inputs.c, is highlighted in orange.")


# ---------------------------------------------------------------- pipeline
def pipeline():
    W, H = 900, 452
    xs = [15, 190, 365, 540, 715]
    w, h = 165, 66
    ys = [40, 190, 340]
    out = []
    out.append('<text class="band-label" x="15" y="22">Class path — compiled once per class</text>')
    out.append('<text class="band-label" x="15" y="172">Instance path — laid out per experiment</text>')
    out.append('<text class="band-label" x="15" y="322">Input path — rows per source and stream</text>')

    def stage(column, row, title, lines, cls="", href=None, plain=False):
        return box(xs[column], ys[row], w, h, title, lines, cls, href, plain)

    def mid(row):
        return ys[row] + h / 2

    out += [
        stage(0, 0, "Model classes", ["class Shop(cb.Model)"], "user", "../concepts/models.html", True),
        stage(1, 0, "schema", ["ClassSchema.of(cls)"], "", "packages.html#arch-pkg-schema"),
        stage(2, 0, "compiler", ["Numba · LLVM"], "", "packages.html#arch-pkg-compiler"),
        stage(3, 0, "CompiledClass", ["callbacks + dispatch table"], "", "pipeline.html#compile-classes-bind-instances"),
        stage(0, 1, "Configured objects", ["shop = Shop()"], "user", "../concepts/models.html#where-values-come-from", True),
        stage(1, 1, "schema", ["Assembly.of(root)"], "", "packages.html#arch-pkg-schema"),
        stage(2, 1, "layout", ["TrialImageLayout"], "", "packages.html#arch-pkg-layout"),
        stage(3, 1, "experiments", ["plan · bind · run · collect"], "", "packages.html#arch-pkg-experiments"),
        stage(4, 1, "libcimba_py", ["trial blocks · workers"], "native", "native.html"),
        stage(0, 2, "Observed data", ["arrays · panels"], "user", "inputs.html", True),
        stage(1, 2, "cimba.inputs", ["distributions · traces · …"], "pillar", "inputs.html"),
        stage(2, 2, "row generation", ["cache by seed and stream"], "pillar-soft", "inputs.html#where-values-come-from"),
        stage(4, 2, "results → analysis", ["read through objects"], "", "../concepts/results.html"),
    ]
    out += [
        arrow([(xs[0] + w, mid(0)), (xs[1] - 2, mid(0))]),
        arrow([(xs[1] + w, mid(0)), (xs[2] - 2, mid(0))]),
        arrow([(xs[2] + w, mid(0)), (xs[3] - 2, mid(0))]),
        arrow([(xs[0] + w, mid(1)), (xs[1] - 2, mid(1))]),
        arrow([(xs[1] + w, mid(1)), (xs[2] - 2, mid(1))]),
        arrow([(xs[2] + w, mid(1)), (xs[3] - 2, mid(1))]),
        arrow([(xs[3] + w, mid(1)), (xs[4] - 2, mid(1))]),
        arrow([(xs[3] + w / 2, ys[0] + h), (xs[3] + w / 2, ys[1] - 2)], label="callback addresses", lx=xs[3] + w / 2 + 8, ly=(ys[0] + h + ys[1]) / 2 + 4, anchor="start"),
        arrow([(xs[1] + w / 2, ys[0] + h), (xs[2] + 30, ys[1] - 2)], "dashed",
              label="RecordLayout", lx=xs[1] + w, ly=(ys[0] + h + ys[1]) / 2, anchor="start"),
        arrow([(xs[0] + w, mid(2)), (xs[1] - 2, mid(2))], "pillar"),
        arrow([(xs[1] + w, mid(2)), (xs[2] - 2, mid(2))], "pillar"),
        arrow([(xs[2] + w, mid(2)), (xs[3] + 40, ys[1] + h + 2)], "pillar",
              label="read-only rows", lx=xs[3] + 32, ly=ys[2] - 16, anchor="start"),
        arrow([(xs[4] + w / 2, ys[1] + h), (xs[4] + w / 2, ys[2] - 2)], label="outputs · captures · cursors", lx=xs[4] + w / 2 - 6, ly=(ys[1] + h + ys[2]) / 2 + 4, anchor="end"),
    ]
    out.append(f'<text class="band-note" x="{W - 15}" y="{H - 8}" text-anchor="end">Experiments reuse compiled classes across instances, parameters and input sources.</text>')
    return svg(W, H, "\n".join(out), ("pipeline", "From classes and objects to trials"),
               "The compiler emits code for model classes. The experiment binds instances and input "
               "rows to trial blocks. Native workers run the trials and the host collects outcomes.")


# ---------------------------------------------------------------- input pillar
def pillar():
    W, H = 900, 565
    out = []
    sx, sw, sh = 15, 250, 76
    sources = [
        ("inputs.dist.*", ["C draws each value during the trial", "on the input's own stream"], "../reference/inputs.html#distributions-inputs-dist"),
        ("inputs.trace(data)", ["Trials replay the recorded values", "from one read-only array"], "../reference/inputs.html#recorded-data"),
        ("inputs.bootstrap.*", ["Python resamples data and shares", "indices across joint columns"], "../reference/inputs.html#bootstrap-resampling-inputs-bootstrap"),
        ("inputs.generated", ["External model generates", "one or several series"], "../reference/inputs.html#external-scenarios"),
    ]
    ys = [40, 135, 230, 325]
    out.append('<text class="band-label" x="15" y="24">Native draws and prepared rows</text>')
    for (t, s, href), y in zip(sources, ys):
        out.append(box(sx, y, sw, sh, t, s, "pillar-soft", href))
    # row buffer
    rx, ry, rw, rh = 305, 135, 190, 266
    out.append(box(rx, ry, rw, rh, "row buffers", [
        "read-only memory", "", "generated rows keyed by", "source, stream, seed", "and length", "",
        "shared across trials", "with matching keys", "", "extend doubles the length",
    ], "", "inputs.html#where-values-come-from"))
    # slot
    px, py, pw, ph = 540, 110, 190, 210
    out.append(box(px, py, pw, ph, "inputs.c", ["one InputSlot per input field", "in the trial record", "", "kind · policy · parameters", "stream state · data · cursor", "series step · origin · history", "", "own random stream", "exhaustion policy"], "pillar", "native.html#arch-native-inputs"))
    # model code
    mx, mw = 770, 118
    out.append(box(mx, 150, mw, 130, "model code", ["x.next()", "x.fill(a)", "d.now()  d.at(t)", "work[case_id]"], "", "../concepts/inputs.html#declaring-inputs"))
    # arrows
    out.append(arrow([(sx + sw, ys[0] + sh / 2), (px - 2, py + 40)], "pillar", label="parameters", lx=420, ly=ys[0] + 42))
    for y in ys[1:]:
        out.append(arrow([(sx + sw, y + sh / 2), (rx - 2, y + sh / 2)], "pillar"))
    out.append(arrow([(rx + rw, 250), (px - 2, 250)], "pillar", label="data*", lx=(rx + rw + px) / 2, ly=242))
    out.append(arrow([(px + pw, 215), (mx - 2, 215)], "", label="1 C call", lx=(px + pw + mx) / 2, ly=205))
    # exhaustion note
    out.append(box(540, 345, 190, 56, "on exhaustion", ["fail · wrap · end_trial · extend"], "", "inputs.html#exhaustion-and-extension", True))
    out.append(arrow([(px + pw / 2, py + ph), (px + pw / 2, 343)], "dashed"))
    # An ONNX input exchanges features and predictions during execution.
    out.append('<text class="band-label" x="15" y="437">Predictions during a trial</text>')
    out.append(box(sx, 453, sw, sh, "inputs.sklearn · inputs.onnx", ["fitted model or exported graph",
                   "one value or a vector"],
                   "pillar-soft", "../reference/inputs.html#predictions-during-a-trial"))
    model_x = 706
    worker_end = model_x - 40
    out.append(box(rx, 453, worker_end - rx, sh, "onnx.c · predictions.c", ["ONNX Runtime C API",
                   "one feature row on the worker"], "pillar", "inputs.html#native-predictions"))
    out.append(box(model_x, 453, mx + mw - model_x, sh, "model code", [
        "x.predict(t)", "x.predict_into(a, t)", "x.predict_proba(a, t)",
    ], "", "../concepts/predictions.html#asking-for-a-prediction"))
    for left, right in ((sx + sw, rx), (worker_end, model_x)):
        out.append(arrow([(right, 479), (left + 2, 479)]))
        out.append(arrow([(left, 503), (right - 2, 503)], "pillar"))
    out.append(f'<text class="band-note" x="{W - 12}" y="{H - 10}" text-anchor="end">Features travel left. Predictions travel right. Click a box for details.</text>')
    return svg(W, H, "\n".join(out), ("pillar", "The input-modeling pillar"),
               "Native draws and prepared rows feed a model directly. Workers evaluate ONNX graphs "
               "locally on the features a running trial supplies.")


# ---------------------------------------------------------------- timeline
def timeline():
    W, H = 900, 250
    x0, y, h = 40, 70, 46
    phases = [
        ("warm-up", "processes run · statistics not kept", 170, "#eef2f7", "#9aa5b1"),
        ("measurement (duration)", "time-weighted statistics recorded · datasets cleared at start", 360, "#e3f0fb", "#2980b9"),
        ("cool-down", "work in flight finishes · datasets still record", 170, "#f5f7fa", "#9aa5b1"),
        ("drain", "all processes stopped · events run out", 90, "#ffffff", "#b8c2cc"),
    ]
    out = ['<text class="band-label" x="40" y="24">One trial</text>']
    x = x0
    marks = [x0]
    for title, note, w, fill, stroke in phases:
        dash = ' stroke-dasharray="4 3"' if title == "drain" else ""
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" ry="4" style="fill:{fill};stroke:{stroke};stroke-width:1.4"{dash}/>')
        out.append(f'<text class="title plain" x="{x + w / 2}" y="{y + 20}" text-anchor="middle">{escape(title)}</text>')
        lines = [note] if w > 300 else note.split(" · ")
        for i, line in enumerate(lines):
            out.append(f'<text class="sub" x="{x + w / 2}" y="{y + h + 18 + i * 14}" text-anchor="middle">{escape(line)}</text>')
        x += w
        marks.append(x)
    labels = ["t = 0", "warmup", "warmup + duration", "+ cooldown", ""]
    for mx, label in zip(marks, labels):
        out.append(f'<line x1="{mx}" y1="{y - 12}" x2="{mx}" y2="{y + h}" style="stroke:#52606d;stroke-width:1"/>')
        if label:
            out.append(f'<text class="edge-label" x="{mx}" y="{y - 18}" text-anchor="middle">{escape(label)}</text>')
    out.append(box(x + 18, y, 110, h, "on_end", ["hooks, bottom-up"], "", None))
    out.append(arrow([(x, y + h / 2), (x + 16, y + h / 2)]))
    out.append(f'<text class="sub" x="{x0}" y="{y + h + 64}">on_start hooks run and processes start at t = 0. '
               'Window.until_idle() has no warm-up or cool-down: it records from 0 until no events remain.</text>')
    return svg(W, H - 40, "\n".join(out), ("timeline", "The measurement window of a trial"),
               "A trial runs a warm-up, a measurement window, a cool-down and a drain phase, then on_end hooks.")


for name, text in (("layers", layers()), ("pipeline", pipeline()), ("input_pillar", pillar()),
                   ("timeline", timeline())):
    (OUT / f"{name}.svg.html").write_text(text)
    print(name, len(text))
