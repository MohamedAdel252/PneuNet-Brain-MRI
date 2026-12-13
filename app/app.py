"""PneuNet brain MRI demo.

    python app.py            # local only, opens in your browser
    python app.py --share    # also creates a public gradio.live link for teammates

Run it from anywhere; it finds ../models/V2 and ../outputs/V2 on its own.
"""
import argparse
import hashlib
import html
import random
import time
from pathlib import Path

import gradio as gr
import numpy as np

import inference as inf

APP_DIR = Path(__file__).resolve().parent
# The 60 original test-split scans (from kaggle/export_app_examples.py) live in test_scans/ (or in
# app_examples.zip, unpacked on first start). The older 8 figure crops in examples/ are only a fallback.
SCANS_DIR = APP_DIR / "test_scans"
SCANS_ZIP = APP_DIR / "app_examples.zip"
if SCANS_ZIP.is_file() and not SCANS_DIR.is_dir():
    import zipfile
    with zipfile.ZipFile(SCANS_ZIP) as z:
        z.extractall(SCANS_DIR)
    print(f"Unpacked {SCANS_ZIP.name} into {SCANS_DIR.name}/")
EXAMPLES_DIR = SCANS_DIR if SCANS_DIR.is_dir() and any(SCANS_DIR.iterdir()) else APP_DIR / "examples"

print("Loading models ...")
EXPLAIN, BASELINE = inf.load_models()
DEVICE = inf.device_name(EXPLAIN.model.session)
print(f"Running on {DEVICE}")
if inf.gpu_hint():
    print(inf.gpu_hint())
INFO = inf.load_results()
THRESHOLD = INFO["threshold"]
BORDERLINE = 0.15          # |p - threshold| below this is reported as uncertain

# One warm-up run, so the first real request is not slow
_dummy = np.zeros((inf.IMG_SIZE, inf.IMG_SIZE), np.uint8)
_, _x, _ = inf.preprocess(_dummy)
EXPLAIN(_x)
if BASELINE:
    BASELINE(_x)

CACHE = {}          # image hash -> outputs, so re-clicking an example is instant
CACHE_SIZE = 32


# ---------------------------------------------------------------- HTML pieces

def fmt_p(p):
    return f"{p:.2f}" if 0.005 <= p <= 0.995 else ("&lt;0.01" if p < 0.5 else "&gt;0.99")


def scale_html(points):
    """The probability scale: 0 to 1, threshold marked, one marker per model."""
    t = THRESHOLD * 100
    ticks = "".join(
        f'<span class="tick" style="left:{v * 100:.1f}%"><i></i>{v:.2f}</span>'
        for v in (0.25, 0.75) if abs(v - THRESHOLD) > 0.1)
    ticks += (f'<span class="tick end start"><i></i>0 · No tumor</span>'
              f'<span class="tick thr-label" style="left:{t:.1f}%"><i></i>{THRESHOLD:.2f} threshold</span>'
              f'<span class="tick end stop"><i></i>Tumor · 1</span>')
    markers, labels = "", {"primary": "", "secondary": ""}
    for i, (name, p) in enumerate(points):
        cls = "primary" if i == 0 else "secondary"
        anchor = "left" if p < 0.12 else ("right" if p > 0.88 else "mid")
        markers += f'<span class="marker {cls}" style="left:{p * 100:.2f}%"><span class="dot"></span></span>'
        labels[cls] = (f'<span class="mlabel {cls} {anchor}" style="left:{p * 100:.2f}%">'
                       f'{html.escape(name)} <strong>{fmt_p(p)}</strong></span>')
    return f"""
    <div class="scale{' empty' if not points else ''}" role="img"
         aria-label="Probability of tumor on a scale from 0 to 1, decision threshold {THRESHOLD:.2f}">
      <div class="lrow">{labels["primary"]}</div>
      <div class="track">
        <span class="zone neg" style="width:{t:.1f}%"></span>
        <span class="zone pos" style="left:{t:.1f}%;width:{100 - t:.1f}%"></span>
        <span class="thr" style="left:{t:.1f}%"></span>
        {markers}
      </div>
      <div class="ticks">{ticks}</div>
      <div class="lrow below">{labels["secondary"]}</div>
    </div>"""


def empty_result():
    return f"""
    <div class="result">
      <div class="verdict idle">
        <h2>No scan yet</h2>
        <p>Upload a brain MRI slice, or pick one of the test scans. Both models run on it and the result appears here.</p>
      </div>
      {scale_html([])}
    </div>"""


def result_html(rows, crop_ok, truth=None):
    p = rows[0]["p"]
    positive = p >= THRESHOLD
    near = abs(p - THRESHOLD) < BORDERLINE
    label = "Tumor" if positive else "No tumor"
    state = "pos" if positive else "neg"
    if near:
        note = (f"The probability is close to the {THRESHOLD:.2f} threshold, so PneuNet is unsure about this scan.")
    elif positive:
        note = f"PneuNet places this scan well above the {THRESHOLD:.2f} decision threshold."
    else:
        note = f"PneuNet places this scan well below the {THRESHOLD:.2f} decision threshold."

    body = ""
    for r in rows:
        pred = "Tumor" if r["p"] >= THRESHOLD else "No tumor"
        pstate = "pos" if r["p"] >= THRESHOLD else "neg"
        body += (f'<tr><th scope="row">{r["name"]}</th><td class="num">{r["p"]:.3f}</td>'
                 f'<td><span class="pill {pstate}">{pred}</span></td><td class="num">{r["ms"]:.0f} ms</td></tr>')
    agree = len({r["p"] >= THRESHOLD for r in rows}) == 1
    if len(rows) > 1:
        body_note = "Both models agree." if agree else "The two models disagree on this scan."
    else:
        body_note = ""
    time_note = f"PneuNet's time includes the two maps. Running on {html.escape(DEVICE)}."
    crop_note = ("Black margins were cropped before resizing, as in training." if crop_ok else
                 "The brain outline was not found, so the whole image was resized without cropping.")
    truth_html = ""
    if truth:
        right = truth == label
        truth_html = (f'<p class="truth">Test-set label: <strong>{truth}</strong>. '
                      + ("PneuNet got this one right.</p>" if right else
                         "PneuNet got this one wrong; it is one of its test-set errors.</p>"))
    return f"""
    <div class="result">
      <div class="verdict {state}{' near' if near else ''}">
        <div class="vline">
          <h2>{label}</h2>
          <span class="vprob"><span>p(tumor)</span> <strong>{fmt_p(p)}</strong></span>
        </div>
        <p>{note}</p>
        {truth_html}
      </div>
      {scale_html([(r["name"], r["p"]) for r in rows])}
      <table class="models">
        <thead><tr><th scope="col">Model</th><th scope="col" class="num">p(tumor)</th>
        <th scope="col">Prediction</th><th scope="col" class="num">Time</th></tr></thead>
        <tbody>{body}</tbody>
      </table>
      <p class="fine">{body_note} {time_note} {crop_note}</p>
    </div>"""


def about_html():
    res = INFO["results"]
    rows = ""
    for key, name in [("PneuNet", "PneuNet"), ("Baseline_CNN", "Baseline CNN")]:
        r = res.get(key)
        if not r:
            continue
        rows += (f'<tr><th scope="row">{name}</th><td class="num">{r["accuracy"]:.3f}</td>'
                 f'<td class="num">{r["auc"]:.3f}</td><td class="num">{r["sensitivity_tumor"]:.3f}</td>'
                 f'<td class="num">{r["specificity"]:.3f}</td><td class="num">{r["params"]:,}</td></tr>')
    mc = res.get("mcnemar_pneunet_vs_baseline", {})
    n = INFO["test_size"]
    table = ""
    if rows:
        table = f"""
        <table class="models metrics">
          <caption>Held-out test set{f' ({n:,} scans)' if n else ''}, threshold {THRESHOLD:.2f}</caption>
          <thead><tr><th scope="col">Model</th><th scope="col" class="num">Accuracy</th><th scope="col" class="num">ROC-AUC</th>
          <th scope="col" class="num">Sensitivity</th><th scope="col" class="num">Specificity</th><th scope="col" class="num">Parameters</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>"""
        if mc.get("p_value") is not None:
            table += (f'<p class="fine">McNemar test, PneuNet vs. baseline on the same test scans: '
                      f'p = {mc["p_value"]:.2f}, so the difference is not statistically significant.</p>'
                      if mc["p_value"] >= 0.05 else
                      f'<p class="fine">McNemar test, PneuNet vs. baseline: p = {mc["p_value"]:.3f}.</p>')
    return f"""
    <div class="about">
      {table}
      <div class="about-cols">
        <div>
          <h3>Model</h3>
          <p>PneuNet re-implemented from Saranyaraj et al., <em>Front. Med.</em> 12:1713587 (2026),
          a lightweight CNN with depthwise separable blocks, a squeeze-and-excitation block, ASPP and
          learnable pooling. It was designed for chest X-rays; here it is trained from scratch to
          separate tumor from no-tumor brain MRI slices.</p>
        </div>
        <div>
          <h3>Data</h3>
          <p>Brain Tumor MRI Dataset by Masoud Nickparvar (CC BY 4.0). Glioma, meningioma and pituitary
          images form the tumor class. Near-duplicate scans were grouped before the 80/10/10 split, so
          the test scans were never seen during training.</p>
        </div>
        <div>
          <h3>Reading the maps</h3>
          <p>Grad-CAM shows which regions pushed the tumor score up at the last convolution. The
          attention map is the weight PneuNet's learnable pooling gives each position. Neither is a
          segmentation of the tumor.</p>
        </div>
      </div>
    </div>"""


HEADER = """
<header class="topbar">
  <div class="brand">
    <div>
      <h1>PneuNet</h1>
      <p>Brain MRI tumor screening</p>
    </div>
  </div>
  <p class="disclaimer">Course research demo. Not for diagnosis.</p>
</header>
"""

VIEWS_HEAD = """
<div class="section-head">
  <h2>What the model looked at</h2>
  <p>PneuNet only. The input is the exact 224 × 224 image the network receives.</p>
</div>
"""


# ---------------------------------------------------------------- inference

def analyze(image):
    if image is None:
        return empty_result(), None, None, None
    start = time.perf_counter()
    arr = np.ascontiguousarray(image)
    key = hashlib.md5(arr.tobytes()).hexdigest() + str(arr.shape)
    if key in CACHE:
        return CACHE[key]
    try:
        small, x, crop_ok = inf.preprocess(arr)
    except Exception as e:      # unreadable or empty image
        raise gr.Error(f"Could not read this image ({e}). Try a JPEG or PNG MRI slice.")
    (cam, att, p), ms = inf.timed(EXPLAIN, x)
    rows = [{"name": "PneuNet", "p": p, "ms": ms}]
    if BASELINE:
        p_b, ms_b = inf.timed(BASELINE, x)
        rows.append({"name": "Baseline CNN", "p": p_b, "ms": ms_b})
    out = (result_html(rows, crop_ok, known_truth(arr)), small,
           inf.overlay(small, cam), inf.colorize(att))
    if len(CACHE) >= CACHE_SIZE:
        CACHE.pop(next(iter(CACHE)))
    CACHE[key] = out
    print(f"[{inf.device_name(EXPLAIN.model.session)}] Analyzed {arr.shape[1]}x{arr.shape[0]} image in {(time.perf_counter() - start) * 1000:.0f} ms "
          f"(PneuNet + maps {ms:.0f} ms)")
    return out


# ---------------------------------------------------------------- examples

def example_list():
    """Images in app/examples. A file name containing 'notumor' or 'tumor' gives the true label."""
    items = []
    for p in sorted(EXAMPLES_DIR.glob("*")):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        name = p.stem.lower()
        truth = "No tumor" if ("notumor" in name or "no_tumor" in name) else ("Tumor" if "tumor" in name else None)
        items.append((str(p), f"True: {truth}" if truth else p.stem))
    return items


SHOWN = 4      # scans shown at a time


def draw(current=None):
    """Pick SHOWN random scans from the pool, avoiding the ones on screen when possible."""
    pool = list(range(len(EXAMPLES)))
    if current and len(pool) - len(current) >= SHOWN:
        pool = [i for i in pool if i not in current]
    picked = random.sample(pool, min(SHOWN, len(pool)))
    return [EXAMPLES[i] for i in picked], picked


def pick_example(current, evt: gr.SelectData):
    return EXAMPLES[current[evt.index]][0]


def _thumb(image):
    return inf.cv2.resize(inf.to_gray(image), (32, 32), interpolation=inf.cv2.INTER_AREA).astype(np.float32)


def known_truth(image):
    """If the image is one of the bundled test scans, return its true label (else None)."""
    t = _thumb(image)
    for thumb, shape, label in EXAMPLE_THUMBS:
        if shape == np.asarray(image).shape[:2] and np.abs(t - thumb).mean() < 1.0:
            return label
    return None


EXAMPLES = example_list()
EXAMPLE_THUMBS = []
for _path, _caption in EXAMPLES:
    _img = inf.cv2.imread(_path)
    if _img is not None and _caption.startswith("True: "):
        EXAMPLE_THUMBS.append((_thumb(_img[..., ::-1]), _img.shape[:2], _caption[6:]))


# ---------------------------------------------------------------- page

FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_sm,
    font=[gr.themes.GoogleFont("Public Sans"), "system-ui", "Segoe UI", "sans-serif"],
    font_mono=["ui-monospace", "Consolas", "monospace"],
).set(
    body_background_fill="#eef1f4",
    body_text_color="#16202b",
    block_background_fill="#ffffff",
    block_border_color="#d5dbe2",
    block_label_text_color="#4a5663",
    block_title_text_color="#4a5663",
    button_primary_background_fill="#1f4fbf",
    button_primary_background_fill_hover="#1a43a3",
    button_primary_text_color="#ffffff",
    color_accent="#1f4fbf",
)


def build():
    with gr.Blocks(title="PneuNet · Brain MRI tumor screening") as demo:
        gr.HTML(HEADER, elem_classes="bare")
        with gr.Row(equal_height=False, elem_classes="work"):
            with gr.Column(scale=5, min_width=320, elem_classes="panel scan-panel"):
                image = gr.Image(label="MRI slice", type="numpy", image_mode="RGB", format="png",
                                 sources=["upload"], height=380,
                                 buttons=["fullscreen"], elem_classes="viewer",
                                 placeholder="Drop a JPEG or PNG slice here, or click to browse")
                if EXAMPLES:
                    first, first_idx = draw()
                    shown = gr.State(first_idx)
                    gallery = gr.Gallery(value=first, label=f"Test scans the models never saw in training ({len(EXAMPLES)} in the pool)",
                                         columns=SHOWN, height="auto", allow_preview=False, object_fit="cover",
                                         elem_id="examples", buttons=[])
                    if len(EXAMPLES) > SHOWN:
                        shuffle = gr.Button(f"Show {SHOWN} other scans", variant="secondary", size="sm",
                                            elem_id="shuffle")
            with gr.Column(scale=6, min_width=320, elem_classes="panel"):
                result = gr.HTML(empty_result(), elem_classes="result-wrap")
        gr.HTML(VIEWS_HEAD, elem_classes="bare")
        with gr.Row(elem_classes="views"):
            v_in = gr.Image(format="png", label="Model input · 224 × 224", interactive=False, height=260,
                            buttons=["fullscreen"], elem_classes="view")
            v_cam = gr.Image(format="png", label="Grad-CAM · last convolution", interactive=False, height=260,
                             buttons=["fullscreen"], elem_classes="view")
            v_att = gr.Image(format="png", label="Attention · learnable pooling", interactive=False, height=260,
                             buttons=["fullscreen"], elem_classes="view")
        with gr.Accordion("About the model and its test results", open=False, elem_classes="about-acc"):
            gr.HTML(about_html())

        if EXAMPLES:
            gallery.select(pick_example, inputs=shown, outputs=image, show_progress="hidden")
            demo.load(draw, outputs=[gallery, shown], show_progress="hidden")   # new random set per visitor
            if len(EXAMPLES) > SHOWN:
                shuffle.click(draw, inputs=shown, outputs=[gallery, shown], show_progress="hidden")
        image.change(analyze, inputs=image, outputs=[result, v_in, v_cam, v_att],
                     show_progress="minimal")
    return demo


def main():
    ap = argparse.ArgumentParser(description="PneuNet brain MRI demo")
    ap.add_argument("--share", action="store_true",
                    help="create a temporary public gradio.live link you can send to teammates")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1",
                    help="use 0.0.0.0 to let devices on the same Wi-Fi open it")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    if args.share:
        print("\nCreating a public link. Keep this window open: the link stops working when you close it,\n"
              "and Gradio expires it after about a week either way.\n")
    build().queue(default_concurrency_limit=2).launch(
        share=args.share,
        server_name=args.host,
        server_port=args.port,
        inbrowser=not args.no_browser,
        theme=THEME,
        css_paths=[APP_DIR / "style.css"],
        js=FORCE_LIGHT,
        footer_links=[],
        show_error=True,
    )


if __name__ == "__main__":
    main()
