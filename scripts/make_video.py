"""Render the ~2.3 min film (master in data_cache/video/, web copy + poster in web/media/) of the whole study over real satellite imagery.

Imagery: Sentinel-2 cloudless 2016 by EOX IT Services GmbH (https://s2maps.eu), CC BY 4.0, contains modified
Copernicus Sentinel data 2016. Tiles are cached in data_cache/s2tiles/ (not committed).
Run scripts/build_web_data.py first. Usage: python scripts/make_video.py [--preview SCENE] [--fps 30]
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import math
import os
import sys
import urllib.request
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "web", "data")
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "data_cache", "s2tiles")
OUT = os.path.join(ROOT, "data_cache", "video", "nile_study_master_1080p.mp4")  # master, not committed
WEB = os.path.join(ROOT, "web", "media", "nile_study.mp4")  # ~23 MB two-pass encode served by GitHub Pages
TILE_URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"
W, H = 1920, 1080
FPS = 30
WATER, PRED, SAND, GREEN, INK, WHITE = (79, 179, 224), (255, 98, 176), (227, 181, 88), (143, 195, 91), (13, 28, 36), (240, 245, 247)
FONT = "/System/Library/Fonts/Avenir Next.ttc"
_fonts = {}


def font(size, w="demi"):
    idx = {"bold": 0, "demi": 2, "medium": 5, "regular": 7, "heavy": 8, "light": 10}[w]
    k = (size, idx)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT, size, index=idx)
    return _fonts[k]


def load(n):
    return json.load(open(os.path.join(DATA, n)))


S, T = load("site.json"), load("transient.json")
F64 = json.load(open(os.path.join(RES, "gpu", "vv_report_gpu_full_f64.json")))
F32 = json.load(open(os.path.join(RES, "gpu", "vv_report_gpu_full.json")))
ST75 = load("checks.json")["steady75"]  # mixed precision: 150 m donor + two 75 m legs, joined by build_web_data.py
GCI = json.load(open(os.path.join(RES, "gpu", "gci_assiut_mixed.json")))

# ------------------------------------------------------------------ geography
ML = S["lines"]["main"]
ML_S, ML_LON, ML_LAT = map(np.array, (ML["s_km"], ML["lon"], ML["lat"]))
CAM_LON, CAM_LAT = gaussian_filter1d(ML_LON, 6, mode="nearest"), gaussian_filter1d(ML_LAT, 6, mode="nearest")
DELTA = S["gt_main"][3]


def along(s, smooth=True):
    lo, la = (CAM_LON, CAM_LAT) if smooth else (ML_LON, ML_LAT)
    if s <= ML_S[-1]:
        return float(np.interp(s, ML_S, lo)), float(np.interp(s, ML_S, la))
    f = min(1.0, (s - ML_S[-1]) / (DELTA["km"] - ML_S[-1]))
    return lo[-1] + f * (DELTA["lon"] - lo[-1]), la[-1] + f * (DELTA["lat"] - la[-1])


def merc(lon, lat, z):
    n = 256 * 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    return x, y


# ------------------------------------------------------------------ tiles
_mem = OrderedDict()


def tile_path(z, x, y):
    return os.path.join(CACHE, str(z), str(x), f"{y}.jpg")


def fetch(z, x, y):
    p = tile_path(z, x, y)
    if os.path.exists(p):
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    req = urllib.request.Request(TILE_URL.format(z=z, x=x, y=y), headers={"User-Agent": "sofia-nile-video/1.0"})
    for _ in range(3):
        try:
            data = urllib.request.urlopen(req, timeout=30).read()
            open(p, "wb").write(data)
            return
        except Exception:
            pass
    Image.new("RGB", (256, 256), (20, 30, 36)).save(p)


def tile(z, x, y):
    k = (z, x, y)
    if k in _mem:
        _mem.move_to_end(k)
        return _mem[k]
    if not os.path.exists(tile_path(z, x, y)):
        fetch(z, x, y)
    im = Image.open(tile_path(z, x, y)).convert("RGB")
    _mem[k] = im
    if len(_mem) > 1800:
        _mem.popitem(last=False)
    return im


def view_tiles(lon, lat, zoom):
    z = int(min(14, max(3, round(zoom))))
    sc = 2 ** (zoom - z)
    cx, cy = merc(lon, lat, z)
    w, h = W / sc, H / sc
    x0, y0 = cx - w / 2, cy - h / 2
    return z, sc, x0, y0, [(z, tx, ty) for tx in range(int(x0 // 256), int((x0 + w) // 256) + 1)
                           for ty in range(int(y0 // 256), int((y0 + h) // 256) + 1)]


def render_map(lon, lat, zoom):
    z, sc, x0, y0, tl = view_tiles(lon, lat, zoom)
    tx0, ty0 = int(x0 // 256), int(y0 // 256)
    nx = max(t[1] for t in tl) - tx0 + 1
    ny = max(t[2] for t in tl) - ty0 + 1
    canvas = Image.new("RGB", (nx * 256, ny * 256))
    for (_, tx, ty) in tl:
        canvas.paste(tile(z, tx % (2 ** z), ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    ox, oy = x0 - tx0 * 256, y0 - ty0 * 256
    crop = canvas.crop((int(ox), int(oy), int(ox + W / sc) + 1, int(oy + H / sc) + 1))
    im = crop.resize((W, H), Image.BICUBIC)

    def proj(lo, la):
        px, py = merc(lo, la, z)
        return (px - x0) * sc, (py - y0) * sc
    return im, proj


# ------------------------------------------------------------------ drawing helpers
def grade(im, dark=0.0):
    a = np.asarray(im).astype(np.float32)
    a = np.clip((a - 128) * 1.12 + 128 + 6, 0, 255)
    if dark:
        a *= 1 - dark
    yy, xx = np.mgrid[0:H, 0:W]
    v = 1 - 0.38 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) ** 1.2
    a *= np.clip(v, 0.45, 1)[..., None]
    return Image.fromarray(a.astype(np.uint8))


_VIG = None


def vignette():
    global _VIG
    if _VIG is None:
        yy, xx = np.mgrid[0:H, 0:W]
        _VIG = np.clip(1 - 0.38 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) ** 1.2, 0.45, 1)[..., None].astype(np.float32)
    return _VIG


def fast_grade(im, dark=0.0):
    a = np.asarray(im).astype(np.float32)
    a = np.clip((a - 128) * 1.12 + 134, 0, 255) * vignette() * (1 - dark)
    return Image.fromarray(a.astype(np.uint8))


def panel(d, box, alpha=170, r=18):
    d.rounded_rectangle(box, r, fill=(10, 22, 30, alpha))


def text(d, xy, s, size, w="demi", fill=WHITE, anchor="la", alpha=255, shadow=True):
    f = font(size, w)
    if shadow:
        d.text((xy[0] + 2, xy[1] + 2), s, font=f, fill=(0, 0, 0, int(alpha * 0.6)), anchor=anchor)
    d.text(xy, s, font=f, fill=fill + (alpha,), anchor=anchor)


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def fade(t, a, b, fi=0.5, fo=0.5):
    """opacity 0..1 for an element visible between a and b seconds"""
    if t < a or t > b:
        return 0.0
    return min(1, (t - a) / fi if fi else 1, (b - t) / fo if fo else 1)


def overlay(base, draw_fn):
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_fn(d)
    return Image.alpha_composite(base.convert("RGBA"), ov).convert("RGB")


def marker_real(d, p, size=16, alpha=255, label=None):
    x, y = p
    d.rectangle((x - size, y - size, x + size, y + size), outline=WHITE + (alpha,), width=4)
    if label:
        text(d, (x + size + 12, y - 16), label, 30, "demi", alpha=alpha)


def marker_pred(d, p, r=13, alpha=255):
    x, y = p
    d.ellipse((x - r - 4, y - r - 4, x + r + 4, y + r + 4), fill=(255, 255, 255, int(alpha * 0.9)))
    d.ellipse((x - r, y - r, x + r, y + r), fill=PRED + (alpha,))


def star(d, p, r=26, alpha=255):
    x, y = p
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
    d.polygon(pts, fill=SAND + (alpha,), outline=(20, 20, 20, alpha))


def river_line(d, proj, color, width, s_max=None, alpha=255):
    s = ML_S if s_max is None else ML_S[ML_S <= s_max]
    pts = [proj(lo, la) for lo, la in zip(ML_LON[:len(s)], ML_LAT[:len(s)])]
    if len(pts) > 1:
        d.line(pts, fill=color + (alpha,), width=width, joint="curve")


def rise_color(r):
    if r >= 0:
        f = min(1, r / 4.5)
        return tuple(int(a + (b - a) * f) for a, b in zip((70, 130, 170), (110, 245, 255)))
    f = min(1, -r / 3)
    return tuple(int(a + (b - a) * f) for a, b in zip((60, 120, 160), (255, 140, 60)))


def river_rise(d, proj, rise, width):
    s = np.array(T["s_km"])
    r = np.interp(ML_S, s, np.array(rise), left=0, right=rise[-1])
    pts = [proj(lo, la) for lo, la in zip(ML_LON, ML_LAT)]
    for i in range(len(pts) - 1):
        d.line((pts[i], pts[i + 1]), fill=rise_color(r[i]) + (255,), width=width)


def lower_third(d, title, sub=None, alpha=255):
    panel(d, (70, H - 210, 70 + max(760, 26 * len(title)), H - 70), int(185 * alpha / 255))
    text(d, (105, H - 190), title, 46, "bold", alpha=alpha)
    if sub:
        text(d, (107, H - 128), sub, 28, "medium", fill=(200, 215, 222), alpha=alpha)


def chip(d, xy, label, color, alpha=255):
    f = font(26, "demi")
    w = d.textlength(label, font=f)
    x, y = xy
    d.rounded_rectangle((x, y, x + w + 34, y + 44), 22, fill=(10, 22, 30, int(alpha * 0.8)))
    d.ellipse((x + 12, y + 15, x + 26, y + 29), fill=color + (alpha,))
    d.text((x + 32, y + 6), label, font=f, fill=WHITE + (alpha,))


# ------------------------------------------------------------------ matplotlib scenes
def mpl_frames():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Avenir Next", "font.size": 20, "axes.edgecolor": "#3a5866", "axes.labelcolor": "#b8c9d0",
                         "xtick.color": "#b8c9d0", "ytick.color": "#b8c9d0", "text.color": "#f0f5f7", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#0d1c24", "axes.facecolor": "#0d1c24", "savefig.facecolor": "#0d1c24"})
    return plt


def fig_to_im(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((W, H))


# ------------------------------------------------------------------ scenes (each yields frames for its duration)
def sc_title(n):
    for i in range(n):
        t = i / FPS
        zoom = 5.6 + 0.9 * ease(t / (n / FPS))
        im, proj = render_map(31.6, 27.3, zoom)
        im = fast_grade(im, 0.25)

        def dr(d):
            a = int(255 * fade(t, 0.6, n / FPS, 1.0, 0.6))
            text(d, (110, 330), "Can physics alone find", 92, "bold", alpha=a)
            text(d, (110, 440), "the Nile's barrages?", 92, "bold", fill=WATER, alpha=a)
            b = int(255 * fade(t, 2.0, n / FPS, 1.0, 0.6))
            text(d, (114, 580), "A sealed blind test with a GPU shallow-water solver, 932 km from Aswan to Cairo", 34, "medium", fill=(210, 222, 228), alpha=b)
            text(d, (W - 60, H - 50), "Imagery: Sentinel-2 cloudless 2016 by EOX (CC BY 4.0), modified Copernicus Sentinel data", 20, "medium", fill=(190, 200, 205), anchor="rs", alpha=b)
        yield overlay(im, dr)


def sc_inspired(n):
    for i in range(n):
        t = i / FPS
        im, _ = render_map(31.2, 26.9, 5.2 + 0.4 * ease(t / (n / FPS)))
        im = fast_grade(im, 0.72)

        def dr(d):
            a = int(255 * fade(t, 0.3, n / FPS, 0.8, 0.6))
            text(d, (W // 2, 330), "INSPIRED BY FERMIONIQ'S SOFIA", 34, "demi", fill=WATER, anchor="mm", alpha=a)
            b = int(255 * fade(t, 0.9, n / FPS, 0.9, 0.6))
            text(d, (W // 2, 450), "From prompt to validated solver", 84, "bold", anchor="mm", alpha=b)
            c = int(255 * fade(t, 1.9, n / FPS, 0.9, 0.6))
            text(d, (W // 2, 580), "The same flow, applied to a real river: write the physics symbolically,", 32, "medium",
                 fill=(205, 218, 224), anchor="mm", alpha=c)
            text(d, (W // 2, 628), "generate the GPU code, prove it against exact solutions, then make a sealed prediction.", 32,
                 "medium", fill=(205, 218, 224), anchor="mm", alpha=c)
            e = int(255 * fade(t, 2.8, n / FPS, 0.9, 0.6))
            text(d, (W // 2, H - 90), "An independent project, not affiliated with Fermioniq.", 22, "medium",
                 fill=(170, 185, 192), anchor="mm", alpha=e)
        yield overlay(im, dr)


def sc_pipeline(n):
    steps = [("SymPy conservation law", "the shallow-water equations, written once, symbolically"),
             ("Generated NVIDIA Warp kernels", "hydrostatic reconstruction · HLL / Rusanov · MUSCL · SSP-RK2 · CUDA graphs"),
             ("9 automated verification gates", "exact solutions, manufactured solutions, adjoint gradients, throughput"),
             ("km 10–932: real terrain", "Copernicus GLO-90 + ESA WorldCover, channel-fitted 2-D strip"),
             ("A sealed blind test", "predict barrage sites, hash the answer, only then read where they really are")]
    for i in range(n):
        t = i / FPS
        im, _ = render_map(31.6, 27.3, 6.5 + 0.15 * t / (n / FPS))
        im = fast_grade(im, 0.55)

        def dr(d):
            text(d, (110, 120), "The Sofia-style flow", 40, "demi", fill=WATER, alpha=int(255 * fade(t, 0, 99, 0.4)))
            for k, (a, b) in enumerate(steps):
                al = int(255 * fade(t, 0.5 + k * 1.1, 99, 0.5))
                y = 210 + k * 150
                d.ellipse((110, y + 8, 150, y + 48), fill=WATER + (al,))
                text(d, (130, y + 28), str(k + 1), 24, "bold", fill=INK, anchor="mm", alpha=al, shadow=False)
                text(d, (180, y), a, 50, "bold", alpha=al)
                text(d, (182, y + 64), b, 28, "medium", fill=(190, 205, 212), alpha=al)
        yield overlay(im, dr)


def sc_verification(n):
    plt = mpl_frames()
    A = load("stoker.json")
    B = load("thacker.json")
    x = np.array(A["x"])
    n1, n2 = int(n * 0.36), int(n * 0.30)
    n3 = n - n1 - n2
    fig, ax = plt.subplots(figsize=(19.2, 10.8))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.78, bottom=0.12)
    le, = ax.plot([], [], color="#f0f5f7", lw=5, label="exact Riemann solution")
    lr, = ax.plot([], [], color="#ff62b0", lw=3, ls="--", label="Rusanov, 1st order")
    lh, = ax.plot([], [], color="#4fb3e0", lw=3.5, label="HLL + MUSCL, 2nd order (generated kernel)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.08); ax.set_xlabel("x (m)"); ax.set_ylabel("water depth h (m)")
    ax.legend(frameon=False, loc="upper right", fontsize=20)
    fig.text(0.08, 0.9, "Gate G3 · dam break with a shock, against the exact solution", fontsize=34, weight="bold")
    sub = fig.text(0.08, 0.84, "", fontsize=22, color="#b8c9d0")
    for i in range(n1):
        k = min(len(A["t"]) - 1, int(i / n1 * len(A["t"]) * 1.15))
        le.set_data(x, A["exact"][k]); lr.set_data(x, A["rusanov_o1"][k]); lh.set_data(x, A["hll_o2"][k])
        sub.set_text(f"t = {A['t'][k]:.3f} s · converges at order 1.00 (shocks cap every scheme at 1)")
        yield fig_to_im(fig)
    plt.close(fig)
    N = B["N"]
    sand = np.array([120, 100, 70]) / 255
    cmap = plt.get_cmap("Blues")
    fig = plt.figure(figsize=(19.2, 10.8))
    ax = fig.add_axes([0.30, 0.06, 0.40, 0.71]); ax.set_axis_off()
    fig.text(0.08, 0.9, "Gate G5 · a 2-D sloshing lake with moving shorelines (Thacker)", fontsize=34, weight="bold")
    sub = fig.text(0.08, 0.84, "", fontsize=22, color="#b8c9d0")
    fig.text(0.73, 0.5, "depth: blue\ndry bed: brown\nexact shoreline: pink\n\nfloat64, 1e-5 m film thresholds.\nPale specks outside the pink line\nare films of a few mm left by\nthe receding shore (wet/dry\nartefact at 128 x 128 cells).", fontsize=22, color="#b8c9d0", va="center")
    im0 = None
    for i in range(n2):
        k = int(i / n2 * len(B["t"])) % len(B["t"])
        h = np.frombuffer(base64.b64decode(B["h_u8_b64"][k]), np.uint8).reshape(N, N).astype(float)
        w = np.frombuffer(base64.b64decode(B["wet_exact_b64"][k]), np.uint8).reshape(N, N) > 0
        rgb = cmap(0.25 + 0.75 * h / 255)[..., :3]
        rgb[h == 0] = sand
        edge = w & ~(np.roll(w, 1, 0) & np.roll(w, -1, 0) & np.roll(w, 1, 1) & np.roll(w, -1, 1))
        rgb[edge] = np.array([255, 98, 176]) / 255
        rgb = np.transpose(rgb, (1, 0, 2))[::-1]
        if im0 is None:
            im0 = ax.imshow(rgb, interpolation="nearest")
        else:
            im0.set_data(rgb)
        mr = abs(B['mass_rel'][k])
        sub.set_text(f"t = {B['t'][k]:.2f} s · mass conserved to " + ("round-off (float64)" if mr < 1e-13 else f"{mr:.0e}") + " · water depth never negative")
        yield fig_to_im(fig)
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(19.2, 10.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.68, bottom=0.12, wspace=0.28)
    fig.text(0.07, 0.9, "On a Tesla T4: float32 hits a floor, float64 keeps converging", fontsize=34, weight="bold")
    fig.text(0.07, 0.83, "Same generated kernels, two precisions. Float64 passes all 8 graded gates.", fontsize=22, color="#b8c9d0")
    cases = [("G4_bump", "Flow over a bump", lambda g: (g["Ns"], g["rows"][1]["L1"])),
             ("G6_mms_order", "Manufactured solution", lambda g: (g["Ns"], g["rows"][2]["L1"])),
             ("G5_thacker", "Thacker wet/dry", lambda g: ([r["N"] for r in g["rows"]], [r["L1_h"] for r in g["rows"]]))]
    lines = []
    for ax, (k, nm, get) in zip(axs, cases):
        n32, e32 = get(F32["gates"][k]); n64, e64 = get(F64["gates"][k])
        a, = ax.loglog([], [], "o-", color="#ff62b0", lw=3, ms=9, label="float32")
        b, = ax.loglog([], [], "s-", color="#4fb3e0", lw=3, ms=9, label="float64")
        ax.set_xlim(min(n64) * 0.8, max(n64) * 1.25); ax.set_ylim(min(e64) * 0.5, max(max(e32), max(e64)) * 2)
        ax.set_title(f"{nm}\nfloat32 FAIL · float64 PASS", loc="left", fontsize=22)
        ax.set_xlabel("cells per side"); ax.legend(frameon=False, fontsize=18)
        ax.set_xticks(n64); ax.set_xticklabels([str(v) for v in n64]); ax.minorticks_off()
        lines.append((a, b, n32, e32, n64, e64))
    axs[0].set_ylabel("error (L1)")
    for i in range(n3):
        f = min(1, i / (n3 * 0.6))
        for a, b, n32, e32, n64, e64 in lines:
            m = max(1, int(round(f * len(n64))))
            a.set_data(n32[:m], e32[:m]); b.set_data(n64[:m], e64[:m])
        yield fig_to_im(fig)
    plt.close(fig)


def sc_seal(n):
    sh = S["seal"]["sha256"]
    for i in range(n):
        t = i / FPS
        lon, lat = along(0)
        im, _ = render_map(lon, lat, 7.0 + 1.0 * ease(t / (n / FPS)))
        im = fast_grade(im, 0.5)

        def dr(d):
            a = int(255 * fade(t, 0.2, 99, 0.5))
            text(d, (W / 2, 330), "Predictions sealed before the answer was read", 56, "bold", anchor="mm", alpha=a)
            shown = sh[:max(0, min(64, int((t - 0.8) * 30)))]
            text(d, (W / 2, 470), shown, 30, "medium", fill=SAND, anchor="mm", alpha=a)
            text(d, (W / 2, 540), "SHA-256 of predictions.json · " + S["seal"]["utc"][:16].replace("T", " ") + " UTC", 26, "medium", fill=(190, 205, 212), anchor="mm", alpha=a)
            b = int(255 * fade(t, 2.2, 99, 0.5))
            text(d, (W / 2, 680), "Parameters from the engineering literature, never tuned to the real sites", 32, "medium", anchor="mm", alpha=b)
        yield overlay(im, dr)


def flight_keys():
    """(time s, chainage km, zoom). Dwell + zoom-in at each real barrage."""
    k = [(0, 0, 9.6)]
    t = 2.0
    pred = {p["km"]: p for p in S["pred"]["macro_only"]}
    stops = [(54.0, "pred"), (158.4, "real"), (348.6, "real"), (529.4, "real"), (854.0, "pred"), (935.3, "real")]
    s0 = 0
    for s, kind in stops:
        dist = s - s0
        t += max(1.5, dist / 60)
        k.append((t, s, 9.8))
        if kind == "real":
            k.append((t + 1.4, s, 13.3)); k.append((t + 3.6, s, 13.3)); k.append((t + 5.0, s, 9.8)); t += 5.0
        else:
            k.append((t + 1.6, s, 10.4)); t += 1.6
        s0 = s
    return k, pred


def interp_keys(keys, t):
    for (t0, s0, z0), (t1, s1, z1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            f = ease((t - t0) / (t1 - t0)) if t1 > t0 else 1
            return s0 + (s1 - s0) * f, z0 + (z1 - z0) * f
    return keys[-1][1], keys[-1][2]


def sc_flight(n):
    keys, pred = flight_keys()
    total = keys[-1][0]
    gts = S["gt_main"]
    preds = S["pred"]["macro_only"]
    for i in range(n):
        t = i / FPS * total / (n / FPS)
        s, zoom = interp_keys(keys, t)
        lon, lat = along(s)
        im, proj = render_map(lon, lat, zoom)
        im = fast_grade(im, 0.05)

        def dr(d):
            wdt = 3 if zoom < 11 else 0
            if wdt:
                river_line(d, proj, (120, 220, 255), wdt, s_max=min(s, ML_S[-1]), alpha=140)
            for c in S["cities"]:
                if c["km"] is None:
                    continue
                p = proj(c["lon"], c["lat"])
                if -100 < p[0] < W + 100 and -100 < p[1] < H + 100 and zoom < 11.5:
                    d.ellipse((p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6), fill=WHITE + (230,))
                    text(d, (p[0] - 14, p[1]), c["name"], 30, "demi", anchor="rm")
            for p in preds:
                if s >= p["km"] - 40:
                    q = proj(p["lon"], p["lat"])
                    marker_pred(d, q, 11 if zoom < 11 else 16, int(255 * min(1, (s - p["km"] + 40) / 30)))
            for g in gts:
                if s >= g["km"] - 30:
                    q = proj(g["lon"], g["lat"])
                    marker_real(d, q, 14 if zoom < 11 else 30, int(255 * min(1, (s - g["km"] + 30) / 25)))
            near = min(gts, key=lambda g: abs(g["km"] - s))
            if abs(near["km"] - s) < 3 and zoom > 11.5:
                a = int(255 * min(1, (zoom - 11.5) / 1.2))
                pe = min(preds, key=lambda p: abs(p["km"] - near["km"]))
                err = abs(pe["km"] - near["km"])
                nm = near["site"].split(" (")[0]
                lower_third(d, f"{nm} barrage · built {near['built']}", f"nearest sealed prediction: {err:.1f} km away · {near['purpose']}", a)
            panel(d, (W - 420, 50, W - 60, 190), 170)
            text(d, (W - 390, 66), f"{min(s, 932):.0f} km", 54, "bold")
            text(d, (W - 390, 136), "downstream of Aswan", 26, "medium", fill=(200, 215, 222))
            chip(d, (70, 60), "real barrage (held out)", WHITE)
            chip(d, (70, 116), "sealed blind prediction", PRED)
        yield overlay(im, dr)


def sc_pools(n):
    ts = T["t_h"]
    rise = T["rise"]
    s_km = np.array(T["s_km"])
    pls = T["pools"]["ground_truth"]
    for i in range(n):
        t = i / FPS
        f = min(1, t / (n / FPS * 0.85))
        k = f * (len(ts) - 1)
        k0, k1 = int(math.floor(k)), min(len(ts) - 1, int(math.floor(k)) + 1)
        a = k - k0
        r_gt = (1 - a) * np.array(rise["ground_truth"][k0]) + a * np.array(rise["ground_truth"][k1])
        r_sm = (1 - a) * np.array(rise["sealed_macro"][k0]) + a * np.array(rise["sealed_macro"][k1])
        im, proj = render_map(34.3, 27.15, 7.5)
        im = fast_grade(im, 0.35)
        hours = ts[k0] + a * (ts[k1] - ts[k0])

        def dr(d):
            river_rise(d, proj, r_gt, 11)
            for g in S["gt_main"][:3]:
                marker_real(d, proj(g["lon"], g["lat"]), 11)
            text(d, (80, 70), "Closing the gates: four days of 2-D simulation", 50, "bold")
            text(d, (82, 140), f"t = {hours:4.0f} h · Q = 700 m³/s · 150 m grid · 5,847 × 27 cells", 30, "medium", fill=(200, 215, 222))
            # legend
            for j, (lab, rv) in enumerate([("+4 m pool", 4), ("natural", 0), ("−3 m below a barrage", -3)]):
                d.rectangle((84, 210 + j * 46, 124, 232 + j * 46), fill=rise_color(rv) + (255,))
                text(d, (138, 205 + j * 46), lab, 26, "medium")
            # inset long profile
            x0, y0, x1, y1 = 1010, 610, 1860, 1010
            panel(d, (x0 - 30, y0 - 70, x1 + 30, y1 + 40), 200)
            text(d, (x0, y0 - 58), "level vs natural river (m)", 26, "demi", fill=(200, 215, 222))
            lo_, hi_ = -3.3, 5.2
            X = lambda s: x0 + (s - s_km[0]) / (s_km[-1] - s_km[0]) * (x1 - x0)
            Y = lambda v: y1 - (v - lo_) / (hi_ - lo_) * (y1 - y0)
            d.line((x0, Y(0), x1, Y(0)), fill=(120, 140, 150, 255), width=1)
            for rr, col, wd in ((r_sm, PRED, 3), (r_gt, WATER, 4)):
                d.line([(X(s), Y(v)) for s, v in zip(s_km[::2], rr[::2])], fill=col + (255,), width=wd)
            text(d, (x0, y1 + 6), "Aswan", 22, "medium", fill=(180, 195, 200))
            text(d, (x1, y1 + 6), "Cairo", 22, "medium", fill=(180, 195, 200), anchor="ra")
            chip(d, (x0 + 360, y0 - 66), "real", WATER); chip(d, (x0 + 500, y0 - 66), "sealed", PRED)
            if t > n / FPS * 0.8:
                aa = int(255 * min(1, (t - n / FPS * 0.8) / 0.6))
                pp = ", ".join(f"{p['pool']:.2f} m (design {p['target']:.2f})" for p in pls)
                text(d, (84, 360), "Simulated pools after 96 h:", 28, "demi", alpha=aa)
                for j, p in enumerate(pls):
                    nm = ["Esna", "Nag Hammadi", "Assiut"][j]
                    text(d, (84, 402 + j * 40), f"{nm}  {p['pool']:.2f} m  (design {p['target']:.2f})", 26, "medium", fill=(210, 222, 228), alpha=aa)
        yield overlay(im, dr)


def sc_score(n):
    v = S["variants"]["macro_only"]
    gts, preds = S["gt_main"], S["pred"]["macro_only"]
    for i in range(n):
        t = i / FPS
        im, proj = render_map(31.75, 27.25, 7.55 + 0.1 * t / (n / FPS))
        im = fast_grade(im, 0.45)

        def dr(d):
            for g, p in zip(gts, preds):
                a = int(255 * fade(t, 0.3, 99, 0.5))
                d.line((proj(g["lon"], g["lat"]), proj(p["lon"], p["lat"])), fill=SAND + (a,), width=4)
                marker_real(d, proj(g["lon"], g["lat"]), 12, a)
                marker_pred(d, proj(p["lon"], p["lat"]), 10, a)
            panel(d, (70, 70, 820, 1010), 200)
            text(d, (110, 100), "The blind score", 44, "bold")
            stats = [("2 of 4", "real barrages within 10 km", WATER), (f"{v['mean_km']} km", "mean siting error", WHITE),
                     ("143.5 km", "median error of random sites", (180, 195, 200)), (f"p = {v['p_uniform']:.3f}", "versus random siting", GREEN),
                     (f"p = {v['p_regular']:.3f}", "versus regular spacing: not convincing", SAND)]
            for j, (big, small, col) in enumerate(stats):
                a = int(255 * fade(t, 0.6 + j * 0.7, 99, 0.5))
                text(d, (110, 190 + j * 155), big, 66, "bold", fill=col, alpha=a)
                text(d, (112, 270 + j * 155), small, 28, "medium", fill=(200, 215, 222), alpha=a)
            b = int(255 * fade(t, 4.6, 99, 0.6))
            text(d, (W - 80, H - 150), "Nag Hammadi 5.4 km · Assiut 8.6 km", 34, "demi", anchor="ra", alpha=b)
            text(d, (W - 80, H - 100), "Missed: Esna by 104 km, the Delta barrage by 81 km", 30, "medium", fill=SAND, anchor="ra", alpha=b)
        yield overlay(im, dr)


def sc_forecast(n):
    ph = S["posthoc"]["given_real"]["sites"][0]
    sim = ST75["scenarios"]["gt_plus_speculative"]["command_area_sim_km2"] - ST75["scenarios"]["ground_truth"]["command_area_sim_km2"]
    s_from = 600.0
    for i in range(n):
        t = i / FPS
        f = ease(min(1, t / (n / FPS * 0.55)))
        s = s_from + (ph["chainage_km"] - s_from) * f
        zoom = 8.6 + (12.6 - 8.6) * ease(max(0, (t - n / FPS * 0.35) / (n / FPS * 0.4)))
        lon0, lat0 = along(s)
        if f >= 1:
            lon0, lat0 = lon0 + (ph["lon"] - lon0) * min(1, (t - n / FPS * 0.55) / 1.0), lat0 + (ph["lat"] - lat0) * min(1, (t - n / FPS * 0.55) / 1.0)
        im, proj = render_map(lon0, lat0, zoom)
        im = fast_grade(im, 0.1)

        def dr(d):
            p = proj(ph["lon"], ph["lat"])
            star(d, p, 30 if zoom > 11 else 22)
            text(d, (80, 70), "A forecast: where should a fifth barrage go?", 48, "bold")
            text(d, (82, 138), "Post hoc, after unblinding: given the four real barrages, the frozen objective's best next site", 28, "medium", fill=(200, 215, 222))
            a = int(255 * fade(t, n / FPS * 0.6, 99, 0.6))
            panel(d, (W - 900, H - 400, W - 70, H - 80), int(200 * a / 255))
            text(d, (W - 860, H - 370), f"{ph['chainage_km']:.0f} km · {ph['lat']:.3f} N, {ph['lon']:.3f} E", 34, "bold", alpha=a)
            text(d, (W - 860, H - 300), f"+{ph['gain_km2']:.0f} km² gravity command (objective)", 32, "demi", fill=SAND, alpha=a)
            text(d, (W - 860, H - 248), f"+{sim:.0f} km² in the 2-D simulation", 32, "demi", fill=WATER, alpha=a)
            text(d, (W - 860, H - 186), f"{ph['nearest_known_km']:.0f} km from the nearest barrage, in the Assiut–Delta gap", 26, "medium", fill=(200, 215, 222), alpha=a)
            text(d, (W - 860, H - 146), "A prediction of the model, not a finding. Not sealed.", 26, "medium", fill=(200, 215, 222), alpha=a)
        yield overlay(im, dr)


def sc_gpu(n):
    plt = mpl_frames()
    sc = ST75["scenarios"]
    fig = plt.figure(figsize=(19.2, 10.8))
    fig.text(0.06, 0.9, "On the GPU: the whole river at 75 m", fontsize=40, weight="bold")
    q = GCI["gci_pool"]
    stats = [(f"{ST75['cell_updates_per_s'] / 1e6:.0f} M", f"cell updates / s, this run, one T4, mixed precision"), ("8 / 8", "graded verification gates, float64 and mixed precision"),
             ("0.62 M × 5", f"cells × 5 scenarios, {ST75['hours']:.0f} h after a 150 m warm start"), (f"{abs(q['f_fine'] - q['f_medium']) * 1000:.1f} mm", "pool level, 75 m vs 53 m grid (Assiut reach)")]
    for j, (a, b) in enumerate(stats):
        fig.text(0.06, 0.74 - j * 0.155, a, fontsize=52, weight="bold", color=["#4fb3e0", "#8fc35b", "#f0f5f7", "#e3b558"][j])
        fig.text(0.06, 0.70 - j * 0.155, b, fontsize=20, color="#b8c9d0")
    ax = fig.add_axes([0.56, 0.18, 0.40, 0.6])
    names = {"natural": ("natural", "#f0f5f7"), "ground_truth": ("real barrages", "#4fb3e0"), "sealed_macro": ("sealed", "#ff62b0"), "gt_plus_speculative": ("real + forecast", "#e3b558")}
    ls = {}
    for k, (lab, c) in names.items():
        ls[k], = ax.plot([], [], color=c, lw=3.5, label=lab)
    T = ST75["hours"]; t1 = ST75["legs"][0]["hours"]
    ax.axhline(1, color="#8fc35b", ls="--", lw=2); ax.text(T * 0.02, 1.35, "1 % steady criterion", ha="left", color="#8fc35b", fontsize=18)
    ax.axvline(t1, color="#7d8f97", ls=":", lw=1.5); ax.text(t1 - 6, 15, "restart", ha="right", color="#7d8f97", fontsize=15)
    ax.set_xlim(0, T * 1.01); ax.set_ylim(0, 16); ax.set_xlabel("simulated hours at 75 m"); ax.set_ylabel("|inflow − outflow| / inflow (%)")
    ax.legend(frameon=False, fontsize=17, loc="upper right")
    bal = [ST75["scenarios"][k]["steady_hist"][-1]["balance_rel"] * 100 for k in ST75["scenarios"]]
    fig.text(0.56, 0.84, "Steady: inflow = outflow within 1 %", fontsize=28, weight="bold", color="#8fc35b")
    fig.text(0.56, 0.80, f"Every scenario ends at {min(bal):.1f}–{max(bal):.1f} %; water balance audited to {max(abs(ST75['scenarios'][k]['steady_hist'][-1]['closure_rel']) for k in ST75['scenarios']):.0e}.", fontsize=19, color="#b8c9d0")
    for i in range(n):
        f = min(1, i / (n * 0.6))
        for k in names:
            h = sc[k]["steady_hist"]
            m = max(1, int(round(f * len(h))))
            ls[k].set_data([p["t_h"] for p in h[:m]], [100 * p["balance_rel"] for p in h[:m]])
        yield fig_to_im(fig)
    plt.close(fig)


def sc_end(n):
    for i in range(n):
        t = i / FPS
        lon, lat = along(910)
        im, _ = render_map(lon, lat, 8.2 - 1.6 * ease(t / (n / FPS)))
        im = fast_grade(im, 0.55)

        def dr(d):
            a = int(255 * fade(t, 0.3, 99, 0.6))
            text(d, (W / 2, 330), "Verified solver. Sealed test. Every miss reported.", 58, "bold", anchor="mm", alpha=a)
            text(d, (W / 2, 450), "github.com/xryptowolfe/nile-barrage-sofia", 40, "demi", fill=WATER, anchor="mm", alpha=a)
            text(d, (W / 2, 510), "xryptowolfe.github.io/nile-barrage-sofia", 34, "medium", fill=(210, 222, 228), anchor="mm", alpha=a)
            b = int(255 * fade(t, 1.2, 99, 0.6))
            cr = ["Satellite imagery: Sentinel-2 cloudless 2016 by EOX IT Services GmbH (s2maps.eu), CC BY 4.0, contains modified Copernicus Sentinel data 2016",
                  "Terrain: Copernicus GLO-90 DEM © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 · Land cover: ESA WorldCover 2021, CC BY 4.0",
                  "Barrage locations: © OpenStreetMap contributors, ODbL · Solver: NVIDIA Warp · Inspired by Fermioniq's Sofia workflow (independent reimplementation)"]
            for j, c in enumerate(cr):
                text(d, (W / 2, 820 + j * 42), c, 22, "medium", fill=(185, 198, 204), anchor="mm", alpha=b)
        yield overlay(im, dr)


SCENES = [("inspired", sc_inspired, 6), ("title", sc_title, 6), ("pipeline", sc_pipeline, 8), ("verification", sc_verification, 19), ("seal", sc_seal, 5),
          ("flight", sc_flight, None), ("pools", sc_pools, 16), ("score", sc_score, 9), ("forecast", sc_forecast, 12),
          ("gpu", sc_gpu, 9), ("end", sc_end, 8)]


def scene_len(name, sec):
    if name == "flight":
        return int(flight_keys()[0][-1][0] * FPS)
    return int(sec * FPS)


# ------------------------------------------------------------------ prefetch
def prefetch():
    need = set()
    for name, fn, sec in SCENES:
        n = scene_len(name, sec)
        if name == "flight":
            keys, _ = flight_keys()
            total = keys[-1][0]
            for i in range(0, n, 2):
                s, z = interp_keys(keys, i / FPS * total / (n / FPS))
                need.update(view_tiles(*along(s), z)[4])
        elif name in ("title",):
            for i in range(0, n, 10):
                need.update(view_tiles(31.6, 27.3, 5.6 + 0.9 * ease(i / n))[4])
        elif name == "pipeline":
            for zz in (6.5, 6.65):
                need.update(view_tiles(31.6, 27.3, zz)[4])
        elif name in ("pools", "score"):
            for zz in (7.55, 7.65):
                need.update(view_tiles(31.75, 27.25, zz)[4])
            need.update(view_tiles(34.3, 27.15, 7.5)[4])
        elif name == "seal":
            for i in range(0, n, 10):
                need.update(view_tiles(*along(0), 7.0 + ease(i / n))[4])
        elif name == "end":
            for i in range(0, n, 10):
                need.update(view_tiles(*along(910), 8.2 - 1.6 * ease(i / n))[4])
        elif name == "forecast":
            ph = S["posthoc"]["given_real"]["sites"][0]
            for i in range(0, n, 3):
                t = i / FPS
                f = ease(min(1, t / (n / FPS * 0.55)))
                s = 600 + (ph["chainage_km"] - 600) * f
                z = 8.6 + 4.0 * ease(max(0, (t - n / FPS * 0.35) / (n / FPS * 0.4)))
                need.update(view_tiles(*along(s), z)[4])
                need.update(view_tiles(ph["lon"], ph["lat"], z)[4])
    need = {(z, x % (2 ** z), y) for z, x, y in need}
    todo = [k for k in need if not os.path.exists(tile_path(*k))]
    print(f"tiles needed {len(need)}, to download {len(todo)}", flush=True)
    with cf.ThreadPoolExecutor(6) as ex:
        for j, _ in enumerate(ex.map(lambda k: fetch(*k), todo)):
            if j % 200 == 0:
                print("  ", j, flush=True)


def main():
    global FPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", default=None, help="scene name: write sample PNG frames instead of the video")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--prefetch-only", action="store_true")
    a = ap.parse_args()
    FPS = a.fps
    prefetch()
    if a.prefetch_only:
        return
    if a.preview:
        outd = os.path.join(ROOT, "data_cache", "video_preview")
        os.makedirs(outd, exist_ok=True)
        for name, fn, sec in SCENES:
            if name != a.preview:
                continue
            n = scene_len(name, sec)
            picks = set(int(n * q) for q in (0.05, 0.35, 0.65, 0.95))
            for i, fr in enumerate(fn(n)):
                if i in picks:
                    p = os.path.join(outd, f"{name}_{i:04d}.jpg"); fr.save(p, quality=85); print(p)
        return
    import imageio_ffmpeg
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    wr = imageio_ffmpeg.write_frames(OUT, (W, H), fps=FPS, codec="libx264", quality=None, macro_block_size=8,
                                     output_params=["-crf", "21", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    wr.send(None)
    prev = None
    count = 0
    for name, fn, sec in SCENES:
        n = scene_len(name, sec)
        print(name, n, "frames", flush=True)
        first = True
        for fr in fn(n):
            if first and prev is not None:  # 0.4 s cross-fade between scenes
                for j in range(int(0.4 * FPS)):
                    wr.send(np.asarray(Image.blend(prev, fr, (j + 1) / (0.4 * FPS + 1))).tobytes()); count += 1
            first = False
            wr.send(np.asarray(fr).tobytes()); count += 1
            prev = fr
    wr.close()
    print(OUT, count, "frames", round(count / FPS, 1), "s", os.path.getsize(OUT) // 1024, "KB")
    import subprocess
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    import make_music  # original synthesized score, cued to the scene boundaries
    secs, total = make_music.sections_from_video()
    wav = make_music.score(secs, total, make_music.WAV)
    muxed = OUT.replace(".mp4", "_mux.mp4")
    subprocess.run([ff, "-y", "-v", "error", "-i", OUT, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", muxed], check=True)
    os.replace(muxed, OUT)
    os.makedirs(os.path.dirname(WEB), exist_ok=True)
    tmp = os.path.join(os.path.dirname(OUT), "pass")
    common = ["-vf", "scale=1920:1080", "-c:v", "libx264", "-b:v", "1350k", "-preset", "slow", "-passlogfile", tmp]
    subprocess.run([ff, "-y", "-v", "error", "-i", OUT, *common, "-pass", "1", "-an", "-f", "mp4", os.devnull], check=True)
    subprocess.run([ff, "-y", "-v", "error", "-i", OUT, *common, "-pass", "2", "-maxrate", "2500k", "-bufsize", "4000k", "-c:a", "aac", "-b:a", "128k",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", WEB], check=True)
    subprocess.run([ff, "-y", "-v", "error", "-ss", "10.5", "-i", OUT, "-frames:v", "1", "-vf", "scale=1280:-2", "-q:v", "3",
                    WEB.replace(".mp4", "_poster.jpg")], check=True)
    print(WEB, os.path.getsize(WEB) // 1024, "KB")


if __name__ == "__main__":
    sys.exit(main())
