"""Render the simulations as GIF / PNG for the GitHub README (docs/media/), from the built web data
(run scripts/build_web_data.py first). Colours follow web/index.html."""
import base64
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "web", "data")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "docs", "media")
INK, MUTED, RULE, WATER, PRED, SAND, GREEN = "#13242e", "#566770", "#d9e0e3", "#0b6e99", "#c8106f", "#b07a12", "#4d7c2a"
RAMP = LinearSegmentedColormap.from_list("w", np.array([[239, 246, 250], [158, 202, 225], [66, 146, 198], [8, 81, 156], [8, 40, 90]]) / 255)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})


def load(n):
    return json.load(open(os.path.join(DATA, n)))


def save(anim, name, fps):
    p = os.path.join(OUT, name)
    anim.save(p, writer=PillowWriter(fps=fps), dpi=80)
    print(p, os.path.getsize(p) // 1024, "KB")


def nile_pools():
    T, S = load("transient.json"), load("site.json")
    s = np.array(T["s_km"])
    scen = [("ground_truth", "Real barrages (Esna, Nag Hammadi, Assiut)", WATER, "-"),
            ("sealed_macro", "Sealed blind prediction", PRED, "-"),
            ("gt_plus_speculative", "Real + forecast 5th site (830 km)", SAND, "--")]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.17)
    top = max(max(max(f) for f in T["rise"][k]) for k, *_ in scen) * 1.12
    bot = min(min(min(f) for f in T["rise"][k]) for k, *_ in scen) - 0.3
    ax.axhline(0, color=MUTED, lw=0.6)
    for c in [c for c in S["cities"] if c.get("km") is not None and c["km"] <= s[-1]]:
        ax.axvline(c["km"], color=RULE, lw=0.6, zorder=0)
        ax.text(c["km"], top * 0.985, c["name"], rotation=90, va="top", ha="right", fontsize=7.5, color=MUTED)
    for g in S["gt_main"]:
        ax.plot([g["km"]], [bot], marker="^", ms=9, color=WATER, clip_on=False)
    for p in S["pred"]["macro_only"]:
        ax.plot([p["km"]], [bot], marker="v", ms=8, color=PRED, clip_on=False, alpha=0.85)
    lines = [ax.plot([], [], color=c, ls=ls, lw=2, label=lab)[0] for _, lab, c, ls in scen]
    ax.set_xlim(0, s[-1]); ax.set_ylim(bot, top)
    ax.set_xlabel("Distance downstream of Aswan (km)   ▲ real barrage   ▼ sealed prediction")
    ax.set_ylabel("Level vs natural river (m)")
    fig.text(0.98, 0.015, "Below each barrage the river runs low while the pool upstream is still filling.", ha="right", fontsize=8, color=MUTED)
    fig.legend(handles=lines, loc="upper left", bbox_to_anchor=(0.065, 0.91), ncol=3, frameon=False, fontsize=9)
    title = fig.text(0.07, 0.94, "", fontsize=12, weight="bold")

    def draw(i):
        for ln, (k, *_) in zip(lines, scen):
            ln.set_data(s, T["rise"][k][i])
        title.set_text(f"2-D shallow-water simulation, Nile km 10–932 at 150 m · gates closed for {T['t_h'][i]:.0f} h")
        return lines
    frames = list(range(len(T["t_h"]))) + [len(T["t_h"]) - 1] * 8
    save(FuncAnimation(fig, draw, frames=frames), "nile_pools.gif", 6)
    plt.close(fig)


def stoker():
    A = load("stoker.json")
    x = np.array(A["x"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.15)
    le, = ax.plot([], [], color=INK, lw=2.6, label="exact Riemann solution")
    lr, = ax.plot([], [], color=PRED, lw=1.6, ls="--", label="Rusanov, 1st order")
    lh, = ax.plot([], [], color=WATER, lw=1.8, label="HLL + MUSCL, 2nd order")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.08); ax.set_xlabel("x (m)"); ax.set_ylabel("depth h (m)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    title = fig.text(0.11, 0.93, "", fontsize=11, weight="bold")

    def draw(i):
        le.set_data(x, A["exact"][i]); lr.set_data(x, A["rusanov_o1"][i]); lh.set_data(x, A["hll_o2"][i])
        title.set_text(f"Gate G3 · Stoker dam break (wet bed, shock) · t = {A['t'][i]:.3f} s")
        return le, lr, lh
    save(FuncAnimation(fig, draw, frames=list(range(len(A["t"]))) + [len(A["t"]) - 1] * 6), "stoker_dambreak.gif", 10)
    plt.close(fig)


def thacker():
    A = load("thacker.json")
    N = A["N"]
    fig, ax = plt.subplots(figsize=(4.6, 5.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.1)
    ax.set_axis_off()
    sand = np.array([222, 203, 160]) / 255

    def frame(i):
        h = np.frombuffer(base64.b64decode(A["h_u8_b64"][i]), np.uint8).reshape(N, N).astype(float)
        w = np.frombuffer(base64.b64decode(A["wet_exact_b64"][i]), np.uint8).reshape(N, N) > 0
        rgb = RAMP(h / 255)[..., :3]
        rgb[h == 0] = sand
        edge = w & ~(np.roll(w, 1, 0) & np.roll(w, -1, 0) & np.roll(w, 1, 1) & np.roll(w, -1, 1))
        rgb[edge] = np.array([200, 16, 111]) / 255
        return np.transpose(rgb, (1, 0, 2))[::-1]
    im = ax.imshow(frame(0), interpolation="nearest")
    title = fig.text(0.04, 0.93, "", fontsize=11, weight="bold")
    sub = fig.text(0.04, 0.03, "", fontsize=9, color=MUTED)
    fig.text(0.04, 0.885, "depth (blue) · dry bed (sand) · exact shoreline (pink)", fontsize=8.5, color=MUTED)

    def draw(i):
        im.set_data(frame(i))
        title.set_text(f"Gate G5 · Thacker 2-D wet/dry · t = {A['t'][i]:.2f} s")
        sub.set_text(f"L1 error {A['L1'][i]:.2e} m · mass drift {A['mass_rel'][i]:.0e}")
        return (im,)
    save(FuncAnimation(fig, draw, frames=len(A["t"])), "thacker_wetdry.gif", 8)
    plt.close(fig)


def siting_map():
    S = load("site.json")
    fig, ax = plt.subplots(figsize=(6.0, 7.2))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.9, bottom=0.07)
    for k, L in S["lines"].items():
        ax.plot(L["lon"], L["lat"], color=WATER, lw=2.2 if k == "main" else 1.4, alpha=0.8, zorder=1)
    for c in S["cities"]:
        ax.plot(c["lon"], c["lat"], "o", ms=3, color=MUTED, zorder=2)
        ax.text(c["lon"] - 0.08, c["lat"], c["name"], fontsize=7.5, color=MUTED, ha="right", va="center")
    for g in S["gt_main"] + S["gt_branch"]:
        ax.plot(g["lon"], g["lat"], "s", ms=9, mfc="none", mec=INK, mew=1.8, zorder=3)
    for p in S["pred"]["macro_only"]:
        ax.plot(p["lon"], p["lat"], "o", ms=7, color=PRED, zorder=4)
    gr = S["posthoc"]["given_real"]["sites"][0]
    lon, lat = (gr.get("lon"), gr.get("lat")) if isinstance(gr, dict) else (None, None)
    if lon is not None:
        ax.plot(lon, lat, "*", ms=15, color=SAND, mec=INK, mew=0.6, zorder=5)
    ax.plot([], [], "s", mfc="none", mec=INK, mew=1.8, label="real barrage (held out)")
    ax.plot([], [], "o", color=PRED, label="sealed blind prediction")
    ax.plot([], [], "*", ms=12, color=SAND, mec=INK, mew=0.6, label="forecast 5th site (post hoc)")
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax.set_xlim(29.3, 33.3)
    ax.set_aspect(1 / np.cos(np.radians(27.5)))
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    v = S["variants"]["macro_only"]
    fig.text(0.13, 0.95, "Sealed blind test: Aswan → Delta", fontsize=12, weight="bold")
    fig.text(0.13, 0.92, f"mean error {v['mean_km']} km · 2/4 within 10 km · p = {v['p_uniform']} vs random",
             fontsize=9, color=MUTED)
    p = os.path.join(OUT, "siting_map.png"); fig.savefig(p, dpi=110); plt.close(fig); print(p)


def verification():
    f32 = json.load(open(os.path.join(RES, "gpu", "vv_report_gpu_full.json")))["gates"]
    f64 = json.load(open(os.path.join(RES, "gpu", "vv_report_gpu_full_f64.json")))["gates"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.15, wspace=0.3)
    cases = [("G4_bump", "G4 · flow over a bump", lambda g: (g["Ns"], g["rows"][1]["L1"]), 2),
             ("G6_mms_order", "G6 · manufactured solution (MC)", lambda g: (g["Ns"], g["rows"][2]["L1"]), 2),
             ("G5_thacker", "G5 · Thacker wet/dry", lambda g: ([r["N"] for r in g["rows"]], [r["L1_h"] for r in g["rows"]]), 1)]
    for ax, (k, name, get, order) in zip(axs, cases):
        n32, e32 = get(f32[k]); n64, e64 = get(f64[k])
        ax.loglog(n32, e32, "o-", color=PRED, lw=1.8, label="float32, 1 mm film")
        ax.loglog(n64, e64, "s-", color=WATER, lw=1.8, label="float64" + (", 0.01 mm film" if k == "G5_thacker" else ""))
        n = np.array(n64, float)
        ax.loglog(n, e64[0] * (n / n[0]) ** -order, ":", color=MUTED, lw=1, label=f"slope −{order}")
        ax.set_title(f"{name}\n{f32[k]['status']} → {f64[k]['status']}", fontsize=9.5, loc="left")
        ax.set_xlabel("cells per side"); ax.legend(frameon=False, fontsize=7.5)
        ax.set_xticks(n64); ax.set_xticklabels([str(int(v)) for v in n64]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].set_ylabel("L1 error")
    fig.text(0.06, 0.93, "Tesla T4, full verification level: float32 round-off floor vs float64 build of the same generated kernels",
             fontsize=11, weight="bold")
    p = os.path.join(OUT, "verification_t4.png"); fig.savefig(p, dpi=100); plt.close(fig); print(p)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    nile_pools(); stoker(); thacker(); siting_map(); verification()
