"""Original cinematic score for the study film, synthesized in code (no samples, no third-party music).

Epic-trailer style in D minor, 96 bpm, progression i-VI-III-VII (Dm-Bb-F-C), one chord per two bars,
resolving to D major on the closing credits. Layers: low drone, "choir" (formant-filtered saw stacks),
string ostinato, brass chords, a heroic brass theme, taiko-style drums, timpani roll, braam hits and
cymbal swells. Each layer is switched per film scene from make_video.SCENES, so the cues stay in sync
if the edit changes.

    python scripts/make_music.py            # writes data_cache/video/score.wav
"""
import os
import sys
import wave

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 44100
BPM = 96
BEAT = 60.0 / BPM
CHORD = 8 * BEAT  # 5 s, two bars
CHORDS = [[50, 53, 57, 62], [46, 50, 53, 58], [45, 48, 53, 57], [43, 48, 52, 55]]  # Dm Bb F C
ROOTS = [38, 34, 41, 36]
FINAL = [38, 50, 54, 57, 62, 66]  # D major (Picardy third) for the credits
FINAL_ROOT = 38
# heroic theme: (beat, midi, beats) per chord
THEME = [[(0, 69, 3), (3, 74, 1), (4, 76, 2), (6, 77, 2)],
         [(0, 74, 4), (4, 72, 2), (6, 70, 2)],
         [(0, 69, 3), (3, 72, 1), (4, 77, 3), (7, 76, 1)],
         [(0, 76, 4), (4, 74, 2), (6, 72, 2)]]
LAYERS = ["drone", "choir", "strings", "brass", "theme", "drums"]
LEVELS = {"inspired":     (.80, .45, .00, .00, .00, .00),
          "title":        (.90, .70, .00, .25, .00, .00),
          "pipeline":     (.70, .45, .45, .25, .00, .00),
          "verification": (.70, .50, .70, .40, .00, .35),
          "seal":         (.90, .65, .25, .00, .00, .00),
          "flight":       (.80, .90, 1.0, .90, 1.0, 1.0),
          "pools":        (.70, .85, .75, .55, .00, .40),
          "score":        (.85, .80, .40, .60, .00, .00),
          "forecast":     (.70, .60, .80, .45, .00, .45),
          "gpu":          (.75, .70, .95, .80, .55, .85),
          "end":          (.90, .90, .20, .90, .70, .00)}
HITS = {"title": 0.8, "flight": 1.0, "score": 0.7, "end": 0.9}  # braam + boom at section starts


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def lp(x, f, order=2):
    return sosfilt(butter(order, min(f, SR * 0.45), "low", fs=SR, output="sos"), x)


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)


def saw(f, n, rng, vib=0.0, vib_hz=5.0):
    t = np.arange(n) / SR
    ph = np.cumsum(f * (1 + vib * np.sin(2 * np.pi * vib_hz * t + rng.uniform(0, 6)))) / SR + rng.uniform(0, 1)
    return 2 * (ph % 1.0) - 1


def env(n, a, r, curve=2.0):
    e = np.ones(n)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    if na:
        e[:na] = np.linspace(0, 1, na) ** curve
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr) ** 1.5
    return e


def sections_from_video():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_video as mv
    out, f = [], 0
    xf = int(0.4 * mv.FPS)
    for k, (name, _fn, sec) in enumerate(mv.SCENES):
        n = mv.scene_len(name, sec)
        start = f
        f += n + (xf if k else 0)
        out.append((name, start / mv.FPS))
    return out, f / mv.FPS


def level_curves(sections, t):
    idx = np.searchsorted([s for _, s in sections], t, side="right") - 1
    lv = np.array([LEVELS[sections[i][0]] for i in range(len(sections))])[idx]
    k = int(1.0 * SR)
    win = np.hanning(k); win /= win.sum()
    return {name: fftconvolve(np.pad(lv[:, j], (k, k), mode="edge"), win, "same")[k:-k] for j, name in enumerate(LAYERS)}


def add(buf, s, x, pan=0.5):
    n = min(len(x), len(buf) - s)
    if n <= 0 or s < 0:
        return
    buf[s:s + n, 0] += x[:n] * np.sqrt(1 - pan)
    buf[s:s + n, 1] += x[:n] * np.sqrt(pan)


def chord_plan(sections, total):
    """(start_s, end_s, notes, root, idx): the Dm-Bb-F-C grid, then D major from the credits to the end."""
    end_start = dict(sections).get("end", total)
    end_start = round(end_start / BEAT) * BEAT
    plan, c = [], 0
    while c * CHORD < end_start - 0.5:
        plan.append((c * CHORD, min((c + 1) * CHORD, end_start), CHORDS[c % 4], ROOTS[c % 4], c % 4))
        c += 1
    plan.append((end_start, total, FINAL, FINAL_ROOT, None))
    return plan


def score(sections, total, path):
    rng = np.random.default_rng(11)
    N = int(total * SR)
    t = np.arange(N) / SR
    L = level_curves(sections, t)
    wet = np.zeros((N, 2))   # goes through the hall reverb
    dry = np.zeros((N, 2))   # drums and booms
    plan = chord_plan(sections, total)

    for (a, b, notes, root, ci) in plan:
        s = int(a * SR); n = int((b - a) * SR); tail = int(2.0 * SR)
        last = ci is None
        nn = min(N - s, n + (0 if last else tail))
        rel = 2.0 if not last else min(5.0, nn / SR)
        # low drone: root in two octaves, slow swell
        dr = sum(lp(saw(hz(root - 12 + o), nn, rng, 0.002, 0.2), 380) for o in (0, 12)) * 0.5
        dr *= env(nn, 1.5, rel) * L["drone"][s:s + nn]
        add(wet, s, 0.30 * dr, 0.5)
        # choir "aah": saw stacks through three formant bands, gentle vibrato
        for ch, pan in ((0, 0.25), (1, 0.75)):
            v = sum(saw(hz(m) * (1 + 0.003 * (ch - 0.5)), nn, rng, 0.006, 5.2) for m in notes) / len(notes)
            vo = 1.0 * bp(v, 600, 850) + 0.6 * bp(v, 1000, 1300) + 0.25 * bp(v, 2500, 3100)
            vo *= env(nn, 1.8, rel) * L["choir"][s:s + nn]
            add(wet, s, 0.55 * vo, pan)
        # brass chords: low saws, filter opens with the swell
        bn = min(N - s, n + (0 if last else int(0.8 * SR)))
        br = sum(saw(hz(m - 12), bn, rng, 0.003, 4.5) for m in notes[:4]) / 4
        e = env(bn, 0.9, 0.8 if not last else min(5.0, bn / SR))
        br = lp(br, 700) * (1 - e) + lp(br, 2200) * e
        br *= e * L["brass"][s:s + bn]
        add(wet, s, 0.42 * br, 0.5)
        if not last:
            # string ostinato: 16ths on root / octave / fifth, accented on the beat
            pattern = [0, 12, 7, 12, 0, 12, 7, 15]
            step = BEAT / 4
            for i in range(int((b - a) / step)):
                st = s + int(i * step * SR)
                if st >= N:
                    break
                lvl = L["strings"][st]
                if lvl < 0.02:
                    continue
                m = root + 24 + pattern[i % 8]
                pn = int(step * 1.6 * SR)
                ee = env(pn, 0.008, step * 0.9, 1.0)
                acc = 1.0 if i % 4 == 0 else 0.62
                add(wet, st, 0.085 * acc * lvl * lp(saw(hz(m), pn, rng), 2600) * ee, 0.3 + 0.4 * (i % 2))
                add(wet, st, 0.05 * acc * lvl * lp(saw(hz(m - 12), pn, rng), 1500) * ee, 0.5)
            # heroic theme (trumpet line over horns an octave down)
            for (bt, m, du) in THEME[ci]:
                st = s + int(bt * BEAT * SR)
                if st >= N:
                    continue
                lvl = L["theme"][st]
                if lvl < 0.02:
                    continue
                pn = int((du * BEAT + 0.5) * SR)
                e = env(pn, 0.12, 0.5)
                x = saw(hz(m), pn, rng, 0.004, 5.5)
                x = lp(x, 900) * (1 - e) + lp(x, 3200) * e
                y = lp(saw(hz(m - 12), pn, rng, 0.003, 5.0), 1400)
                add(wet, st, 0.16 * lvl * e * x, 0.55)
                add(wet, st, 0.14 * lvl * e * y, 0.45)
        else:  # closing statement on the D major chord
            for (bt, m, du) in [(0, 74, 6), (6, 78, 2), (8, 81, 10)]:
                st = s + int(bt * BEAT * SR)
                pn = min(N - st, int((du * BEAT + 1.0) * SR))
                if pn <= 0:
                    continue
                e = env(pn, 0.25, min(3.0, pn / SR * 0.6))
                x = lp(saw(hz(m), pn, rng, 0.004, 5.5), 2600)
                add(wet, st, 0.13 * e * x * L["theme"][st], 0.5)

    # taiko-style drums: one-bar pattern, a fill every second bar
    bar = 4 * BEAT
    main = [0, 1.5, 2, 3, 3.5]
    fill = [0, 1, 1.5, 2, 2.5, 3, 3.25, 3.5, 3.75]
    for k in range(int(total / bar) + 1):
        for j, bt in enumerate(fill if k % 2 == 1 else main):
            st = int((k * bar + bt * BEAT) * SR)
            if st >= N:
                break
            lvl = L["drums"][st]
            if lvl < 0.03:
                continue
            n = min(N - st, int(0.9 * SR)); tk = np.arange(n) / SR
            big = bt in (0, 2)
            f = (55 if big else 75) + 70 * np.exp(-tk * 25)
            body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tk * (4.5 if big else 7))
            skin = bp(rng.standard_normal(n), 120, 900) * np.exp(-tk * 22)
            add(dry, st, lvl * (0.50 if big else 0.30) * (body + 0.35 * skin), 0.5 if big else 0.5 + 0.15 * (-1) ** j)
    starts = dict(sections)
    # timpani roll into the flight
    if "flight" in starts:
        t0 = starts["flight"]; rs = int((t0 - 3.2) * SR); dt = BEAT / 8
        nh = int(3.2 / dt)
        for i in range(nh):
            st = rs + int(i * dt * SR)
            n = int(0.35 * SR); tk = np.arange(n) / SR
            x = np.sin(2 * np.pi * hz(38) * tk) * np.exp(-tk * 9) + 0.2 * bp(rng.standard_normal(n), 80, 500) * np.exp(-tk * 30)
            add(dry, st, 0.22 * (i / nh) ** 2 * x, 0.5)
    # reverse-cymbal swells into the big moments
    for name, g in (("flight", 1.0), ("score", 0.6), ("title", 0.5), ("end", 0.6)):
        if name not in starts:
            continue
        n = int(2.5 * SR); s0 = int(starts[name] * SR) - n
        if s0 < 0:
            continue
        x = bp(rng.standard_normal(n), 3000, 14000) * np.linspace(0, 1, n) ** 3
        add(wet, s0, 0.10 * g * x, 0.35); add(wet, s0, 0.10 * g * x, 0.65)
    # braam + boom + crash on section starts, pitched to the chord root sounding there
    for name, g in HITS.items():
        if name not in starts:
            continue
        t0 = starts[name]; s0 = int(t0 * SR)
        root = next((p[3] for p in plan if p[0] <= t0 + 1e-6 < p[1]), 38)
        n = min(N - s0, int(4.5 * SR)); tk = np.arange(n) / SR
        e = np.minimum(1, tk / 0.05) * np.exp(-tk * 0.75)
        cl = sum(saw(hz(root - 24 + o), n, rng, 0.002, 3.0) for o in (0, 12, 19, 24)) / 4
        open_ = np.minimum(1, tk / 0.6) * np.exp(-tk * 0.6)
        braam = 0.5 * lp(cl, 400) + 0.5 * lp(cl, 2400) * open_
        add(wet, s0, 0.78 * g * braam * e, 0.5)
        boom = np.sin(2 * np.pi * np.cumsum(28 + 70 * np.exp(-tk * 7)) / SR) * np.exp(-tk * 1.6)
        add(dry, s0, 0.75 * g * boom, 0.5)
        crash = bp(rng.standard_normal(n), 2500, 16000) * np.exp(-tk * 1.4)
        add(wet, s0, 0.12 * g * crash, 0.3); add(wet, s0, 0.12 * g * crash, 0.7)

    # concert-hall reverb (3.8 s, 25 ms pre-delay, darker tail); a short room on the drums
    ir_n = int(3.8 * SR); ti = np.arange(ir_n) / SR
    rev = np.zeros_like(wet); drum_rev = np.zeros_like(dry)
    for ch in range(2):
        ir = lp(rng.standard_normal(ir_n) * np.exp(-ti * 1.9), 5000)
        ir[:int(0.025 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        rev[:, ch] = fftconvolve(wet[:, ch], ir)[:N]
        drum_rev[:, ch] = fftconvolve(dry[:, ch], 0.6 * ir[:int(1.2 * SR)])[:N]
    mix = 0.65 * wet + 0.75 * rev + dry + 0.25 * drum_rev
    # slow bus compression (RMS follower), fades, soft clip, -1 dBFS peak
    rms = np.sqrt(np.maximum(lp(np.mean(mix ** 2, 1), 3.0, 1), 1e-12))
    ref = np.percentile(rms, 90)
    mix *= np.minimum(1.0, (ref / rms) ** 0.35)[:, None]
    fade = np.ones(N)
    fi, fo = int(1.0 * SR), int(5.0 * SR)
    fade[:fi] = np.linspace(0, 1, fi); fade[-fo:] = np.linspace(1, 0, fo) ** 2
    mix *= fade[:, None]
    mix = np.tanh(1.6 * mix / np.max(np.abs(mix))) / np.tanh(1.6)
    mix *= 10 ** (-1 / 20)
    pcm = (mix * 32767).astype("<i2")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAV = os.path.join(ROOT, "data_cache", "video", "score.wav")

if __name__ == "__main__":
    secs, total = sections_from_video()
    for n, s in secs:
        print(f"{s:7.2f}s  {n}")
    print(score(secs, total, WAV), round(total, 2), "s")
