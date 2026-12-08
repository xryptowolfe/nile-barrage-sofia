"""Original synthesized score for the study film (no samples, no third-party music).

D-minor ambient/electronic cue, 96 bpm, progression i-VI-III-VII (Dm-Bb-F-C), one chord per two bars.
Layers (pad, sub bass, plucked arpeggio, kick, hats) are switched on and off per film scene, with a
riser + impact into the Nile flight. Section boundaries come from make_video.SCENES so the cues stay
in sync if the edit changes.

    python scripts/make_music.py            # writes data_cache/video/score.wav
"""
import os
import sys
import wave

import numpy as np
from scipy.signal import fftconvolve

SR = 44100
BPM = 96
BEAT = 60.0 / BPM
CHORD = 8 * BEAT  # 5 s
CHORDS = [[50, 53, 57, 62], [46, 50, 53, 58], [45, 48, 53, 57], [43, 48, 52, 55]]  # Dm Bb F C (voiced)
ROOTS = [38, 34, 41, 36]
FINAL = [50, 57, 62, 64, 69]  # Dm(add9) to close
#            pad  bass  arp  kick  hats
LEVELS = {"title":        (.70, .00, .00, .00, .00),
          "pipeline":     (.70, .35, .45, .00, .00),
          "verification": (.70, .55, .75, .35, .00),
          "seal":         (.80, .30, .00, .00, .00),
          "flight":       (.80, .80, 1.0, 1.0, .55),
          "pools":        (.80, .70, .80, .45, .30),
          "score":        (.70, .55, .45, .00, .00),
          "forecast":     (.70, .60, .75, .35, .20),
          "gpu":          (.70, .70, .90, .80, .45),
          "end":          (.85, .30, .25, .00, .00)}


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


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


def level_curves(sections, total, t):
    idx = np.searchsorted([s for _, s in sections], t, side="right") - 1
    lv = np.array([LEVELS[sections[i][0]] for i in range(len(sections))])[idx]  # (N, 5)
    k = int(1.2 * SR)  # 1.2 s smoothing between sections
    win = np.hanning(k); win /= win.sum()
    return np.stack([fftconvolve(np.pad(lv[:, j], (k, k), mode="edge"), win, "same")[k:-k] for j in range(5)], 1)


def adsr(n, a, r):
    e = np.ones(n)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    e[:na] = np.linspace(0, 1, na) ** 2
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr) ** 1.5
    return e


def pad_voice(f, n, detune, rng):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for d in (-detune, detune):
        ph = rng.uniform(0, 2 * np.pi)
        for h in range(1, 9):  # band-limited soft saw
            out += np.sin(2 * np.pi * f * (1 + d) * h * t + ph * h) / h ** 1.6
    lfo = 1 + 0.15 * np.sin(2 * np.pi * 0.17 * t + rng.uniform(0, 6))
    return out * lfo


def score(sections, total, path):
    rng = np.random.default_rng(7)
    N = int(total * SR)
    t = np.arange(N) / SR
    L = level_curves(sections, total, t)
    pad = np.zeros((N, 2)); arp = np.zeros((N, 2)); fx = np.zeros((N, 2)); dry = np.zeros((N, 2))
    nch = int(np.ceil(total / CHORD))
    for c in range(nch):
        s = int(c * CHORD * SR)
        last = c == nch - 1
        notes = FINAL if last else CHORDS[c % 4]
        n = min(N - s, int((CHORD + 1.8) * SR)) if not last else N - s
        if n <= 0:
            break
        env = adsr(n, 1.4, 1.8 if not last else min(4.0, n / SR))
        for ch, det in ((0, 0.0035), (1, 0.0050)):
            v = sum(pad_voice(hz(m), n, det, rng) for m in notes) / len(notes)
            pad[s:s + n, ch] += 0.30 * v * env
        # sub bass: root, pulsing on the beat
        bn = min(N - s, int(CHORD * SR))
        tb = np.arange(bn) / SR
        root = hz((ROOTS[c % 4] if not last else 38))
        pulse = 0.65 + 0.35 * np.exp(-((tb % BEAT) / 0.18))
        b = (np.sin(2 * np.pi * root * tb) + 0.25 * np.sin(4 * np.pi * root * tb)) * pulse * adsr(bn, 0.05, 0.08)
        dry[s:s + bn] += (0.32 * b * L[s:s + bn, 1])[:, None]
        # plucked arpeggio, 8th notes over two octaves, ping-pong panned
        tones = sorted(notes + [m + 12 for m in notes])
        pattern = [0, 2, 4, 6, 7, 5, 3, 1]
        step = BEAT / 2
        for i in range(int(CHORD / step)):
            st = s + int(i * step * SR)
            if st >= N:
                break
            m = tones[pattern[i % 8] % len(tones)]
            pn = min(N - st, int(0.9 * SR))
            tp = np.arange(pn) / SR
            f = hz(m + 12)
            v = (np.sin(2 * np.pi * f * tp) + 0.3 * np.sin(4 * np.pi * f * tp) + 0.08 * np.sin(6 * np.pi * f * tp))
            v *= np.exp(-tp * 7) * (1 - np.exp(-tp * 400))
            g = 0.11 * L[st, 2]
            pan = 0.5 + 0.35 * np.sin(i * np.pi / 4)
            arp[st:st + pn, 0] += g * v * (1 - pan)
            arp[st:st + pn, 1] += g * v * pan
    # kick + hats on the beat grid
    for k in range(int(total / BEAT)):
        st = int(k * BEAT * SR)
        kl = L[st, 3]
        if kl > 0.02:
            n = min(N - st, int(0.5 * SR)); tk = np.arange(n) / SR
            f = 45 + 75 * np.exp(-tk * 30)
            kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tk * 9)
            dry[st:st + n] += (0.42 * kl * kick)[:, None]
        hl = L[st, 4]
        if hl > 0.02:
            st2 = st + int(BEAT / 2 * SR)
            n = min(N - st2, int(0.08 * SR))
            if n > 0:
                hn = np.diff(rng.standard_normal(n + 1)) * np.exp(-np.arange(n) / SR * 60)
                dry[st2:st2 + n, 0] += 0.05 * hl * hn * 0.8
                dry[st2:st2 + n, 1] += 0.05 * hl * hn
    # riser into the flight, impact on its first frame (and a softer one into the score)
    starts = dict(sections)
    for name, gain in (("flight", 1.0), ("score", 0.55), ("end", 0.5)):
        t0 = starts[name]
        s0 = int(t0 * SR)
        rn = int(3.0 * SR)
        if s0 - rn > 0 and name == "flight":
            nz = rng.standard_normal(rn)
            ramp = np.linspace(0, 1, rn) ** 3
            bright = np.cumsum(nz); bright -= np.convolve(bright, np.ones(400) / 400, "same")
            fx[s0 - rn:s0] += (0.10 * ramp * (nz * ramp + bright * 0.02 * (1 - ramp)))[:, None]
        n = min(N - s0, int(2.5 * SR)); ti = np.arange(n) / SR
        boom = np.sin(2 * np.pi * np.cumsum(30 + 60 * np.exp(-ti * 6)) / SR) * np.exp(-ti * 2.2)
        crash = rng.standard_normal(n) * np.exp(-ti * 2.8)
        crash = np.diff(np.concatenate([[0], crash]))
        dry[s0:s0 + n] += (0.55 * gain * boom)[:, None]
        fx[s0:s0 + n] += (0.06 * gain * crash)[:, None]
    # pad layer level, then reverb on pad + arp (+ riser/crash)
    wet_in = pad * L[:, 0][:, None] + arp + fx
    ir_n = int(2.6 * SR); ti = np.arange(ir_n) / SR
    rev = np.zeros_like(wet_in)
    for ch in range(2):
        ir = rng.standard_normal(ir_n) * np.exp(-ti * 2.6)
        ir[:int(0.012 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        rev[:, ch] = fftconvolve(wet_in[:, ch], ir)[:N]
    mix = dry + 0.75 * wet_in + 0.45 * rev
    # fades, gentle saturation, normalise to -1 dBFS
    fade = np.ones(N)
    fi, fo = int(1.5 * SR), int(4.5 * SR)
    fade[:fi] = np.linspace(0, 1, fi); fade[-fo:] = np.linspace(1, 0, fo) ** 2
    mix *= fade[:, None]
    mix = np.tanh(1.3 * mix / np.max(np.abs(mix))) / np.tanh(1.3)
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
