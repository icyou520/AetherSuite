"""Audio analysis baked to an image the Audio Effector samples (one row per frame).

Columns 0..BANDS-1 hold a log-spaced spectrum (30 Hz – 16 kHz), followed by the
channels below. Values are 0..1 with attack/release smoothing; nothing runs at
render time, so baked scenes render anywhere.
"""

import os

import aud
import bpy
import numpy as np

BANDS = 32
CHANNELS = ("LEVEL", "BASS", "MID", "HIGH", "BEAT")
WIDTH = 40
SOURCE = {"SPECTRUM": 0, "LEVEL": 1, "BASS": 2, "MID": 3, "HIGH": 4, "BEAT": 5}
STRIP = "MG_Audio"


class Analysis:
    def __init__(self, image, start, fps, spectrum, chans, beats):
        self.image = image
        self.start = start
        self.fps = fps
        self.frames = spectrum.shape[0]
        self.spectrum = spectrum
        self.level, self.bass, self.mid, self.high, self.beat = chans
        self.beats = beats

    def inputs(self, source="SPECTRUM", **extra):
        d = {"Audio": self.image, "Start Frame": self.start, "Frames": self.frames, "FPS": self.fps,
             "Source": SOURCE[source]}
        d.update(extra)
        return d

    def frame(self, i):
        return self.start + i


def _envelope(x, attack, release):
    out = np.empty_like(x)
    s = 0.0
    for i, v in enumerate(x):
        s += (v - s) * (attack if v > s else release)
        out[i] = s
    return out


def _norm(x, lo=5.0, hi=98.0):
    a, b = np.percentile(x, lo, axis=0), np.percentile(x, hi, axis=0)
    return np.clip((x - a) / np.maximum(b - a, 1e-6), 0.0, 1.0)


def analyze(path, fps, win=4096, fmin=30.0, fmax=16000.0):
    snd = aud.Sound(bpy.path.abspath(path))
    sr = float(snd.specs[0])
    data = np.asarray(snd.data(), dtype=np.float32)
    mono = data.mean(axis=1) if data.ndim == 2 else data
    n_frames = max(1, int(len(mono) / sr * fps))
    pad = np.concatenate([np.zeros(win // 2, np.float32), mono, np.zeros(win, np.float32)])
    hann = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    edges = np.geomspace(fmin, min(fmax, sr / 2 - 1), BANDS + 1)
    band_of = np.clip(np.searchsorted(edges, freqs) - 1, -1, BANDS)
    valid = (band_of >= 0) & (band_of < BANDS)
    counts = np.maximum(np.bincount(band_of[valid], minlength=BANDS), 1)

    power = np.zeros((n_frames, BANDS), np.float32)
    rms = np.zeros(n_frames, np.float32)
    for f in range(n_frames):
        c = int((f + 0.5) / fps * sr)
        seg = pad[c:c + win]
        spec = np.abs(np.fft.rfft(seg * hann)) ** 2
        power[f] = np.bincount(band_of[valid], weights=spec[valid], minlength=BANDS) / counts
        rms[f] = np.sqrt(np.mean(seg[win // 4: 3 * win // 4] ** 2))

    db = 10.0 * np.log10(power + 1e-12)
    raw = _norm(db) ** 1.5
    spectrum = np.stack([_envelope(raw[:, b], 0.75, 0.22) for b in range(BANDS)], axis=1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    groups = (centers < 160.0, (centers >= 160.0) & (centers < 2500.0), centers >= 2500.0)
    level = _envelope(_norm(20.0 * np.log10(rms + 1e-9)), 0.8, 0.2)
    bass, mid, high = (_envelope(raw[:, g].mean(axis=1), 0.8, 0.2) for g in groups)

    low = raw[:, groups[0] | (centers < 250.0)].mean(axis=1)
    flux = np.maximum(np.diff(low, prepend=0.0), 0.0)
    k = max(3, int(fps * 0.75))
    kern = np.ones(k) / k
    mean = np.convolve(flux, kern, mode="same")
    std = np.sqrt(np.maximum(np.convolve(flux ** 2, kern, mode="same") - mean ** 2, 0.0))
    peak = (flux > mean + 1.2 * std) & (flux > 0.08)
    beats, last = [], -10 ** 9
    for f in np.nonzero(peak)[0]:
        if f - last >= int(fps * 0.22):
            beats.append(int(f))
            last = f
    beat = np.zeros(n_frames, np.float32)
    decay = np.exp(-1.0 / (0.18 * fps))
    s = 0.0
    bset = set(beats)
    for f in range(n_frames):
        s = 1.0 if f in bset else s * decay
        beat[f] = s
    return spectrum, (level, bass, mid, high, beat), beats


def _image(name, spectrum, chans):
    h = spectrum.shape[0]
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name, WIDTH, h, alpha=False, float_buffer=True)
    img.colorspace_settings.is_data = True  # must precede pixel writes: changing it regenerates the image
    img.file_format = "OPEN_EXR"
    rows = np.zeros((h, WIDTH), np.float32)
    rows[:, :BANDS] = spectrum
    for i, c in enumerate(chans):
        rows[:, BANDS + i] = c
    px = np.ones((h, WIDTH, 4), np.float32)
    px[..., 0] = px[..., 1] = px[..., 2] = rows
    img.pixels.foreach_set(px.ravel())
    img.update()
    img.pack()
    img.use_fake_user = True
    return img


def stop_playback():
    """Cancel timeline playback in every window and stop every audaspace handle."""
    for win in bpy.context.window_manager.windows:
        scr = win.screen
        if scr is not None and scr.is_animation_playing:
            with bpy.context.temp_override(window=win, screen=scr):
                try:
                    bpy.ops.screen.animation_cancel(restore_frame=False)
                except RuntimeError:
                    pass
    try:
        aud.Device().stopAll()
    except Exception:
        pass


def restart_device():
    """Re-open the audio output device: drops sounds Blender lost track of (no restart needed)."""
    sysp = bpy.context.preferences.system
    dev = sysp.audio_device
    items = [i.identifier for i in sysp.bl_rna.properties["audio_device"].enum_items]
    off = next((i for i in items if i.lower() == "none"), None)
    if off is None or dev == off:
        return False
    try:
        sysp.audio_device = off
        sysp.audio_device = dev
    except TypeError:
        return False
    return True


def remove_strips(scene=None):
    """Delete Aether Motion sound strips (and their sounds once unused); returns how many."""
    n = 0
    for sc in [scene] if scene is not None else list(bpy.data.scenes):
        se = sc.sequence_editor
        if se is None:
            continue
        for st in [s for s in se.strips if s.name.startswith(STRIP)]:
            snd = getattr(st, "sound", None)
            se.strips.remove(st)
            n += 1
            if snd is not None and snd.users == 0:
                bpy.data.sounds.remove(snd)
    return n


def _strip(scene, path, start):
    se = scene.sequence_editor or scene.sequence_editor_create()
    remove_strips(scene)
    try:
        se.strips.new_sound(STRIP, bpy.path.abspath(path), 1, start)
    except (RuntimeError, TypeError):
        pass


def prepare(scene, path, start=1):
    if not path or not os.path.isfile(bpy.path.abspath(path)):
        raise FileNotFoundError("Choose an audio file (wav, mp3, flac, ogg…) in the Aether Motion panel")
    stop_playback()
    fps = scene.render.fps / scene.render.fps_base
    spectrum, chans, beats = analyze(path, fps)
    name = "MG_Audio_" + os.path.splitext(os.path.basename(path))[0]
    img = _image(name, spectrum, chans)
    _strip(scene, path, start)
    scene.frame_start, scene.frame_end = start, start + spectrum.shape[0] - 1
    return Analysis(img, start, fps, spectrum, chans, [start + b for b in beats])
