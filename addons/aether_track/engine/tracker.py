"""2D feature tracking: pyramidal Lucas-Kanade with forward-backward checks, a per-frame epipolar
outlier filter (drops moving objects and drift) and grid-balanced feature replenishment.

Output coordinates are in full-resolution pixels of the source video."""

import queue
import threading

import cv2
import numpy as np

QUALITY = {
    "FAST": dict(width=960, features=1000),
    "BALANCED": dict(width=1280, features=1600),
    "BEST": dict(width=1920, features=2600),
}


class Video:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 24.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def frames(self, start=0, end=None, prefetch=8):
        """Yields (index, BGR frame); decoding runs on its own thread."""
        if start:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        q = queue.Queue(prefetch)

        def run():
            i = start
            while end is None or i <= end:
                ok, fr = self.cap.read()
                if not ok:
                    break
                q.put((i, fr))
                i += 1
            q.put(None)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        while True:
            item = q.get()
            if item is None:
                break
            yield item
        th.join()


class Tracks:
    """Flat observation arrays: tid, frame, xy (full-res pixels); per-track colour (RGB 0..1)."""

    def __init__(self, tid, frame, xy, colors, W, H, n_frames, first):
        self.tid, self.frame, self.xy = tid, frame, xy
        self.colors, self.W, self.H = colors, W, H
        self.n_frames, self.first = n_frames, first
        order = np.lexsort((tid, frame))
        self.tid, self.frame, self.xy = tid[order], frame[order], xy[order]
        self.fstart = np.searchsorted(self.frame, np.arange(n_frames + 1))

    def at(self, f):
        """(tids sorted, xy) observed in local frame index f."""
        a, b = self.fstart[f], self.fstart[f + 1]
        return self.tid[a:b], self.xy[a:b]

    def obs_index(self, f):
        return np.arange(self.fstart[f], self.fstart[f + 1])

    @property
    def n_tracks(self):
        return len(self.colors)


def track(path, quality="BALANCED", start=0, end=None, progress=None, mask_fn=None):
    q = QUALITY[quality]
    vid = Video(path)
    W, H = vid.W, vid.H
    s = min(1.0, q["width"] / max(W, H))
    pw, ph = int(round(W * s)), int(round(H * s))
    up = np.array([W / pw, H / ph])          # pixel centres sit on integer coordinates
    target = q["features"]
    min_dist = max(6, int(min(pw, ph) / np.sqrt(target) * 0.7))
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01))
    border = 8
    total = (end if end is not None else vid.count - 1) - start + 1

    T_id, T_f, T_xy, colors = [], [], [], []
    prev = None
    pts = np.zeros((0, 2), np.float32)
    ids = np.zeros(0, np.int64)
    next_id = 0
    n = 0
    for fi, bgr in vid.frames(start, end):
        k = fi - start
        small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA) if s < 1.0 else bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev is not None and len(pts):
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, **lk)
            fb = np.linalg.norm(back - pts, axis=1)
            ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (fb < 0.8)
            ok &= (nxt[:, 0] > border) & (nxt[:, 0] < pw - border) & (nxt[:, 1] > border) & (nxt[:, 1] < ph - border)
            if ok.sum() >= 16:
                F, inl = cv2.findFundamentalMat(pts[ok], nxt[ok], cv2.USAC_MAGSAC, 1.0, 0.999, 2000)
                if F is not None and inl is not None and inl.sum() > 0.3 * ok.sum():
                    idx = np.nonzero(ok)[0]
                    ok[idx[inl[:, 0] == 0]] = False
            pts, ids = nxt[ok], ids[ok]
        if len(pts) < target * 0.92:
            m = np.full((ph, pw), 255, np.uint8)
            m[:border], m[-border:], m[:, :border], m[:, -border:] = 0, 0, 0, 0
            if mask_fn is not None:
                mm = mask_fn(k, pw, ph)
                if mm is not None:
                    m &= mm
            for p in pts.astype(np.int32):
                cv2.circle(m, (int(p[0]), int(p[1])), min_dist, 0, -1)
            need = target - len(pts)
            new = cv2.goodFeaturesToTrack(gray, need, 0.004, min_dist, mask=m, blockSize=7)
            if new is not None and len(new):
                new = new.reshape(-1, 2).astype(np.float32)
                cv2.cornerSubPix(gray, new, (5, 5), (-1, -1),
                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 0.01))
                ix = np.clip(new.astype(np.int32), 0, [pw - 1, ph - 1])
                col = small[ix[:, 1], ix[:, 0], ::-1].astype(np.float32) / 255.0
                colors.append(col)
                nid = np.arange(next_id, next_id + len(new))
                next_id += len(new)
                pts = np.concatenate([pts, new])
                ids = np.concatenate([ids, nid])
        T_id.append(ids.copy())
        T_f.append(np.full(len(ids), k, np.int32))
        T_xy.append((pts + 0.5) * up - 0.5)
        prev = gray
        n = k + 1
        if progress and (k % 5 == 0):
            progress(k + 1, total)
    if n == 0:
        raise RuntimeError("No frames could be read from the video")
    tid = np.concatenate(T_id).astype(np.int32)
    fr = np.concatenate(T_f)
    xy = np.concatenate(T_xy).astype(np.float64)
    cols = np.concatenate(colors) if colors else np.zeros((0, 3), np.float32)
    # drop very short tracks
    cnt = np.bincount(tid, minlength=next_id)
    keep = cnt[tid] >= 3
    remap = np.full(next_id, -1, np.int64)
    good = np.nonzero(cnt >= 3)[0]
    remap[good] = np.arange(len(good))
    return Tracks(remap[tid[keep]].astype(np.int32), fr[keep], xy[keep], cols[good], W, H, n, start), vid.fps
