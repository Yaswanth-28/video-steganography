"""Imperceptibility and recovery metrics."""
import os
import re
import subprocess
import tempfile

import numpy as np
from skimage.metrics import structural_similarity

from . import core


def psnr(c, s):
    mse = np.mean((c.astype(np.float64) - s) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def ssim(c, s):
    return float(np.mean([structural_similarity(a, b, data_range=255) for a, b in zip(c, s)]))


def flicker(c, s, cfg=core.MC_CAQIM):
    """Temporal flicker: mean |(S_t - S_{t-1}) - (C_t - C_{t-1})|.

    Returned for all pixels and for static pixels only (motion level 0 in the
    cover), where viewers notice flicker most.
    """
    dc = np.diff(c.astype(np.int16), axis=0)
    ds = np.diff(s.astype(np.int16), axis=0)
    err = np.abs(ds - dc).astype(np.float64)
    _, lev, _ = core.analyse(c, cfg)
    T, H, W = c.shape
    n = core.B * core.MB
    static = np.repeat(np.repeat(lev[1:] == 0, n, axis=1), n, axis=2)
    return float(err.mean()), float(err[static].mean()) if static.any() else 0.0


def vmaf(cover_y, cover_uv, stego_y, w, h, ffmpeg):
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "c.yuv"), os.path.join(d, "s.yuv")
        T = cover_y.shape[0]
        np.concatenate([cover_y.reshape(T, -1), cover_uv], 1).tofile(a)
        np.concatenate([stego_y.reshape(T, -1), cover_uv], 1).tofile(b)
        args = []
        for p in (b, a):
            args += ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-i", p]
        out = subprocess.run([ffmpeg, "-hide_banner", *args, "-lavfi",
                              "libvmaf=n_threads=2", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        m = re.search(r"VMAF score:\s*([0-9.]+)", out)
        return float(m.group(1)) if m else float("nan")


def ber(a, b):
    n = min(len(a), len(b))
    return float(np.mean(a[:n] != b[:n]) + (abs(len(a) - len(b)) / max(len(a), 1)))


def nc(a, b):
    """Normalised correlation between bipolar versions of two bit strings."""
    x, y = 2.0 * a - 1, 2.0 * b - 1
    return float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))
