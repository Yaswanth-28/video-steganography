"""Raw YUV 4:2:0 and lossless FFV1 video I/O through ffmpeg."""
import subprocess
import numpy as np


def read_yuv(path, w, h, n=None):
    fs = w * h * 3 // 2
    raw = np.fromfile(path, np.uint8)
    T = len(raw) // fs if n is None else n
    raw = raw[:T * fs].reshape(T, fs)
    Y = raw[:, :w * h].reshape(T, h, w)
    UV = raw[:, w * h:]
    return Y.copy(), UV.copy()


def write_yuv(path, Y, UV):
    T = Y.shape[0]
    np.concatenate([Y.reshape(T, -1), UV], axis=1).tofile(path)


def write_ffv1(path, Y, UV, fps, ffmpeg="ffmpeg"):
    T, h, w = Y.shape
    raw = np.concatenate([Y.reshape(T, -1), UV], axis=1).tobytes()
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                    "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "ffv1",
                    "-level", "3", path], input=raw, check=True)


def read_video(path, w, h, ffmpeg="ffmpeg"):
    out = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    fs = w * h * 3 // 2
    raw = np.frombuffer(out, np.uint8)
    T = len(raw) // fs
    raw = raw[:T * fs].reshape(T, fs)
    return raw[:, :w * h].reshape(T, h, w).copy(), raw[:, w * h:].copy()
