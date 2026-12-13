"""Display-only motion smoothing for an animated glb: light peak-preserving filtering + spline resampling.

Linear blending between 24 fps keyframes changes velocity abruptly at every keyframe (visible as jerky motion),
and SAM adds small frame-to-frame jitter. This
  1. filters every rotation channel (quaternions, sign-continuous) and translation channel with a short
     Savitzky-Golay filter (window 5, order 3: removes jitter, keeps punch peaks),
  2. resamples them with smooth splines (RotationSpline for rotations, CubicSpline for translations) at
     `factor` x the original rate.
Measurements never use this: analysis runs on the original per-frame data.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, RotationSpline

from glb_strip import read_glb, write_glb


def one_euro(x, fps, min_cutoff=1.5, beta=0.6, d_cutoff=1.0):
    """Adaptive low-pass (Casiez et al. 2012): strong smoothing when slow, little when fast (keeps punch peaks).
    Run forward and backward and averaged -> no lag. x: (N, D)."""
    def run(sig):
        te = 1.0 / fps
        alpha = lambda fc: 1.0 / (1.0 + 1.0 / (2 * np.pi * fc * te))
        out = np.empty_like(sig)
        x_hat, dx_hat = sig[0].copy(), np.zeros(sig.shape[1])
        out[0] = x_hat
        for i in range(1, len(sig)):
            dx = (sig[i] - x_hat) * fps
            a_d = alpha(d_cutoff)
            dx_hat = a_d * dx + (1 - a_d) * dx_hat
            fc = min_cutoff + beta * np.linalg.norm(dx_hat)
            a = alpha(fc)
            x_hat = a * sig[i] + (1 - a) * x_hat
            out[i] = x_hat
        return out
    return 0.5 * (run(x) + run(x[::-1])[::-1])


def _acc(j, binc, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    nc = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(binc, np.float32, a["count"] * nc, off).reshape(a["count"], nc).astype(float)


def smooth_resample(src, dst, factor=3, window=5, order=3, fps=None, smooth=True):
    j, binc = read_glb(src)
    binc = bytearray(binc)
    an = j["animations"][0]

    def add_accessor(arr, typ):
        nonlocal binc
        arr = np.ascontiguousarray(arr, np.float32)
        binc += b"\0" * (-len(binc) % 4)
        off = len(binc)
        binc += arr.tobytes()
        j["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes})
        j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126, "count": len(arr),
                               "type": typ, "min": arr.min(0).tolist() if arr.ndim > 1 else [float(arr.min())],
                               "max": arr.max(0).tolist() if arr.ndim > 1 else [float(arr.max())]})
        return len(j["accessors"]) - 1

    t_old = None
    new_input = None
    for c in an["channels"]:
        smp = an["samplers"][c["sampler"]]
        t = _acc(j, bytes(binc), smp["input"])[:, 0]
        if len(t) < 4:
            continue
        if t_old is None:
            t_old = t
            t_new = np.linspace(t[0], t[-1], (len(t) - 1) * factor + 1)
            new_input = add_accessor(t_new[:, None], "SCALAR")
        out = _acc(j, bytes(binc), smp["output"])
        w = min(window, len(out) - (1 - len(out) % 2))
        path = c["target"]["path"]
        if path == "rotation":
            q = out / np.linalg.norm(out, axis=1, keepdims=True)
            for i in range(1, len(q)):
                if np.dot(q[i], q[i - 1]) < 0:
                    q[i] = -q[i]
            if not smooth:
                pass                                                # interpolation only (exact keyframes)
            elif fps:
                q = one_euro(q, fps, min_cutoff=1.5, beta=0.6)     # adaptive: quiet when slow, sharp when fast
            elif w >= 5:
                q = savgol_filter(q, w, min(order, w - 1), axis=0)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            res = RotationSpline(t, Rotation.from_quat(q))(t_new).as_quat()
            for i in range(1, len(res)):
                if np.dot(res[i], res[i - 1]) < 0:
                    res[i] = -res[i]
            typ = "VEC4"
        else:
            if not smooth:
                v = out
            else:
                v = one_euro(out, fps, min_cutoff=1.0, beta=0.8) if fps else (savgol_filter(out, w, min(order, w - 1), axis=0) if w >= 5 else out)
            res = CubicSpline(t, v, axis=0)(t_new)
            typ = "VEC3"
        smp["output"] = add_accessor(res, typ)
        smp["input"] = new_input
        smp["interpolation"] = "LINEAR"
    j["buffers"] = [{"byteLength": len(binc)}]
    write_glb(dst, j, bytes(binc))
    # drop the now-unused original keyframe data
    from glb_strip import strip
    return strip(dst, dst)
