"""Where are the body points and above all the GLOVES of one fighter in the picture, and whose are they?

A small network on top of the frozen picture features of SAM 3D Body (DINOv3), trained only on rendered fights
(core.synth), where the truth is free. For one fighter it gets a square cut-out and a rough idea where the trunks and
heads of both fighters are, and returns for each of his 25 points, the two gloves of the opponent and the middles of his
upper arms and forearms a MAP of probabilities. Several peaks are several possible places; the fit decides between them.
"""
import contextlib
import io
import os

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as nnf

from core.body import P, ROOT

SIDE, GRID, REDUCED = 512, 128, 384                            # cut-out, map size, feature channels kept
MIDDLES = {f"{s}_{part}": 27 + 2 * i + j for i, part in enumerate(("upper", "fore")) for j, s in enumerate("rl")}
HALVES = {f"{s}_{part}": (P[f"{s}_{a}"], P[f"{s}_{b}"]) for s in "rl"
          for part, a, b in (("upper", "shoulder", "elbow"), ("fore", "elbow", "wrist"))}
N_OUT = 31                             # 25 own points, opponent's right and left glove, middles of upper arms and forearms
HINTS = [P[n] for n in ("nose", "l_shoulder", "r_shoulder", "l_hip", "r_hip")]
WEIGHTS = ROOT / "models" / "glove_net_2.pt"


class Backbone:
    """The frozen picture encoder of SAM 3D Body: (B,3,512,512) RGB 0..1 -> (B,1280,32,32)."""

    def __init__(self):
        os.environ["HF_HUB_OFFLINE"] = "1"                     # nothing is ever downloaded
        import sys
        sys.path.insert(0, str(ROOT / "third_party" / "sam-3d-body"))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from sam_3d_body import load_sam_3d_body_hf
            model, _ = load_sam_3d_body_hf("facebook/sam-3d-body-dinov3", device="cpu")
        self.net, self.dtype = model.backbone.cuda().eval(), model.backbone_dtype
        self.mean, self.std = (torch.as_tensor(v).flatten()[-3:].view(3, 1, 1).cuda().float()
                               for v in (model.image_mean, model.image_std))

    @torch.no_grad()
    def __call__(self, x):
        y = self.net(((x - self.mean) / self.std).type(self.dtype), extra_embed=None)
        return (y[-1] if isinstance(y, tuple) else y).float()


def load_net(path=WEIGHTS):
    """-> network and the 384 main directions of the features."""
    q = torch.load(path, weights_only=False)
    net = GloveNet(features=q.get("features", True), n_out=q["net"]["out.1.weight"].shape[0]).cuda().eval()
    net.load_state_dict(q["net"])
    return net, q["reduce"], q


def widen(state, n_out=N_OUT):
    """Old weights with fewer outputs -> start weights with more (new maps start empty)."""
    state = dict(state)
    n = state["out.1.weight"].shape[0]
    for k in ("out.1.weight", "out.1.bias"):
        v = state[k]
        state[k] = torch.cat([v, v.new_zeros(n_out - n, *v.shape[1:])])
    for k in ("extra.1.weight", "extra.1.bias"):
        v = state[k]
        zero = v.new_zeros(n_out - n, *v.shape[1:])
        state[k] = torch.cat([v[:n], zero, v[n:], zero])
    return state


def cut(picture, centre, side):
    """Square of `side` pixels around `centre`, scaled to 512 (RGB uint8)."""
    s = SIDE / side
    M = np.array([[s, 0, SIDE / 2 - s * centre[0]], [0, s, SIDE / 2 - s * centre[1]]], np.float32)
    im = cv2.warpAffine(picture, M, (SIDE, SIDE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def to_cut(uv, centre, side):
    return (np.asarray(uv, float) - centre) * SIDE / side + SIDE / 2


def from_cut(uv, centre, side):
    return (np.asarray(uv, float) - SIDE / 2) * side / SIDE + centre


def frame(points):
    """Centre and side of the cut-out from rough picture points (K,2) of a fighter: arms have room to reach out."""
    lo, hi = points.min(0), points.max(0)
    return (lo + hi) / 2, float(1.3 * max(hi[1] - lo[1], hi[0] - lo[0]))


def blobs(uv, size=GRID, sd=2.0):
    """(B,n,2) points in cut-out pixels -> (B,n,size,size) soft dots."""
    g = (torch.arange(size, device=uv.device) + .5) * SIDE / size
    d = SIDE / size * sd
    x = torch.exp(-.5 * ((g - uv[..., :1]) / d) ** 2)
    y = torch.exp(-.5 * ((g - uv[..., 1:]) / d) ** 2)
    return y[..., :, None] * x[..., None, :]


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.GroupNorm(8, b), nn.GELU())


class GloveNet(nn.Module):
    def __init__(self, width=256, layers=4, features=True, n_out=N_OUT):
        super().__init__()
        self.features = features
        hints = 2 * len(HINTS)
        self.fine = nn.Sequential(conv(3, 32, 2), conv(32, 64, 2), conv(64, 64))                   # 128
        self.mid = nn.Sequential(conv(64 + hints, 96, 2), conv(96, 96))                            # 64
        self.low = nn.Sequential(conv(96, 128, 2), conv(128, 128))                                 # 32
        self.reduce = nn.Conv2d(REDUCED, width, 1)
        self.join = nn.Conv2d(128 + hints, width, 1)
        self.place = nn.Parameter(torch.randn(1, 32 * 32, width) * .02)
        self.mix = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 8, 2 * width, .1, "gelu", True, True), layers,
                                         enable_nested_tensor=False)
        self.up1 = conv(width + 96, 128)
        self.up2 = conv(128 + 64 + hints, 96)
        self.out = nn.Sequential(conv(96, 96), nn.Conv2d(96, n_out, 1))
        self.extra = nn.Sequential(conv(128, 128), nn.Conv2d(128, 2 * n_out, 1))                   # visible, depth (at 64)

    def forward(self, picture, features, own, other):
        """picture (B,3,512,512) 0..1; features (B,384,32,32); own, other (B,5,2) rough points in cut-out pixels.
        -> log probabilities (B,31,128,128), maps of visibility (logit) and depth (m) (B,31,64,64)."""
        both = torch.cat([own, other], 1)
        dots = blobs(both)
        f = self.fine(picture - .45)
        m = self.mid(torch.cat([f, dots], 1))
        t = self.join(torch.cat([self.low(m), blobs(both, 32, 1.)], 1))
        if self.features:
            t = t + self.reduce(features)
        t = self.mix(t.flatten(2).mT + self.place).mT.unflatten(2, (32, 32))
        up = lambda v: nnf.interpolate(v, scale_factor=2, mode="bilinear")
        u = self.up1(torch.cat([up(t), m], 1))
        h = self.out(self.up2(torch.cat([up(u), f, dots], 1)))
        seen, depth = self.extra(u).chunk(2, 1)
        return h.flatten(2).log_softmax(2).unflatten(2, (GRID, GRID)), seen, depth


def peaks(logp, count=4, apart=5):
    """Log probability maps (N,128,128) -> places (N,count,2) in cut-out pixels and their share of the probability."""
    p = logp.exp()
    n = len(p)
    near = nnf.avg_pool2d(p[:, None], 2 * (apart // 2) + 1, 1, apart // 2)[:, 0] * apart ** 2          # mass around a pixel
    out, share = [], []
    g = torch.arange(GRID, device=p.device, dtype=p.dtype)
    left = near.clone()
    for _ in range(count):
        best, i = left.flatten(1).max(1)
        y, x = i // GRID, i % GRID
        wy, wx = torch.exp(-.5 * ((g - y[:, None]) / 1.5) ** 2), torch.exp(-.5 * ((g - x[:, None]) / 1.5) ** 2)
        w = p * wy[:, :, None] * wx[:, None] + 1e-12
        s = w.sum((1, 2))
        out.append(torch.stack([(w.sum(1) * g).sum(1) / s, (w.sum(2) * g).sum(1) / s], -1))
        share.append(best)
        far = ((g - y[:, None]).abs() > apart)[:, :, None] | ((g - x[:, None]).abs() > apart)[:, None]
        left = left * far
    return (torch.stack(out, 1) + .5) * SIDE / GRID, torch.stack(share, 1).clamp(max=1)


def at(maps, uv):
    """Value of (B,n,h,h) maps at (B,n,2) cut-out pixels."""
    b, n = uv.shape[:2]
    grid = (uv / SIDE * 2 - 1).view(b * n, 1, 1, 2)
    return nnf.grid_sample(maps.flatten(0, 1)[:, None], grid, align_corners=False, padding_mode="border").view(b, n)
