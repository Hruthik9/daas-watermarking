"""Core components of the DAAS watermarking system (inference only).

Encoder / decoder architecture, real-world attacks, the Reed-Muller RM(2,5) error-correcting code
and helpers to embed / extract a 16-bit ID. These match the training notebook exactly.
"""
import io
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# ----------------------------------------------------------------------------- networks
def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    """U-Net that turns (image, message bits) into a bounded residual in [-1, 1]."""

    def __init__(self, L, c=32):
        super().__init__()
        self.fc = nn.Linear(L, 4 * 16 * 16)
        self.d1 = nn.Sequential(cbr(3, c), cbr(c, c))
        self.d2 = cbr(c, 2 * c, 2)
        self.d3 = cbr(2 * c, 4 * c, 2)
        self.d4 = cbr(4 * c, 4 * c, 2)
        self.b = nn.Sequential(cbr(4 * c + 4, 4 * c), cbr(4 * c, 4 * c))
        self.u3 = nn.Sequential(cbr(8 * c + 4, 4 * c), cbr(4 * c, 2 * c))
        self.u2 = nn.Sequential(cbr(4 * c + 4, 2 * c), cbr(2 * c, c))
        self.u1 = nn.Sequential(cbr(2 * c + 4 + 3, c), cbr(c, c))
        self.out = nn.Conv2d(c, 3, 1)

    def forward(self, x, m):
        H = x.shape[-1]
        mm = self.fc(m * 2 - 1).view(-1, 4, 16, 16)

        def M(h):
            return F.interpolate(mm, size=(h, h), mode="bilinear", align_corners=False)

        e1 = self.d1(x); e2 = self.d2(e1); e3 = self.d3(e2); e4 = self.d4(e3)
        b = self.b(torch.cat([e4, M(e4.shape[-1])], 1))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        u3 = self.u3(torch.cat([up(b), e3, M(e3.shape[-1])], 1))
        u2 = self.u2(torch.cat([up(u3), e2, M(e2.shape[-1])], 1))
        u1 = self.u1(torch.cat([up(u2), e1, M(H), x], 1))
        return torch.tanh(self.out(u1))


class Decoder(nn.Module):
    """CNN with global average pooling: one logit per bit, works on any image size."""

    def __init__(self, L, c=64):
        super().__init__()
        self.f = nn.Sequential(cbr(3, c), cbr(c, c), cbr(c, c, 2), cbr(c, 2 * c), cbr(2 * c, 2 * c, 2),
                               cbr(2 * c, 2 * c), cbr(2 * c, 4 * c, 2), cbr(4 * c, 4 * c),
                               nn.Conv2d(4 * c, L, 1))

    def forward(self, x):
        return self.f(x * 2 - 1).mean((2, 3))


def load_model(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=False)
    L = d["L"]
    enc, dec = Encoder(L).to(device), Decoder(L).to(device)
    enc.load_state_dict(d["enc"]); dec.load_state_dict(d["dec"])
    enc.eval(); dec.eval()
    return enc, dec


# ----------------------------------------------------------------------------- metrics
def psnr(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


# ----------------------------------------------------------------------------- Reed-Muller RM(2,5)
def rm25_generator():
    pts = torch.tensor([[(i >> k) & 1 for k in range(5)] for i in range(32)], dtype=torch.float32)
    rows = [torch.ones(32)] + [pts[:, i] for i in range(5)] + \
           [pts[:, i] * pts[:, j] for i in range(5) for j in range(i + 1, 5)]
    return torch.stack(rows)                                   # 16 x 32


G_RM = rm25_generator()
_U_ALL = torch.tensor([[(i >> k) & 1 for k in range(16)] for i in range(2 ** 16)], dtype=torch.float32)
_CB_PM = ((_U_ALL @ G_RM) % 2) * 2 - 1                         # 65536 x 32, +-1


def id_to_bits(n):
    return torch.tensor([(n >> k) & 1 for k in range(16)], dtype=torch.float32)


def bits_to_id(u):
    return int(sum(int(b) << k for k, b in enumerate(u.tolist())))


def encode_id(n):
    """16-bit ID -> 32-bit RM(2,5) codeword."""
    return (id_to_bits(n) @ G_RM) % 2


def decode_logits(logits):
    """Soft-decision correlation decoding: logits (32,) -> (16-bit ID, correlation score)."""
    soft = torch.tanh(logits.float() / 2)
    scores = _CB_PM @ soft
    idx = int(scores.argmax())
    return idx, float(scores[idx]) / 32.0


# ----------------------------------------------------------------------------- image helpers
def to_tensor(img: Image.Image):
    return torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1).float().div(255).unsqueeze(0)


def to_pil(x):
    return Image.fromarray((x[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())


def prepare(img: Image.Image, size=256):
    """Resize the short side to `size` and center-crop to a square (side divisible by 8)."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    return img.crop((l, t, l + size, t + size))


@torch.no_grad()
def embed(enc, x, bits, alpha=1.0):
    return (x + alpha * enc(x, bits.view(1, -1).to(x))).clamp(0, 1)


# ----------------------------------------------------------------------------- attacks (real, non-differentiable)
def jpeg(x, q):
    buf = io.BytesIO()
    to_pil(x).save(buf, format="JPEG", quality=int(q))
    return to_tensor(Image.open(io.BytesIO(buf.getvalue())))


def gblur(x, sigma):
    if sigma <= 0:
        return x
    k = max(3, int(2 * round(3 * sigma) + 1))
    t = torch.arange(k, dtype=x.dtype) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).expand(3, 1, 1, k), groups=3)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).expand(3, 1, k, 1), groups=3)


def resize(x, scale):
    H = x.shape[-1]
    h = max(8, int(round(H * scale)))
    y = F.interpolate(x, size=(h, h), mode="bilinear", align_corners=False, antialias=True)
    return F.interpolate(y, size=(H, H), mode="bilinear", align_corners=False)


def center_crop(x, keep):
    H = x.shape[-1]
    h = max(16, int(round(H * keep)))
    i = (H - h) // 2
    return x[:, :, i:i + h, i:i + h]


def noise(x, sigma, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (x + torch.randn(x.shape, generator=g) * sigma).clamp(0, 1)


def brightness(x, factor):
    return (x + (factor - 1) * 0.5).clamp(0, 1)


# ----------------------------------------------------------------------------- any-resolution embedding (used by the demo)
BASE = 128          # resolution the networks were trained at


@torch.no_grad()
def embed_any(enc, x, bits, alpha=1.0):
    """Compute the residual at 128x128 and upsample it onto the full-resolution image.

    The learned residual is smooth (low-frequency), so upsampling preserves it; decoding downsamples by
    the same factor. This keeps the model's trained operating point for images of any (square) size.
    """
    xs = F.interpolate(x, size=(BASE, BASE), mode="bilinear", align_corners=False, antialias=True)
    r = enc(xs, bits.view(1, -1).to(x))
    r = F.interpolate(r, size=x.shape[-2:], mode="bicubic", align_corners=False)
    return (x + alpha * r).clamp(0, 1)


@torch.no_grad()
def read_any(dec, x, work_size):
    """Decode logits from an image whose watermark was embedded at `work_size` pixels.

    The image is downsampled by work_size / 128, so a cropped image keeps the original scale."""
    f = work_size / BASE
    h, w = x.shape[-2:]
    nh, nw = max(16, round(h / f)), max(16, round(w / f))
    xs = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    return dec(xs)[0]


@torch.no_grad()
def detect(dec, x, work_sizes=(512, 384, 256, 768, 1024, 128)):
    """Blind detection: try a few embedding scales, keep the most confident decoding.

    Returns (id, score, work_size). Watermarked images score ~0.9-1.0, clean images ~0.3 (max ~0.6)."""
    best = None
    for ws in work_sizes:
        idx, sc = decode_logits(read_any(dec, x, ws))
        if best is None or sc > best[1]:
            best = (idx, sc, ws)
    return best
