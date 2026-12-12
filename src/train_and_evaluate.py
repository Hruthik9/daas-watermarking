# %% [markdown]
# # Difficulty-Aware Attack Sampling for Robust Watermarking of AI-Generated Images
# **Hruthik Sreeperumbudur** — CSCI 8110: Advanced Topics in Artificial Intelligence, Final Project
#
# ### About the project
# This project builds a deep-learning watermarking system that hides a 32-bit message inside an image
# without visibly changing it, and recovers the message even after the image has been edited (JPEG
# compression, noise, blur, resizing, cropping, brightness changes). The goal is provenance: being able
# to tell later where an image, for example an AI-generated one, came from.
#
# ### What this notebook does
# 1. **Data** — loads Imagenette photos and prepares 128x128 training and test images.
# 2. **Model** — a U-Net encoder hides the bits in the image; a CNN decoder reads them back.
# 3. **Attack layer** — during training each batch is attacked (including real and simulated JPEG) so the
#    watermark learns to survive edits.
# 4. **Training** — every model is held at the same invisibility level (33 dB PSNR) by automatically
#    balancing image quality against bit recovery. Four training schedules are compared: no attacks,
#    fixed attacks, a linear strength ramp, and our **difficulty-aware attack sampling (DAAS)**, which
#    trains more often on the attacks the model currently fails on.
# 5. **Baseline** — a classical (non-deep) DCT watermark at the same image quality.
# 6. **Evaluation** — bit accuracy, detection precision/recall/F1 and false-positive rate under 16 real
#    attacks, plus strength, capacity and removal-attack studies.
# 7. **Error-correcting code** — a Reed–Muller code that repairs flipped bits so the whole message is
#    recovered.
# 8. **Generalization** — tests on unseen MS-COCO, CIFAR-10 and Stable Diffusion (SD-Turbo) images.
# 9. **Results** — figures, tables and `results.json` are saved to the results folder.
#
# A GPU runtime is required.

# %%
# ---- 0. Setup -------------------------------------------------------------------------------
import os, io, json, math, time, random, tarfile, urllib.request, glob, zipfile, shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

SMOKE = os.environ.get("WM_SMOKE", "0") == "1"      # tiny CPU test mode (used only to check the code)

CFG = dict(
    IMG=128,                 # training / test image size
    BITS=32,                 # message length
    BATCH=32,
    EPOCHS=40,               # epochs for each of the 3 main models
    LR=1e-3,
    TARGET_PSNR=33.0,        # invisibility target for every model (dB), same operating point as HiDDeN
    CURRICULUM_FRAC=0.5,     # attack strength ramps 0 -> 1 over the first 50% of training
    N_EVAL=2000,             # test images used in evaluation
    RUN_ADAPTIVE=True,
    RUN_COCO=True,           # extra generalization test on 1,000 MS-COCO val2017 images (no training)
    N_COCO=1000,       # v2: difficulty-aware (adaptive) curriculum with an extended attack range
    RUN_CAPACITY=True,       # extra models with 16 and 64 bits
    CAPACITY_EPOCHS=20,
    AE_EPOCHS=6,             # denoising autoencoder used for the removal attack
    RUN_SD=True,             # try to generate real AI images with SD-Turbo for a cross-domain test
    N_SD=48,
    SEED=0,
)
if SMOKE:
    CFG.update(IMG=64, BATCH=16, EPOCHS=3, N_EVAL=64, N_COCO=100, CAPACITY_EPOCHS=1, AE_EPOCHS=1, RUN_SD=False)

OUT = os.environ.get("WM_OUT", "results")
if os.path.isdir("/kaggle/working"):          # Kaggle: outputs in /kaggle/working are kept after the run
    OUT = "/kaggle/working/results"
try:   # On Colab, save everything to Google Drive so a disconnect does not lose trained models.
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/CSCI8110_watermark_results"
except Exception:
    pass
os.makedirs(OUT, exist_ok=True)
print("results folder:", OUT)
# Kaggle: models trained in an earlier run can be attached as a Kaggle Dataset (model_*.pt files);
# they are copied into the results folder so training is skipped for them.
for _p in glob.glob("/kaggle/input/**/*.pt", recursive=True):
    _dst = os.path.join(OUT, os.path.basename(_p))
    if not os.path.exists(_dst):
        shutil.copy(_p, _dst)
        print("imported checkpoint:", os.path.basename(_p))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEV.type == "cuda"
if DEV.type != "cuda" and not SMOKE:
    raise RuntimeError("NO GPU! This runtime is CPU-only and training would take many hours. "
                       "Colab: Runtime -> Change runtime type -> T4 GPU.  Kaggle: Settings -> Accelerator -> GPU T4 x2.")


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


seed_all(CFG["SEED"])
print("device:", DEV, "| torch", torch.__version__, "| smoke:", SMOKE)
print(json.dumps(CFG, indent=1))

# %% [markdown]
# ## 1. Data — Imagenette (10-class subset of ImageNet, natural photos)
# Images are loaded once into memory as uint8 arrays. Training uses random 128x128 crops of 144x144
# images plus horizontal flips; testing uses fixed 128x128 center crops of the validation split.

# %%
IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"


def load_folder(files, size, crop):
    """Resize short side to `size`, center-crop to `crop`, return uint8 array N x crop x crop x 3."""
    arr = np.zeros((len(files), crop, crop, 3), np.uint8)
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        w, h = im.size
        s = size / min(w, h)
        im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - crop) // 2, (h - crop) // 2
        arr[i] = np.asarray(im.crop((l, t, l + crop, t + crop)))
    return arr


def get_data():
    cache = f"data_cache_{CFG['IMG']}.npz"
    if os.path.exists(cache):
        d = np.load(cache)
        return d["train"], d["test"]
    local = os.environ.get("WM_DATA_DIR")
    if local:      # used for local smoke test: one folder of images, split 80/20
        files = sorted(glob.glob(os.path.join(local, "**", "*.JPEG"), recursive=True))
        random.Random(0).shuffle(files)
        k = int(0.8 * len(files))
        tr_files, te_files = files[:k], files[k:]
    else:
        if not os.path.exists("imagenette2-320"):
            print("downloading Imagenette (~340 MB)...")
            urllib.request.urlretrieve(IMAGENETTE_URL, "imagenette2-320.tgz")
            with tarfile.open("imagenette2-320.tgz") as t:
                t.extractall(".")
        tr_files = sorted(glob.glob("imagenette2-320/train/*/*.JPEG"))
        te_files = sorted(glob.glob("imagenette2-320/val/*/*.JPEG"))
    big = CFG["IMG"] + CFG["IMG"] // 8
    t0 = time.time()
    train = load_folder(tr_files, big, big)
    test = load_folder(te_files, CFG["IMG"], CFG["IMG"])
    print(f"loaded {len(train)} train / {len(test)} test images in {time.time()-t0:.0f}s")
    np.savez(cache, train=train, test=test)
    return train, test


train_np, test_np = get_data()
rng_eval = np.random.RandomState(123)
eval_idx = rng_eval.choice(len(test_np), min(CFG["N_EVAL"], len(test_np)), replace=False)
TEST = torch.from_numpy(test_np[eval_idx]).permute(0, 3, 1, 2).contiguous()          # uint8, CPU
TRAIN = torch.from_numpy(train_np).permute(0, 3, 1, 2).contiguous().to(DEV)            # uint8, on GPU
print("train", tuple(TRAIN.shape), "test", tuple(TEST.shape))


def train_batches(bs):
    """Yield float [0,1] batches with random crop + flip, done on the GPU."""
    n, S, C = TRAIN.shape[0], TRAIN.shape[-1], CFG["IMG"]
    perm = torch.randperm(n, device=DEV)
    for i in range(0, n - bs + 1, bs):
        x = TRAIN[perm[i:i + bs]]
        ox, oy = random.randint(0, S - C), random.randint(0, S - C)
        x = x[:, :, oy:oy + C, ox:ox + C].float() / 255.0
        if random.random() < 0.5:
            x = x.flip(3)
        yield x


def rand_bits(b, L):
    return torch.randint(0, 2, (b, L), device=DEV).float()

# %% [markdown]
# ## 2. Model — U-Net encoder + size-agnostic CNN decoder
# The message is mapped by a linear layer to a small 16x16 "message map" that is upsampled and
# concatenated at every decoder scale of the U-Net, so the bits are spread over the whole image.
# The encoder outputs a bounded residual `r = tanh(.)`; the watermarked image is
# `x_w = clip(x + alpha * r)`, where `alpha` is a strength knob we can change at test time.
# The decoder ends in global average pooling, so it can read the message from images of any size
# (needed for the crop attack).

# %%
def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, L, c=32):
        super().__init__()
        self.fc = nn.Linear(L, 4 * 16 * 16)
        self.d1 = nn.Sequential(cbr(3, c), cbr(c, c))              # H
        self.d2 = cbr(c, 2 * c, 2)                                  # H/2
        self.d3 = cbr(2 * c, 4 * c, 2)                              # H/4
        self.d4 = cbr(4 * c, 4 * c, 2)                              # H/8
        self.b = nn.Sequential(cbr(4 * c + 4, 4 * c), cbr(4 * c, 4 * c))
        self.u3 = nn.Sequential(cbr(8 * c + 4, 4 * c), cbr(4 * c, 2 * c))
        self.u2 = nn.Sequential(cbr(4 * c + 4, 2 * c), cbr(2 * c, c))
        self.u1 = nn.Sequential(cbr(2 * c + 4 + 3, c), cbr(c, c))
        self.out = nn.Conv2d(c, 3, 1)
        nn.init.normal_(self.out.weight, std=1e-3); nn.init.zeros_(self.out.bias)   # start near zero (no tanh saturation)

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
        return torch.tanh(self.out(u1))                              # residual in [-1, 1]


class Decoder(nn.Module):
    def __init__(self, L, c=64):
        super().__init__()
        self.f = nn.Sequential(cbr(3, c), cbr(c, c), cbr(c, c, 2), cbr(c, 2 * c), cbr(2 * c, 2 * c, 2),
                               cbr(2 * c, 2 * c), cbr(2 * c, 4 * c, 2), cbr(4 * c, 4 * c),
                               nn.Conv2d(4 * c, L, 1))

    def forward(self, x):
        return self.f(x * 2 - 1).mean((2, 3))                       # logits, one per bit


def embed(enc, x, m, alpha=1.0):
    return (x + alpha * enc(x, m)).clamp(0, 1)


def psnr(a, b):
    mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


def ssim(a, b):
    """Mean SSIM per image (11x11 Gaussian window, on RGB channels)."""
    g = torch.exp(-(torch.arange(11, device=a.device) - 5.0) ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    f = lambda t: F.conv2d(t, w, groups=3)
    mu1, mu2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))
    return m.flatten(1).mean(1)

# %% [markdown]
# ## 3. Noise layer — attacks used during training (and their real versions used for testing)
# **JPEG.** Training uses a 50/50 mix of (a) a differentiable JPEG simulation — RGB->YCbCr, 8x8 DCT,
# quantization with the standard JPEG tables, smooth rounding `round(x) + (x - round(x))^3` — and
# (b) *real* PIL JPEG with a straight-through estimator: forward = real JPEG, backward = identity.
# Testing always uses real PIL JPEG.
#
# **Attack strength.** Every attack has a strength `s` in [0, 1]. With the linear ramp (and DAAS), `s` grows
# linearly from 0 to 1 over the first half of training. The "fixed" baseline uses `s = 1` from the start;
# "no-noise" uses identity only. DAAS additionally chooses *which* attack to apply, sampling the attacks
# with the highest current error more often.

# %%
_QY = torch.tensor([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                    [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                    [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                    [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_QC = torch.full((8, 8), 99.0); _QC[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66],
                                                             [24, 26, 56, 99], [47, 66, 99, 99]], dtype=torch.float32)
_D = torch.zeros(8, 8)
for k in range(8):
    for n in range(8):
        _D[k, n] = (math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)) * math.cos(math.pi * (2 * n + 1) * k / 16)


def _qscale(q):
    return (5000 / q if q < 50 else 200 - 2 * q) / 100.0


def jpeg_sim(x, q):
    """Differentiable JPEG approximation (no chroma subsampling). x in [0,1], size multiple of 8."""
    B, _, H, W = x.shape
    D, QY, QC = _D.to(x), _QY.to(x), _QC.to(x)
    sc = _qscale(q)
    QY = (QY * sc).clamp(1, 255); QC = (QC * sc).clamp(1, 255)
    r, g, b = x[:, 0] * 255, x[:, 1] * 255, x[:, 2] * 255
    ycc = torch.stack([0.299 * r + 0.587 * g + 0.114 * b - 128,
                       -0.168736 * r - 0.331264 * g + 0.5 * b,
                       0.5 * r - 0.418688 * g - 0.081312 * b], 1)
    blk = ycc.view(B, 3, H // 8, 8, W // 8, 8).permute(0, 1, 2, 4, 3, 5)      # B,3,h,w,8,8
    coef = D @ blk @ D.T
    Q = torch.stack([QY, QC, QC]).view(1, 3, 1, 1, 8, 8)
    z = coef / Q
    zr = torch.round(z)
    z = zr + (z - zr) ** 3                                                    # smooth rounding
    blk = D.T @ (z * Q) @ D
    ycc = blk.permute(0, 1, 2, 4, 3, 5).reshape(B, 3, H, W)
    y, cb, cr = ycc[:, 0] + 128, ycc[:, 1], ycc[:, 2]
    rgb = torch.stack([y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb], 1) / 255
    return rgb.clamp(0, 1)


def jpeg_real(x, q):
    """Real JPEG through PIL (not differentiable)."""
    out = []
    xs = (x.detach().float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    for im in xs:
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=int(q))
        out.append(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).float().div(255).to(x.device)


def jpeg_ste(x, q):
    return x + (jpeg_real(x, q) - x).detach()


def gblur(x, sigma):
    k = max(3, int(2 * round(3 * sigma) + 1))
    t = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).expand(3, 1, 1, k), groups=3)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).expand(3, 1, k, 1), groups=3)


def resize_attack(x, scale):
    H = x.shape[-1]
    h = max(8, int(round(H * scale)))
    y = F.interpolate(x, size=(h, h), mode="bilinear", align_corners=False, antialias=True)
    return F.interpolate(y, size=(H, H), mode="bilinear", align_corners=False)


def crop_attack(x, keep):
    """Keep a random square region with side = keep * H (output is smaller)."""
    H = x.shape[-1]
    h = max(16, int(round(H * keep)))
    i, j = random.randint(0, H - h), random.randint(0, H - h)
    return x[:, :, i:i + h, j:j + h]


def dropout_attack(xw, x, p):
    """Replace a random fraction p of pixels by the original (un-watermarked) pixels."""
    mask = (torch.rand(xw.shape[0], 1, *xw.shape[2:], device=xw.device) < p).float()
    return xw * (1 - mask) + x * mask


def color_attack(x, bright, contrast):
    mean = x.mean((1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean + (bright - 1) * 0.5).clamp(0, 1)


TRAIN_ATTACKS = ["identity", "jpeg", "noise", "blur", "resize", "crop", "dropout", "color"]


def train_noise(xw, x, s, mode, probs=None):
    """Apply one random attack per batch with strength s in [0,1].
    mode 'adaptive': attack type drawn from `probs` and an extended (harder) range for JPEG and crop."""
    if mode == "none":
        return xw, "identity"
    hard = mode == "adaptive"
    a = random.choices(TRAIN_ATTACKS, weights=probs)[0] if probs is not None else random.choice(TRAIN_ATTACKS)
    u = random.random()
    if a == "identity":
        return xw, a
    if a == "jpeg":
        q = int(round(100 - (75 if hard else 50) * s * u))   # quality in [100-50s,100] (adaptive: [100-75s,100])
        q = max(q, 10)
        return (jpeg_ste(xw, q) if random.random() < 0.5 else jpeg_sim(xw, q)), a
    if a == "noise":
        return (xw + torch.randn_like(xw) * 0.08 * s * u).clamp(0, 1), a
    if a == "blur":
        return gblur(xw, 0.1 + 1.9 * s * u), a
    if a == "resize":
        return resize_attack(xw, 1 - 0.5 * s * u), a
    if a == "crop":
        return crop_attack(xw, 1 - (0.6 if hard else 0.5) * s * u), a   # adaptive: keep down to 40% side
    if a == "dropout":
        return dropout_attack(xw, x, 0.5 * s * u), a
    if a == "color":
        sign = 1 if random.random() < 0.5 else -1
        return color_attack(xw, 1 + sign * 0.3 * s * u, 1 - sign * 0.3 * s * random.random()), a
    raise ValueError(a)


# Fixed, *real* attacks used for testing (name -> function(xw, x)).
EVAL_ATTACKS = {
    "Identity":        lambda xw, x: xw,
    "JPEG-90":         lambda xw, x: jpeg_real(xw, 90),
    "JPEG-70":         lambda xw, x: jpeg_real(xw, 70),
    "JPEG-50":         lambda xw, x: jpeg_real(xw, 50),
    "JPEG-30":         lambda xw, x: jpeg_real(xw, 30),
    "Noise s=0.04":    lambda xw, x: (xw + torch.randn_like(xw) * 0.04).clamp(0, 1),
    "Noise s=0.08":    lambda xw, x: (xw + torch.randn_like(xw) * 0.08).clamp(0, 1),
    "Blur s=1":        lambda xw, x: gblur(xw, 1.0),
    "Blur s=2":        lambda xw, x: gblur(xw, 2.0),
    "Resize 0.75":     lambda xw, x: resize_attack(xw, 0.75),
    "Resize 0.5":      lambda xw, x: resize_attack(xw, 0.5),
    "Crop 70%":        lambda xw, x: crop_attack(xw, 0.7),
    "Crop 50%":        lambda xw, x: crop_attack(xw, 0.5),
    "Dropout 30%":     lambda xw, x: dropout_attack(xw, x, 0.3),
    "Bright x1.3":     lambda xw, x: color_attack(xw, 1.3, 1.0),
    "Contrast x0.7":   lambda xw, x: color_attack(xw, 1.0, 0.7),
    "Combined":        lambda xw, x: jpeg_real(resize_attack((xw + torch.randn_like(xw) * 0.02).clamp(0, 1), 0.75), 70),
}

# %% [markdown]
# ## 4. Training with attack schedules (fixed, linear ramp, DAAS) and a PSNR constraint
# Loss: `L = BCE(decoder(noise(x_w)), m) + lambda * MSE(x_w, x)`.
#
# Instead of hand-tuning `lambda`, we treat invisibility as a constraint `PSNR(x_w, x) >= 35 dB` and
# update `lambda` like a Lagrange multiplier after every step:
# `lambda <- lambda * exp(eta * (35 - PSNR_batch))`. If the image is too visible, `lambda` grows;
# if it is cleaner than needed, `lambda` shrinks and the model spends the slack on robustness.

# %%
def train_model(name, noise_mode, epochs, L=None, log_every=1):
    """noise_mode: 'none' | 'fixed' | 'curriculum' | 'adaptive'."""
    L = L or CFG["BITS"]
    seed_all(CFG["SEED"])
    enc, dec = Encoder(L).to(DEV), Decoder(L).to(DEV)
    ckpt = f"{OUT}/model_{name}.pt"
    if os.path.exists(ckpt):           # resume: model already trained in an earlier session
        d = torch.load(ckpt, map_location=DEV, weights_only=False)
        enc.load_state_dict(d["enc"]); dec.load_state_dict(d["dec"]); enc.eval(); dec.eval()
        print(f"[{name}] loaded existing checkpoint, skipping training")
        return enc, dec, d["hist"]
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=CFG["LR"])
    steps_per_epoch = TRAIN.shape[0] // CFG["BATCH"]
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=CFG["LR"], total_steps=total, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    # Phase 1 (lambda = 0): encoder/decoder first learn to communicate (bit-acc EMA > 0.85).
    # Phase 2: the dual update raises lambda until the PSNR target is met, and (for the curriculum)
    # attack strength ramps from 0 to 1 over CURRICULUM_FRAC of the remaining steps.
    lam, eta, ema, click = 0.0, 0.002, 0.5, None
    hist = dict(epoch=[], bit_acc=[], psnr=[], lam=[], s=[], time=[], click_step=None, probs=[])
    # DAAS: running error rate per attack type -> sampling probabilities
    err = {a: 0.5 for a in TRAIN_ATTACKS}

    def attack_probs():
        tot = sum(err.values()) + 1e-8
        return [0.5 / len(TRAIN_ATTACKS) + 0.5 * err[a] / tot for a in TRAIN_ATTACKS]
    step, t0, start_ep = 0, time.time(), 0
    part = f"{OUT}/partial_{name}.pt"
    if os.path.exists(part):            # resume in the middle of training after a disconnect
        d = torch.load(part, map_location=DEV, weights_only=False)
        enc.load_state_dict(d["enc"]); dec.load_state_dict(d["dec"]); opt.load_state_dict(d["opt"])
        sched.load_state_dict(d["sched"]); scaler.load_state_dict(d["scaler"])
        lam, ema, click, step, hist, start_ep = d["lam"], d["ema"], d["click"], d["step"], d["hist"], d["ep"] + 1
        err.update(d.get("err", {}))
        t0 = time.time() - (hist["time"][-1] if hist["time"] else 0)
        print(f"[{name}] resuming from epoch {start_ep + 1}")
    for ep in range(start_ep, epochs):
        ep_t0 = time.time()
        enc.train(); dec.train()
        acc_sum = ps_sum = n = 0
        for x in train_batches(CFG["BATCH"]):
            if noise_mode in ("curriculum", "adaptive"):
                s = 0.0 if click is None else min(1.0, (step - click) / max(1, CFG["CURRICULUM_FRAC"] * (total - click)))
            elif noise_mode == "fixed":
                s = 1.0
            else:
                s = 0.0
            m = rand_bits(x.shape[0], L)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=USE_AMP):
                xw = embed(enc, x, m)
            xw = xw.float()
            xn, att = train_noise(xw, x, s, noise_mode, attack_probs() if (noise_mode == "adaptive" and click is not None) else None)
            with torch.autocast(DEV.type, dtype=torch.float16, enabled=USE_AMP):
                logits = dec(xn)
            logits = logits.float()
            l_msg = F.binary_cross_entropy_with_logits(logits, m)
            l_img = F.mse_loss(xw, x)
            loss = l_msg + lam * l_img
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            with torch.no_grad():
                p = psnr(xw, x).mean().item()
                acc = ((logits > 0).float() == m).float().mean().item()
                ema = 0.98 * ema + 0.02 * acc
                if att in err:
                    err[att] = 0.95 * err[att] + 0.05 * (1 - acc)
                if click is None and (ema > 0.85 or step >= 0.4 * total):
                    click, lam = step, 1.0
                    hist["click_step"] = step
                    print(f"[{name}] communication established at step {step} (bit-acc EMA {ema:.3f}); PSNR constraint on")
                if click is not None:                                  # dual update of lambda
                    lam = float(np.clip(lam * math.exp(eta * (CFG["TARGET_PSNR"] - p)), 1e-2, 1e6))
                acc_sum += acc; ps_sum += p; n += 1
            step += 1
        hist["epoch"].append(ep + 1); hist["bit_acc"].append(acc_sum / n); hist["psnr"].append(ps_sum / n)
        hist["lam"].append(lam); hist["s"].append(s); hist["time"].append(time.time() - t0)
        hist["probs"].append(attack_probs())
        torch.save(dict(enc=enc.state_dict(), dec=dec.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), lam=lam, ema=ema, click=click, step=step, hist=hist, ep=ep, err=err), part + ".tmp")
        os.replace(part + ".tmp", part)                                # save progress every epoch
        if ep == start_ep:
            print(f"[{name}] one epoch takes {time.time()-ep_t0:.0f}s -> about "
                  f"{(time.time()-ep_t0)*(epochs-ep)/60:.0f} min left for this model")
        if (ep + 1) % log_every == 0 or ep == epochs - 1:
            print(f"[{name}] ep {ep+1:3d}/{epochs}  train bit-acc {acc_sum/n:.4f}  PSNR {ps_sum/n:5.2f}  "
                  f"lambda {lam:9.1f}  s {s:.2f}  {time.time()-t0:6.0f}s")
    torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(), "L": L, "lam": lam, "hist": hist}, ckpt)
    if os.path.exists(part):
        os.remove(part)
    enc.eval(); dec.eval()
    return enc, dec, hist


MODELS, HISTS = {}, {}
RUNS = [("no_noise", "none"), ("fixed", "fixed"), ("curriculum", "curriculum")]
if CFG["RUN_ADAPTIVE"]:
    RUNS.append(("adaptive", "adaptive"))
for name, mode in RUNS:
    enc, dec, hist = train_model(name, mode, CFG["EPOCHS"])
    MODELS[name], HISTS[name] = (enc, dec), hist
with open(f"{OUT}/train_history.json", "w") as f:
    json.dump(HISTS, f, indent=1)

# %% [markdown]
# ## 5. Classical baseline — DCT quantization-index-modulation (QIM)
# A standard non-learned watermark: each bit is written into one mid-frequency DCT coefficient of
# several 8x8 luminance blocks (repeated for redundancy) by quantizing it to an even/odd lattice;
# decoding uses a majority vote. The step size `delta` is calibrated so the baseline also has
# PSNR ~ 35 dB, the same as the deep models.

# %%
class DCTQIM:
    def __init__(self, L, delta, coef=(2, 3)):
        self.L, self.delta, self.coef = L, delta, coef

    def _blocks(self, y):
        B, H, W = y.shape
        h, w = H // 8, W // 8
        blk = y[:, :h * 8, :w * 8].reshape(B, h, 8, w, 8).permute(0, 1, 3, 2, 4)
        D = _D.to(y)
        return D @ blk @ D.T, (h, w)

    def _unblocks(self, c, shape):
        D = _D.to(c)
        blk = D.T @ c @ D
        B, h, w = blk.shape[:3]
        return blk.permute(0, 1, 3, 2, 4).reshape(B, h * 8, w * 8)

    def _assign(self, h, w):
        nb = h * w
        return torch.arange(nb) % self.L                               # block -> bit index

    def embed(self, x, m):
        x = x.clone()
        y = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        c, (h, w) = self._blocks(y * 255)
        bit_of = self._assign(h, w).to(x.device).view(h, w)
        b = m[:, bit_of]                                               # B,h,w
        v = c[..., self.coef[0], self.coef[1]]
        d = self.delta
        q = torch.round((v - b * d / 2) / d) * d + b * d / 2           # dithered QIM
        c2 = c.clone(); c2[..., self.coef[0], self.coef[1]] = q
        y2 = self._unblocks(c2, None) / 255
        dy = torch.zeros_like(y); dy[:, :h * 8, :w * 8] = y2 - y[:, :h * 8, :w * 8]
        return (x + dy[:, None]).clamp(0, 1)

    def decode(self, x):
        H = CFG["IMG"]
        if x.shape[-1] != H:
            x = F.interpolate(x, size=(H, H), mode="bilinear", align_corners=False)
        y = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        c, (h, w) = self._blocks(y * 255)
        v = c[..., self.coef[0], self.coef[1]]
        d = self.delta
        e0 = (v - torch.round(v / d) * d).abs()
        e1 = (v - d / 2 - torch.round((v - d / 2) / d) * d).abs()
        vote = (e1 < e0).float().flatten(1)                            # B, nb
        bit_of = self._assign(h, w).to(x.device)
        out = torch.zeros(x.shape[0], self.L, device=x.device)
        cnt = torch.zeros(self.L, device=x.device)
        out.index_add_(1, bit_of, vote); cnt.index_add_(0, bit_of, torch.ones_like(bit_of, dtype=torch.float))
        return (out / cnt - 0.5) * 10                                  # pseudo-logits


def calibrate_qim(L):
    xs = TEST[:128].float().div(255).to(DEV)
    m = rand_bits(xs.shape[0], L)
    lo, hi = 1.0, 200.0
    for _ in range(30):
        mid = (lo + hi) / 2
        p = psnr(DCTQIM(L, mid).embed(xs, m), xs).mean().item()
        lo, hi = (mid, hi) if p > CFG["TARGET_PSNR"] else (lo, mid)
    return DCTQIM(L, lo)


QIM = calibrate_qim(CFG["BITS"])
print("QIM delta calibrated to", round(QIM.delta, 2))

# %% [markdown]
# ## 6. Evaluation on held-out images with *real* attacks
# Metrics: **bit accuracy**; **PSNR / SSIM** of the watermarked image; and a provenance metric —
# **TPR @ FPR ~ 1e-4**: an image counts as "detected" if at least `T` of the 32 bits match, where `T`
# is chosen so that a random (un-watermarked) image passes with probability < 1e-4 (binomial tail).

# %%
from math import comb


def detect_threshold(L, fpr=1e-4):
    for T in range(L + 1):
        tail = sum(comb(L, k) for k in range(T, L + 1)) / 2 ** L
        if tail < fpr:
            return T
    return L


@torch.no_grad()
def evaluate(method, L, alpha=1.0, attacks=EVAL_ATTACKS, images=None, bs=100, seed=7, negatives=False):
    """method: (enc, dec) tuple or DCTQIM instance. Returns dict of metrics."""
    images = TEST if images is None else images
    g = torch.Generator().manual_seed(seed)
    T = detect_threshold(L)
    res = {a: dict(bit_acc=0.0, detect=0.0, fp=0.0) for a in attacks}
    ps, ss, n = 0.0, 0.0, 0
    for i in range(0, len(images), bs):
        x = images[i:i + bs].float().div(255).to(DEV)
        m = torch.randint(0, 2, (x.shape[0], L), generator=g).float().to(DEV)
        if isinstance(method, DCTQIM):
            xw = method.embed(x, m); dec_fn = method.decode
        else:
            enc, dec = method
            xw = embed(enc, x, m, alpha); dec_fn = dec
        xw = (xw * 255).round() / 255                                    # quantize to 8-bit, as when saved
        ps += psnr(xw, x).sum().item(); ss += ssim(xw, x).sum().item(); n += x.shape[0]
        random.seed(seed + i)
        torch.manual_seed(seed + i)
        for a, fn in attacks.items():
            y = fn(xw, x)
            correct = ((dec_fn(y) > 0).float() == m).float().sum(1)
            res[a]["bit_acc"] += (correct / L).sum().item()
            res[a]["detect"] += (correct >= T).float().sum().item()
            if negatives:   # same attack on the CLEAN image: should NOT be detected
                yc = fn(x, x)
                res[a]["fp"] += ((((dec_fn(yc) > 0).float() == m).float().sum(1)) >= T).float().sum().item()
    for a in res:
        tp, fp = res[a]["detect"], res[a]["fp"]
        r = res[a]
        r["bit_acc"] /= n; r["recall"] = tp / n; r["fpr"] = fp / n
        r["precision"] = tp / (tp + fp) if tp + fp > 0 else 1.0
        r["f1"] = 2 * r["precision"] * r["recall"] / (r["precision"] + r["recall"] + 1e-12)
        r["accuracy"] = (tp + (n - fp)) / (2 * n)            # balanced: n watermarked + n clean images
        r["detect"] = r["recall"]
    return dict(psnr=ps / n, ssim=ss / n, attacks=res, threshold=T)


@torch.no_grad()
def false_positive_rate(method, L, bs=100):
    """Decode UN-watermarked images and check how often they pass the detection threshold."""
    T = detect_threshold(L); g = torch.Generator().manual_seed(99); hits = n = 0
    for i in range(0, len(TEST), bs):
        x = TEST[i:i + bs].float().div(255).to(DEV)
        m = torch.randint(0, 2, (x.shape[0], L), generator=g).float().to(DEV)
        d = method.decode(x) if isinstance(method, DCTQIM) else method[1](x)
        hits += (((d > 0).float() == m).float().sum(1) >= T).sum().item(); n += x.shape[0]
    return hits / n


RESULTS = {"config": CFG}
METHODS = {"DCT-QIM (classical)": QIM, "Deep, no noise": MODELS["no_noise"],
           "Deep, fixed noise": MODELS["fixed"], "Deep, linear ramp": MODELS["curriculum"]}
if "adaptive" in MODELS:
    METHODS["Deep, DAAS (ours)"] = MODELS["adaptive"]
BEST = "Deep, DAAS (ours)" if "adaptive" in MODELS else "Deep, linear ramp"
RESULTS["main"] = {}
for k, mth in METHODS.items():
    t0 = time.time()
    r = evaluate(mth, CFG["BITS"], negatives=True)
    r["fpr_clean"] = false_positive_rate(mth, CFG["BITS"])
    RESULTS["main"][k] = r
    print(f"{k:26s} PSNR {r['psnr']:.2f}  SSIM {r['ssim']:.4f}  FPR(clean) {r['fpr_clean']:.4f}  ({time.time()-t0:.0f}s)")


def table(main, key="bit_acc"):
    names = list(main.keys()); atts = list(EVAL_ATTACKS.keys())
    lines = ["| Attack | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines.append("| PSNR (dB) | " + " | ".join(f"{main[n]['psnr']:.2f}" for n in names) + " |")
    lines.append("| SSIM | " + " | ".join(f"{main[n]['ssim']:.4f}" for n in names) + " |")
    for a in atts:
        lines.append(f"| {a} | " + " | ".join(f"{100*main[n]['attacks'][a][key]:.1f}" for n in names) + " |")
    return "\n".join(lines)


T_BIT = table(RESULTS["main"], "bit_acc"); T_DET = table(RESULTS["main"], "detect")
T_F1 = table(RESULTS["main"], "f1"); T_PREC = table(RESULTS["main"], "precision"); T_ACC = table(RESULTS["main"], "accuracy")
for nm, tb in [("f1", T_F1), ("precision", T_PREC), ("det_accuracy", T_ACC)]:
    with open(f"{OUT}/table_{nm}.md", "w") as f: f.write(tb)
print("\nDetection F1 (%)\n" + T_F1)
print("\nBit accuracy (%)\n" + T_BIT)
print("\nDetection rate (%) at threshold", RESULTS["main"][BEST]["threshold"], "/", CFG["BITS"], "\n" + T_DET)
with open(f"{OUT}/table_bit_accuracy.md", "w") as f: f.write(T_BIT)
with open(f"{OUT}/table_detection.md", "w") as f: f.write(T_DET)

# %% [markdown]
# ## 7. Strength trade-off — changing `alpha` at test time (no retraining)
# Scaling the residual trades invisibility (PSNR) against robustness.

# %%
ALPHAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
SWEEP_ATT = {k: EVAL_ATTACKS[k] for k in ["Identity", "JPEG-50", "JPEG-30", "Blur s=2", "Combined"]}
RESULTS["strength"] = {}
for mk in [k for k in ["fixed", "curriculum", "adaptive"] if k in MODELS]:
    RESULTS["strength"][mk] = []
    for a in ALPHAS:
        r = evaluate(MODELS[mk], CFG["BITS"], alpha=a, attacks=SWEEP_ATT)
        RESULTS["strength"][mk].append(dict(alpha=a, psnr=r["psnr"], ssim=r["ssim"],
                                            **{k: v["bit_acc"] for k, v in r["attacks"].items()}))
        print(f"{mk:10s} alpha {a:4.2f}  PSNR {r['psnr']:.2f}  JPEG-50 {r['attacks']['JPEG-50']['bit_acc']:.4f}  "
              f"Combined {r['attacks']['Combined']['bit_acc']:.4f}")

# %% [markdown]
# ## 8. Capacity — 16 vs 32 vs 64 bits (linear-ramp models)

# %%
RESULTS["capacity"] = {}
CAP_MODELS = {}
CAP_ATT = {k: EVAL_ATTACKS[k] for k in ["Identity", "JPEG-50", "Noise s=0.08", "Blur s=2", "Crop 50%", "Combined"]}
if CFG["RUN_CAPACITY"]:
    for L in [16, 64]:
        enc, dec, _ = train_model(f"curriculum_{L}bits", "curriculum", CFG["CAPACITY_EPOCHS"], L=L, log_every=5)
        CAP_MODELS[L] = (enc, dec)
        r = evaluate((enc, dec), L, attacks=CAP_ATT)
        RESULTS["capacity"][L] = dict(psnr=r["psnr"], **{k: v["bit_acc"] for k, v in r["attacks"].items()})
    r = evaluate(MODELS["curriculum"], CFG["BITS"], attacks=CAP_ATT)
    RESULTS["capacity"][CFG["BITS"]] = dict(psnr=r["psnr"], **{k: v["bit_acc"] for k, v in r["attacks"].items()})
    RESULTS["capacity"] = dict(sorted(RESULTS["capacity"].items()))
    for L, v in RESULTS["capacity"].items():
        print(L, "bits:", {k: round(x, 4) for k, x in v.items()})
    print("note: the 16/64-bit models train for", CFG["CAPACITY_EPOCHS"], "epochs vs", CFG["EPOCHS"], "for 32 bits")

# %% [markdown]
# ## 9. Removal attack — "wash" the image through a denoising autoencoder
# An attacker who does not know our model can try to regenerate the image: we train a convolutional
# denoising autoencoder (same idea as Assignment 1) on clean images, then pass watermarked images
# through it, with and without adding noise first. A strong removal attack lowers bit accuracy
# while keeping the image looking the same.

# %%
class DenoiseAE(nn.Module):
    def __init__(self, c=64):
        super().__init__()
        self.e = nn.Sequential(cbr(3, c), cbr(c, c, 2), cbr(c, 2 * c), cbr(2 * c, 2 * c, 2), cbr(2 * c, 2 * c))
        self.d = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), cbr(2 * c, c),
                               nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), cbr(c, c),
                               nn.Conv2d(c, 3, 3, 1, 1))

    def forward(self, x):
        return (x + self.d(self.e(x))).clamp(0, 1)


seed_all(1)
ae = DenoiseAE().to(DEV)
opt = torch.optim.Adam(ae.parameters(), 1e-3)
for ep in range(CFG["AE_EPOCHS"]):
    tot = n = 0
    for x in train_batches(CFG["BATCH"]):
        sig = torch.rand(x.shape[0], 1, 1, 1, device=DEV) * 0.1
        loss = F.mse_loss(ae((x + torch.randn_like(x) * sig).clamp(0, 1)), x)
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); n += 1
    print(f"denoising AE ep {ep+1}: mse {tot/n:.5f}")
ae.eval()

REMOVAL = {
    "AE regeneration":            lambda xw, x: ae(xw),
    "Noise 0.05 + AE":            lambda xw, x: ae((xw + torch.randn_like(xw) * 0.05).clamp(0, 1)),
    "Noise 0.10 + AE":            lambda xw, x: ae((xw + torch.randn_like(xw) * 0.10).clamp(0, 1)),
    "Noise 0.10 + AE + JPEG-70":  lambda xw, x: jpeg_real(ae((xw + torch.randn_like(xw) * 0.10).clamp(0, 1)), 70),
}


@torch.no_grad()
def removal_quality():
    """PSNR of the attacked image vs. the clean original (how much the attack damages the picture)."""
    x = TEST[:200].float().div(255).to(DEV)
    torch.manual_seed(0)
    return {k: psnr(fn(x, x), x).mean().item() for k, fn in REMOVAL.items()}


RESULTS["removal"] = {"attack_psnr_vs_original": removal_quality()}
for k, mth in METHODS.items():
    r = evaluate(mth, CFG["BITS"], attacks=REMOVAL)
    RESULTS["removal"][k] = {a: v["bit_acc"] for a, v in r["attacks"].items()}
    print(f"{k:26s}", {a: round(v, 4) for a, v in RESULTS["removal"][k].items()})
print("image PSNR after each removal attack:", {k: round(v, 2) for k, v in RESULTS["removal"]["attack_psnr_vs_original"].items()})

# %% [markdown]
# ## 10. Cross-domain test — real AI-generated images (SD-Turbo) and CIFAR-10
# The models were trained only on natural photos. Here we watermark images produced by a diffusion
# model (the actual use case: tagging AI-generated content) and low-resolution CIFAR-10 images.
# If SD-Turbo cannot be downloaded the notebook skips it automatically.

# %%
CROSS = {}
try:
    import torchvision
    cif = torchvision.datasets.CIFAR10("cifar", train=False, download=True)
    sel = np.random.RandomState(0).choice(len(cif), 500, replace=False)
    c = torch.from_numpy(cif.data[sel]).permute(0, 3, 1, 2).float()
    c = F.interpolate(c, size=(CFG["IMG"], CFG["IMG"]), mode="bicubic", align_corners=False).clamp(0, 255)
    CROSS["CIFAR-10 (upscaled)"] = c.round().byte()
except Exception as e:
    print("CIFAR-10 skipped:", e)

SD_PROMPTS = ["a photo of a red sports car on a mountain road", "a portrait of an old fisherman, golden hour",
              "a bowl of ramen on a wooden table", "a futuristic city skyline at night, neon lights",
              "a golden retriever playing in the snow", "an oil painting of a lighthouse in a storm",
              "a cozy living room with plants and sunlight", "a macro photo of a colorful butterfly",
              "a astronaut riding a horse on the moon", "a watercolor painting of a mountain lake",
              "a plate of sushi, studio lighting", "a medieval castle on a cliff, fantasy art"]
if CFG["RUN_SD"] and DEV.type == "cuda":
    try:
        os.system("pip -q install diffusers transformers accelerate > /dev/null 2>&1")
        from diffusers import AutoPipelineForText2Image
        pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float16).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        imgs = []
        for i in range(CFG["N_SD"]):
            p = SD_PROMPTS[i % len(SD_PROMPTS)]
            im = pipe(prompt=p, num_inference_steps=1, guidance_scale=0.0,
                      generator=torch.Generator("cuda").manual_seed(i)).images[0]
            imgs.append(np.asarray(im.resize((CFG["IMG"], CFG["IMG"]), Image.BICUBIC)))
        CROSS["SD-Turbo generated"] = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).contiguous()
        Image.fromarray(np.concatenate(imgs[:8], 1)).save(f"{OUT}/sd_samples.png")
        del pipe; torch.cuda.empty_cache()
    except Exception as e:
        print("SD-Turbo skipped:", repr(e)[:300])

RESULTS["cross_domain"] = {}
XATT = {k: EVAL_ATTACKS[k] for k in ["Identity", "JPEG-70", "JPEG-50", "Blur s=1", "Crop 70%", "Combined"]}
for dname, imgs in CROSS.items():
    RESULTS["cross_domain"][dname] = {}
    for k in [k for k in ["DCT-QIM (classical)", "Deep, fixed noise", "Deep, linear ramp", "Deep, DAAS (ours)"] if k in METHODS]:
        r = evaluate(METHODS[k], CFG["BITS"], attacks=XATT, images=imgs, bs=50)
        RESULTS["cross_domain"][dname][k] = dict(psnr=r["psnr"], **{a: v["bit_acc"] for a, v in r["attacks"].items()})
        print(f"{dname:22s} {k:26s} PSNR {r['psnr']:.2f}",
              {a: round(v['bit_acc'], 3) for a, v in r['attacks'].items()})

# %% [markdown]
# ## 10b. Error-correcting code (Reed–Muller RM(2,5)) and stress tests
# Instead of 32 raw bits we embed a 16-bit payload encoded with the RM(2,5) code (length 32, 16 data
# bits, minimum distance 8). Decoding is soft maximum-likelihood: among all 2^16 codewords we pick the one
# whose +/-1 pattern best matches the decoder's soft outputs tanh(logit/2). No retraining is needed, because
# the networks were trained on arbitrary 32-bit messages. We report how often the **whole** message is
# recovered exactly, which is what matters for identifying an image. As a same-payload baseline we use the
# 16-bit model from the capacity study (16 raw bits, no code).

# %%
def rm25_generator():
    pts = torch.tensor([[(i >> k) & 1 for k in range(5)] for i in range(32)], dtype=torch.float32)
    rows = [torch.ones(32)] + [pts[:, i] for i in range(5)] + \
           [pts[:, i] * pts[:, j] for i in range(5) for j in range(i + 1, 5)]
    return torch.stack(rows)                                            # 16 x 32


G_RM = rm25_generator()
U_ALL = torch.tensor([[(i >> k) & 1 for k in range(16)] for i in range(2 ** 16)], dtype=torch.float32)
CODEBOOK = (U_ALL @ G_RM) % 2                                           # 65536 x 32
CB_PM = (CODEBOOK * 2 - 1).to(DEV)
print("RM(2,5): rank", int(torch.linalg.matrix_rank(G_RM)), "| min distance", int(CODEBOOK[1:].sum(1).min()))

STRESS = {
    "JPEG-20":             lambda xw, x: jpeg_real(xw, 20),
    "Crop 40%":            lambda xw, x: crop_attack(xw, 0.4),
    "Crop 70% + JPEG-50":  lambda xw, x: jpeg_real(crop_attack(xw, 0.7), 50),
}
ECC_ATT = {k: EVAL_ATTACKS[k] for k in ["Identity", "JPEG-50", "JPEG-30", "Noise s=0.08", "Crop 70%", "Crop 50%", "Combined"]}
ECC_ATT.update(STRESS)


@torch.no_grad()
def eval_ecc(method, attacks, bs=100, seed=11):
    g = torch.Generator().manual_seed(seed)
    res = {a: dict(bit_acc=0.0, word32=0.0, payload16=0.0) for a in attacks}
    n = 0
    enc, dec = method
    for i in range(0, len(TEST), bs):
        x = TEST[i:i + bs].float().div(255).to(DEV)
        u = torch.randint(0, 2, (x.shape[0], 16), generator=g).float()
        c = ((u @ G_RM) % 2).to(DEV)
        xw = (embed(enc, x, c) * 255).round() / 255
        random.seed(seed + i); torch.manual_seed(seed + i)
        for a, fn in attacks.items():
            lo = dec(fn(xw, x)).float()
            hard = (lo > 0).float()
            res[a]["bit_acc"] += (hard == c).float().mean(1).sum().item()
            res[a]["word32"] += (hard == c).all(1).float().sum().item()
            idx = (torch.tanh(lo / 2) @ CB_PM.T).argmax(1).cpu()
            res[a]["payload16"] += (U_ALL[idx] == u).all(1).float().sum().item()
        n += x.shape[0]
    return {a: {k: v / n for k, v in r.items()} for a, r in res.items()}


@torch.no_grad()
def eval_word(method, L, attacks, bs=100, seed=11):
    """Exact-message recovery for an uncoded L-bit model."""
    g = torch.Generator().manual_seed(seed)
    res = {a: 0.0 for a in attacks}; n = 0
    enc, dec = method
    for i in range(0, len(TEST), bs):
        x = TEST[i:i + bs].float().div(255).to(DEV)
        m = torch.randint(0, 2, (x.shape[0], L), generator=g).float().to(DEV)
        xw = (embed(enc, x, m) * 255).round() / 255
        random.seed(seed + i); torch.manual_seed(seed + i)
        for a, fn in attacks.items():
            res[a] += ((dec(fn(xw, x)) > 0).float() == m).all(1).float().sum().item()
        n += x.shape[0]
    return {a: v / n for a, v in res.items()}


RESULTS["ecc"] = {}
for k in ["Deep, fixed noise", "Deep, linear ramp", "Deep, DAAS (ours)"]:
    if k in METHODS:
        RESULTS["ecc"][k] = eval_ecc(METHODS[k], ECC_ATT)
if 16 in CAP_MODELS:
    RESULTS["ecc"]["16-bit model, no code"] = {a: {"word16": v} for a, v in eval_word(CAP_MODELS[16], 16, ECC_ATT).items()}
for k, r in RESULTS["ecc"].items():
    print(k)
    for a, v in r.items():
        print(f"   {a:20s}", {kk: round(100 * vv, 1) for kk, vv in v.items()})

# %% [markdown]
# ## 10c. Generalization to MS-COCO (the dataset used by HiDDeN)
# 1,000 random COCO val2017 images, never seen in training, center-cropped to 128x128. Same attacks,
# same metrics, no retraining.

# %%
if CFG["RUN_COCO"]:
    try:
        local = os.environ.get("WM_COCO_DIR")
        if local:
            cfiles = sorted(glob.glob(os.path.join(local, "**", "*.JPEG"), recursive=True) +
                            glob.glob(os.path.join(local, "**", "*.jpg"), recursive=True))
        else:
            if not os.path.isdir("val2017"):
                print("downloading COCO val2017 (~800 MB)...")
                urllib.request.urlretrieve("http://images.cocodataset.org/zips/val2017.zip", "val2017.zip")
                with zipfile.ZipFile("val2017.zip") as z:
                    z.extractall(".")
            cfiles = sorted(glob.glob("val2017/*.jpg"))
        random.Random(0).shuffle(cfiles)
        COCO_TEST = torch.from_numpy(load_folder(cfiles[:CFG["N_COCO"]], CFG["IMG"], CFG["IMG"])).permute(0, 3, 1, 2).contiguous()
        print("COCO images:", tuple(COCO_TEST.shape))
        TEST_IMAGENETTE, TEST = TEST, COCO_TEST          # evaluation helpers read the global TEST
        COCO_ATT = dict(EVAL_ATTACKS); COCO_ATT.update(STRESS)
        RESULTS["coco"] = {"main": {}, "ecc": {}}
        for k, mth in METHODS.items():
            r = evaluate(mth, CFG["BITS"], attacks=COCO_ATT, negatives=True)
            r["fpr_clean"] = false_positive_rate(mth, CFG["BITS"])
            RESULTS["coco"]["main"][k] = r
            print(f"COCO {k:24s} PSNR {r['psnr']:.2f}", {a: round(100 * v['bit_acc'], 1) for a, v in r['attacks'].items()})
        for k in ["Deep, linear ramp", "Deep, DAAS (ours)"]:
            if k in METHODS:
                RESULTS["coco"]["ecc"][k] = eval_ecc(METHODS[k], ECC_ATT)
        names = list(RESULTS["coco"]["main"])
        rows = ["| Attack | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for a in COCO_ATT:
            rows.append(f"| {a} | " + " | ".join(f"{100*RESULTS['coco']['main'][n]['attacks'][a]['bit_acc']:.1f} / "
                                                 f"{100*RESULTS['coco']['main'][n]['attacks'][a]['f1']:.1f}" for n in names) + " |")
        with open(f"{OUT}/table_coco.md", "w") as f:
            f.write("\n".join(rows))
        TEST = TEST_IMAGENETTE
    except Exception as e:
        print("COCO test skipped:", repr(e)[:300])
        if "TEST_IMAGENETTE" in globals():
            TEST = TEST_IMAGENETTE

# %% [markdown]
# ## 11. Figures

# %%
plt.rcParams.update({"font.family": "serif", "font.size": 10, "figure.dpi": 150})
COL = {"DCT-QIM (classical)": "#8c8c8c", "Deep, no noise": "#e3a33b", "Deep, fixed noise": "#4f7cc4",
       "Deep, linear ramp": "#c4434f", "Deep, DAAS (ours)": "#2f9e6e",
}
LBL = {"no_noise": "Deep, no noise", "fixed": "Deep, fixed noise", "curriculum": "Deep, linear ramp",
       "adaptive": "Deep, DAAS (ours)"}

# Fig 1: original / watermarked / amplified difference
with torch.no_grad():
    enc, dec = MODELS["adaptive" if "adaptive" in MODELS else "curriculum"]
    x = TEST[:5].float().div(255).to(DEV); m = rand_bits(5, CFG["BITS"])
    xw = embed(enc, x, m); diff = ((xw - x).abs() * 10).clamp(0, 1)
    pq = psnr(xw, x).cpu().numpy()
fig, ax = plt.subplots(3, 5, figsize=(10, 6.3))
for i in range(5):
    for r, (img, t) in enumerate([(x, "Original"), (xw, f"Watermarked ({pq[i]:.1f} dB)"), (diff, "|Difference| x10")]):
        ax[r, i].imshow(img[i].permute(1, 2, 0).cpu().numpy()); ax[r, i].axis("off")
        ax[r, i].set_title(t, fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_examples.png", bbox_inches="tight"); plt.close()

# Fig 2: the attacks
show = ["Identity", "JPEG-30", "Noise s=0.08", "Blur s=2", "Resize 0.5", "Crop 50%", "Dropout 30%", "Bright x1.3", "Combined"]
with torch.no_grad():
    random.seed(3); torch.manual_seed(3)
    imgs = [EVAL_ATTACKS[a](xw[:1], x[:1])[0] for a in show]
fig, ax = plt.subplots(1, len(show), figsize=(14, 1.9))
for i, a in enumerate(show):
    ax[i].imshow(imgs[i].permute(1, 2, 0).cpu().numpy()); ax[i].set_title(a, fontsize=8); ax[i].axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_attacks.png", bbox_inches="tight"); plt.close()

# Fig 3: training curves
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for k, h in HISTS.items():
    ax[0].plot(h["epoch"], h["bit_acc"], label=LBL[k], color=COL[LBL[k]])
    ax[1].plot(h["epoch"], h["psnr"], color=COL[LBL[k]])
    ax[2].plot(h["epoch"], h["s"], color=COL[LBL[k]])
ax[0].set_title("Train bit accuracy (under training attacks)"); ax[1].set_title("Train PSNR (dB)")
ax[1].axhline(CFG["TARGET_PSNR"], ls="--", c="k", lw=0.8); ax[2].set_title("Attack strength s")
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=0.3)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_training.png", bbox_inches="tight"); plt.close()

# Fig 4: robustness bar chart
atts = [a for a in EVAL_ATTACKS if a != "Identity"]
fig, ax = plt.subplots(figsize=(13, 3.8))
NM = len(METHODS); w = 0.8 / NM
for j, k in enumerate(METHODS):
    vals = [100 * RESULTS["main"][k]["attacks"][a]["bit_acc"] for a in atts]
    ax.bar(np.arange(len(atts)) + (j - (NM - 1) / 2) * w, vals, w, label=f"{k} ({RESULTS['main'][k]['psnr']:.1f} dB)", color=COL[k])
ax.set_xticks(np.arange(len(atts))); ax.set_xticklabels(atts, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Bit accuracy (%)"); ax.set_ylim(40, 101); ax.axhline(50, c="k", lw=0.6, ls=":")
ax.legend(fontsize=7, ncol=3, loc="lower left"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_robustness.png", bbox_inches="tight"); plt.close()

# Fig 5: strength trade-off
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
for mk, ls in [(k, l) for k, l in [("fixed", ":"), ("curriculum", "--"), ("adaptive", "-")] if k in MODELS]:
    S = RESULTS["strength"][mk]
    for att, a in [("JPEG-50", ax[0]), ("Combined", ax[1])]:
        a.plot([s["psnr"] for s in S], [100 * s[att] for s in S], ls, marker="o", color=COL[LBL[mk]], label=LBL[mk])
for a, t in zip(ax, ["JPEG-50", "Combined (noise+resize+JPEG-70)"]):
    a.set_title(t); a.set_xlabel("PSNR (dB)  (higher = less visible)"); a.set_ylabel("Bit accuracy (%)"); a.grid(alpha=0.3)
ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_strength_tradeoff.png", bbox_inches="tight"); plt.close()

# Fig 6: capacity
if RESULTS["capacity"]:
    Ls = list(RESULTS["capacity"].keys())
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for att in [a for a in CAP_ATT if a != "Identity"]:
        ax.plot(Ls, [100 * RESULTS["capacity"][L][att] for L in Ls], marker="o", label=att)
    ax.set_xscale("log", base=2); ax.set_xticks(Ls); ax.set_xticklabels(Ls)
    ax.set_xlabel("message length (bits)"); ax.set_ylabel("Bit accuracy (%)"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig6_capacity.png", bbox_inches="tight"); plt.close()

# Fig 7: removal attack
fig, ax = plt.subplots(figsize=(8, 3.2))
ratts = list(REMOVAL.keys())
for j, k in enumerate(METHODS):
    ax.bar(np.arange(len(ratts)) + (j - (NM - 1) / 2) * w, [100 * RESULTS["removal"][k][a] for a in ratts], w, label=k, color=COL[k])
ax.set_xticks(np.arange(len(ratts)))
ax.set_xticklabels([f"{a}\n({RESULTS['removal']['attack_psnr_vs_original'][a]:.1f} dB)" for a in ratts], fontsize=8)
ax.set_ylabel("Bit accuracy (%)"); ax.set_ylim(40, 101); ax.axhline(50, c="k", lw=0.6, ls=":"); ax.legend(fontsize=7)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig7_removal.png", bbox_inches="tight"); plt.close()
# Fig 8: DAAS — how often each attack was sampled during training
if "adaptive" in HISTS and HISTS["adaptive"].get("probs"):
    P = np.array(HISTS["adaptive"]["probs"])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.stackplot(HISTS["adaptive"]["epoch"], P.T, labels=TRAIN_ATTACKS, alpha=0.85)
    ax.set_xlabel("epoch"); ax.set_ylabel("sampling probability"); ax.set_ylim(0, 1); ax.set_xlim(1, len(P))
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("DAAS: attack sampling probabilities")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig8_adaptive_probs.png", bbox_inches="tight"); plt.close()

# Fig 9: exact message recovery with and without the error-correcting code
if RESULTS.get("ecc"):
    best_k = BEST if BEST in RESULTS["ecc"] else list(RESULTS["ecc"])[0]
    atts = list(ECC_ATT.keys())
    series = [("32 raw bits (no code)", [RESULTS["ecc"][best_k][a]["word32"] for a in atts], "#b0b0b0"),
              ("16-bit payload + RM(2,5) code", [RESULTS["ecc"][best_k][a]["payload16"] for a in atts], "#2f9e6e")]
    if "16-bit model, no code" in RESULTS["ecc"]:
        series.insert(1, ("16-bit model, no code", [RESULTS["ecc"]["16-bit model, no code"][a]["word16"] for a in atts], "#e3a33b"))
    fig, ax = plt.subplots(figsize=(11, 3.4)); ww = 0.8 / len(series)
    for j, (lab, vals, c) in enumerate(series):
        ax.bar(np.arange(len(atts)) + (j - (len(series) - 1) / 2) * ww, [100 * v for v in vals], ww, label=lab, color=c)
    ax.set_xticks(np.arange(len(atts))); ax.set_xticklabels(atts, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Exact message recovered (%)"); ax.set_ylim(0, 101); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"Whole-message recovery ({best_k})")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig9_ecc.png", bbox_inches="tight"); plt.close()
print("figures saved to", OUT)

# %% [markdown]
# ## 12. Save everything and download `results.zip`

# %%
with open(f"{OUT}/results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=str)
for p in glob.glob(f"{OUT}/*.png"):
    print(" ", p)
zip_name = "/kaggle/working/results.zip" if os.path.isdir("/kaggle/working") else "results.zip"   # small: figures + tables + json (models stay in Drive)
with zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED) as z:
    for p in glob.glob(f"{OUT}/*"):
        if not p.endswith(".pt"):
            z.write(p, arcname=os.path.basename(p))
print("wrote", zip_name, f"({os.path.getsize(zip_name)/1e6:.1f} MB)")
try:
    from google.colab import files
    files.download(zip_name)
except Exception:
    pass
