# DAAS: Robust Invisible Watermarking for AI-Generated Images

**Difficulty-Aware Attack Sampling for robust multibit image watermarking**, a deep-learning system that hides a
message inside an image **invisibly** and recovers it after **JPEG compression, cropping, resizing, blur, noise and
brightness changes**. The goal is provenance: being able to tell later where an image (for example an AI-generated
one) came from.

PyTorch · U-Net encoder · CNN decoder · Lagrangian PSNR constraint · Reed–Muller error-correcting code · Gradio demo

**[Live demo (runs in your browser)](https://hruthik9.github.io/daas-watermarking/)** · **[Paper (PDF)](paper/DAAS_Watermarking_Paper.pdf)** · **[Training notebook](notebooks/watermark_project.ipynb)**

![Demo: embedding a watermark](figures/demo_embed.png)

---

## Highlights

| | |
|---|---|
| **Invisible** | 33 dB PSNR, SSIM 0.968 at the paper's operating point (the demo default is ~36 dB) |
| **Robust** | **99.1%** average bit accuracy over 16 real attacks, **≥ 94.3%** on every attack |
| **Reliable detection** | Detection F1 **≥ 99.2%** on all 16 attacks, precision ≥ 99.95% |
| **Whole message survives** | With the RM(2,5) code, the full 16-bit ID is recovered for **99.4%** of images after JPEG quality 30 and **99.0%** after cropping to half the image side |
| **Generalizes** | Same results on unseen **MS-COCO** photos and **Stable Diffusion (SD-Turbo)** generated images |
| **Beats classical** | A DCT watermark at the same PSNR falls to chance (50%) under blur, resizing and cropping |

All numbers are measured with *real* attacks (PIL JPEG, real crops) on 2,000 held-out images. Details are in the
[paper](paper/DAAS_Watermarking_Paper.pdf).

---

## How it works

![Pipeline](figures/pipeline.png)

1. **Encoder (U-Net).** Takes the image and a 32-bit message and adds a small, smooth residual: `x_w = x + α·r`.
2. **Attack layer.** During training, each batch is attacked with one of 8 distortions (JPEG, noise, blur, resize,
   crop, dropout, brightness/contrast, none). JPEG is a mix of a differentiable simulation and *real* JPEG with a
   straight-through estimator.
3. **Decoder (CNN + global pooling).** Reads the 32 bits back from the attacked image, at any image size.
4. **PSNR constraint.** The image-quality weight λ is updated automatically like a Lagrange multiplier, so every model
   lands on exactly the same invisibility level (33 dB) and the comparison is fair.
5. **DAAS (our method).** Instead of picking attacks uniformly, training keeps a running error rate for each attack type
   and samples the ones the model is currently failing on more often. Half of the samples stay uniform so easy attacks
   are not forgotten. The model ends up spending more practice on cropping and JPEG, where it was weakest.
6. **Error-correcting code.** A 16-bit ID is encoded as a 32-bit Reed–Muller RM(2,5) codeword (corrects any 3 bit
   errors) and decoded with soft-decision correlation decoding.

<p align="center"><img src="figures/daas_sampling.png" width="70%"></p>
<p align="center"><em>What DAAS learned on its own: cropping and JPEG get more training time, mastered attacks get less.</em></p>

---

## Results

![Robustness under all attacks](figures/robustness_all_attacks.png)

| Method (all at ≈33 dB) | Avg. bit accuracy (16 attacks) | Worst attack | Crop 50% | JPEG-30 |
|---|---|---|---|---|
| DCT-QIM (classical) | 78.1% | 50.2% | 50.2% | 98.3% |
| Deep, no attack training | 91.3% | 64.4% | 64.4% | 71.0% |
| Deep, fixed attacks (HiDDeN-style) | 98.8% | 89.6% | 89.6% | 94.2% |
| Deep, linear ramp | 98.8% | 90.8% | 90.8% | 92.6% |
| **Deep, DAAS (ours)** | **99.1%** | **94.3%** | **94.3%** | **94.6%** |

![Trade-off and error-correcting code](figures/tradeoff_and_ecc.png)

*(a) A stronger watermark (lower PSNR) is more robust; 33 dB sits at the knee of the curve.
(b) Without a code, only ~20% of images keep the whole 32-bit message after JPEG-30 or a 50% crop; with RM(2,5) it is ~99%.*

| Generalization (trained only on Imagenette) | JPEG-50 | Crop 70% | Combined attack |
|---|---|---|---|
| MS-COCO, 1,000 photos | 99.4% | 99.5% | 99.8% |
| SD-Turbo generated images | 99.2% | 99.8% | 99.9% |
| CIFAR-10 (upscaled) | 99.3% | 99.6% | 99.8% |

Full tables (bit accuracy, precision, recall, F1, false-positive rate, COCO) are in [`results/`](results/).

<p align="center"><img src="figures/examples.png" width="60%"></p>
<p align="center"><em>Original (top), watermarked (middle), difference ×10 (bottom).</em></p>

---

## Interactive demo

**Live:** [hruthik9.github.io/daas-watermarking](https://hruthik9.github.io/daas-watermarking/). The model is exported to
ONNX and runs entirely in your browser with ONNX Runtime Web, so no server is needed and images never leave your device.

Three tabs:

1. **Embed:** upload an image, choose a 16-bit ID (0–65535) and a strength, and download the watermarked PNG.
2. **Attack & read:** apply JPEG, cropping, resizing, blur, noise, brightness or a combined attack, then decode the ID.
3. **Detect in any image:** upload any image (for example a watermarked one you compressed or cropped elsewhere).
   The detector reports whether a watermark is present and its ID, without being told the ID.

![Demo: attack and read](figures/demo_attack.png)

The demos work on 512×512 images. The model was trained at 128×128, so the watermark is computed at 128×128 and the
(smooth) residual is upsampled onto the full image; decoding downsamples by the same factor. Tested on held-out photos in
the browser at the default strength (0.8, about 35 dB): the ID is recovered after JPEG-30, JPEG-20, resizing, blur, noise,
brightness and the combined attack in 100% of cases, and after a 50% crop in about 95%. Blind detection separates
watermarked images (scores ≥ 0.82 even after the combined attack) from clean photos (≤ 0.63) with a threshold of 0.72.

**Run the same demo locally with Python (Gradio):**

```bash
pip install -r requirements.txt
python demo/app.py          # then open http://127.0.0.1:7860
```

**Host the browser demo yourself:** the `docs/` folder is a static site. In the GitHub repository settings, open
*Pages*, choose *Deploy from a branch*, branch `main`, folder `/docs`. To regenerate the ONNX files after retraining,
run `python src/export_onnx.py` (requires `onnx`, `onnxscript`, `onnxruntime`).

---

## Reproduce the results

The notebook trains every model and regenerates all numbers and figures in the paper.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/watermark_project.ipynb
```

- **Hardware:** one NVIDIA T4 GPU (free on Google Colab or Kaggle). Each model trains in about 24 minutes; the full run
  (5 models, all evaluations, COCO and SD-Turbo tests) takes about 2.5 hours. The notebook refuses to run on CPU.
- **Data:** Imagenette, MS-COCO val2017 and CIFAR-10 are downloaded automatically. SD-Turbo images are generated in the
  notebook.
- **Resume:** progress is saved after every epoch; on Colab results go to Google Drive, on Kaggle to
  `/kaggle/working/results`. Re-running continues where it stopped.
- `src/train_and_evaluate.py` is the same code as a plain script.

---

## Repository structure

```
daas-watermarking/
├── README.md
├── LICENSE
├── requirements.txt
├── paper/
│   └── DAAS_Watermarking_Paper.pdf      # 8-page report with full method and results
├── notebooks/
│   └── watermark_project.ipynb          # training + evaluation (all experiments)
├── src/
│   ├── train_and_evaluate.py            # same as the notebook, as a script
│   ├── wm_core.py                       # inference: model, attacks, RM(2,5) code, detection
│   └── export_onnx.py                   # export the model to ONNX for docs/
├── docs/                                # in-browser demo (GitHub Pages): index.html, app.js,
│   ├── models/                          #   encoder.onnx + decoder.onnx
│   └── ort/                             #   ONNX Runtime Web (MIT, Microsoft)
├── demo/
│   └── app.py                           # Gradio demo (local Python version)
├── models/
│   └── daas_32bit.pt                    # trained DAAS model (9.7 MB)
├── results/                             # results.json, training history, tables (.md)
└── figures/                             # figures used in this README and the paper
```

### Use the model in your own code

```python
import sys; sys.path.insert(0, "src")
import wm_core as W
from PIL import Image

enc, dec = W.load_model("models/daas_32bit.pt")
x = W.to_tensor(W.prepare(Image.open("photo.jpg"), 512))     # 512x512 square, values in [0, 1]

xw = W.embed_any(enc, x, W.encode_id(1234), alpha=0.7)        # hide ID 1234
W.to_pil(xw).save("watermarked.png")

attacked = W.jpeg(W.to_tensor(Image.open("watermarked.png")), 30)
print(W.decode_logits(W.read_any(dec, attacked, 512)))        # -> (1234, confidence)
print(W.detect(dec, attacked))                                # blind detection: (id, score, scale)
```

---

## Limitations

- Trained at 128×128; larger images use the upsampling approach described above.
- Faint color patterns can be visible in large flat regions at the 33 dB operating point.
- Results come from one training seed per model, and the only published-method baseline re-implemented is a
  HiDDeN-style fixed-attack model.
- DAAS changes both the attack sampling and the JPEG/crop range, so the paper does not separate the two effects.
- The browser demo uses the browser's own image resizing, so its numbers differ slightly from the Python version.
- Diffusion-based regeneration attacks (which can remove many pixel watermarks) were not tested.

## Author

**Hruthik Sreeperumbudur**, M.S. Computer Science, University of Nebraska Omaha.
Final project for CSCI 8110: Advanced Topics in Artificial Intelligence (Fall 2026).

## References

Key related work (full list in the paper): HiDDeN (Zhu et al., ECCV 2018), StegaStamp (Tancik et al., CVPR 2020),
MBRS (Jia et al., ACM MM 2021), Stable Signature (Fernandez et al., ICCV 2023), Tree-Ring (Wen et al., NeurIPS 2023),
curriculum learning (Bengio et al., ICML 2009), and Reed–Muller codes (Reed, 1954).

## License

MIT, see [LICENSE](LICENSE).
