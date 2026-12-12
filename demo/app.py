"""Interactive demo: invisible, robust watermarking with DAAS.

Run locally:   python demo/app.py      (then open http://127.0.0.1:7860)
"""
import os
import random
import sys

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import numpy as np
import torch

# Works both from the repo (demo/app.py) and as a Hugging Face Space (app.py at the Space root).
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = next(d for d in (HERE, os.path.dirname(HERE)) if os.path.exists(os.path.join(d, "src", "wm_core.py")))
sys.path.insert(0, os.path.join(ROOT, "src"))
import wm_core as W  # noqa: E402

torch.set_grad_enabled(False)
MODEL_PATH = os.path.join(ROOT, "models", "daas_32bit.pt")
ENC, DEC = W.load_model(MODEL_PATH)
WORK = 512                 # working resolution of the demo (square)
THRESHOLD = 0.75           # detection threshold on the decoding confidence score

ATTACKS = ["None", "JPEG compression", "Crop (keep center)", "Resize down and up",
           "Gaussian blur", "Gaussian noise", "Brightness", "Combined (crop 80% + resize 0.75 + JPEG 60)"]


def apply_attack(x, attack, level):
    if attack == "JPEG compression":
        return W.jpeg(x, int(level)), f"JPEG quality {int(level)}"
    if attack == "Crop (keep center)":
        keep = level / 100
        return W.center_crop(x, keep), f"kept the central {int(level)}% of the side"
    if attack == "Resize down and up":
        return W.resize(x, level / 100), f"resized to {int(level)}% and back"
    if attack == "Gaussian blur":
        sigma = level / 10 * (WORK / 128)
        return W.gblur(x, sigma), f"blur sigma {level / 10:.1f} (at 128 px scale)"
    if attack == "Gaussian noise":
        return W.noise(x, level / 100), f"noise sigma {level / 100:.2f}"
    if attack == "Brightness":
        return W.brightness(x, level / 100), f"brightness x{level / 100:.2f}"
    if attack.startswith("Combined"):
        return W.jpeg(W.resize(W.center_crop(x, 0.8), 0.75), 60), "crop 80% + resize 0.75 + JPEG 60"
    return x, "no attack"


DEFAULT_LEVEL = {"JPEG compression": 30, "Crop (keep center)": 50, "Resize down and up": 50,
                 "Gaussian blur": 20, "Gaussian noise": 8, "Brightness": 130}
LEVEL_RANGE = {"JPEG compression": (10, 100, 1), "Crop (keep center)": (30, 100, 1),
               "Resize down and up": (25, 100, 1), "Gaussian blur": (0, 40, 1),
               "Gaussian noise": (0, 20, 1), "Brightness": (50, 150, 1)}


def update_slider(attack):
    if attack in LEVEL_RANGE:
        lo, hi, st = LEVEL_RANGE[attack]
        return gr.update(minimum=lo, maximum=hi, step=st, value=DEFAULT_LEVEL[attack], visible=True,
                         label={"JPEG compression": "JPEG quality", "Crop (keep center)": "Keep % of side",
                                "Resize down and up": "Resize %", "Gaussian blur": "Blur sigma x10",
                                "Gaussian noise": "Noise sigma x100", "Brightness": "Brightness %"}[attack])
    return gr.update(visible=False)


# ----------------------------------------------------------------------------- tab 1: embed
def do_embed(img, wm_id, strength):
    if img is None:
        raise gr.Error("Please upload an image first.")
    wm_id = int(wm_id) if wm_id is not None else random.randint(0, 65535)
    if not 0 <= wm_id <= 65535:
        raise gr.Error("The ID must be between 0 and 65535 (16 bits).")
    x = W.to_tensor(W.prepare(img, WORK))
    xw = W.embed_any(ENC, x, W.encode_id(wm_id), alpha=strength)
    xw = W.to_tensor(W.to_pil(xw))                          # 8-bit, exactly what gets saved
    diff = ((xw - x).abs() * 10).clamp(0, 1)
    p = float(W.psnr(xw, x))
    info = (f"**Hidden ID:** {wm_id}  \n**Image quality:** PSNR {p:.1f} dB "
            f"(about 35 dB or more is very hard to see; default strength 0.7 gives ~36 dB)  \n"
            f"The ID is stored as a 32-bit Reed-Muller codeword, so a few flipped bits are repaired automatically.")
    out = W.to_pil(xw)
    return W.to_pil(x), out, W.to_pil(diff), info, out, wm_id


# ----------------------------------------------------------------------------- tab 2: attack & read
def do_attack(wm_img, true_id, attack, level):
    if wm_img is None:
        raise gr.Error("Create a watermarked image in tab 1 first (or upload one).")
    x = W.to_tensor(wm_img.convert("RGB"))
    if x.shape[-1] != WORK or x.shape[-2] != WORK:
        x = W.to_tensor(W.prepare(wm_img, WORK))
    xa, desc = apply_attack(x, attack, level)
    logits = W.read_any(DEC, xa, WORK)
    idx, score = W.decode_logits(logits)
    lines = [f"**Attack:** {desc}", f"**Decoded ID:** {idx}   (confidence {score:.2f})"]
    if true_id is not None and true_id >= 0:
        bits_ok = int(((logits > 0).float() == W.encode_id(int(true_id))).sum())
        ok = idx == int(true_id)
        lines.append(f"**Raw bits correct:** {bits_ok}/32 before error correction")
        lines.append("### " + ("Correct ID recovered" if ok else "ID not recovered")
                     + f" (true ID {int(true_id)})")
    return W.to_pil(xa), "  \n".join(lines)


# ----------------------------------------------------------------------------- tab 3: detect
def do_detect(img):
    if img is None:
        raise gr.Error("Please upload an image.")
    x = W.to_tensor(img.convert("RGB"))
    side = min(x.shape[-2:])
    x = x[:, :, :side, :side] if x.shape[-2] != x.shape[-1] else x
    idx, score, ws = W.detect(DEC, x)
    if score >= THRESHOLD:
        return (f"### Watermark detected\n**ID:** {idx}  \n**Confidence:** {score:.2f} "
                f"(threshold {THRESHOLD})  \nEstimated embedding size: {ws}px")
    return (f"### No watermark found\n**Confidence:** {score:.2f} (threshold {THRESHOLD}). "
            "Unmarked photos typically score 0.3-0.6; watermarked ones 0.85-1.0.")


INTRO = """
# Invisible, robust image watermarking with DAAS
Hide a 16-bit ID inside an image so that it is **invisible** and still **readable after JPEG compression,
cropping, resizing, blur and noise**, e.g. to tag AI-generated images for provenance.
Model: U-Net encoder + CNN decoder trained with **Difficulty-Aware Attack Sampling (DAAS)** and a
PSNR constraint, plus a Reed-Muller RM(2,5) error-correcting code.
Images are center-cropped to 512x512.
"""

with gr.Blocks(title="DAAS Watermarking Demo") as demo:
    gr.Markdown(INTRO)
    wm_state = gr.State(None)
    id_state = gr.State(-1)
    with gr.Tab("1. Embed"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Your image")
                wm_id = gr.Number(value=2026, precision=0, label="ID to hide (0 - 65535)")
                strength = gr.Slider(0.5, 1.5, value=0.7, step=0.05,
                                     label="Strength (higher = more robust, more visible)")
                btn = gr.Button("Embed watermark", variant="primary")
            with gr.Column():
                info = gr.Markdown()
                out = gr.Image(type="pil", label="Watermarked image (right-click to save)", format="png")
        with gr.Row():
            orig_show = gr.Image(type="pil", label="Original (512x512)")
            diff_show = gr.Image(type="pil", label="Difference x10 (what was added)")
    with gr.Tab("2. Attack & read"):
        gr.Markdown("Apply a real attack to the watermarked image from tab 1 and try to read the ID back.")
        with gr.Row():
            with gr.Column():
                attack = gr.Dropdown(ATTACKS, value="JPEG compression", label="Attack")
                level = gr.Slider(10, 100, value=30, step=1, label="JPEG quality")
                btn2 = gr.Button("Attack and decode", variant="primary")
                result = gr.Markdown()
            attacked = gr.Image(type="pil", label="Attacked image")
    with gr.Tab("3. Detect in any image"):
        gr.Markdown("Upload any image (e.g. a watermarked one you saved, edited or compressed elsewhere). "
                    "The detector searches a few scales and reports the hidden ID if one is present.")
        with gr.Row():
            det_in = gr.Image(type="pil", label="Image to check")
            det_out = gr.Markdown()
        btn3 = gr.Button("Detect", variant="primary")

    btn.click(do_embed, [inp, wm_id, strength], [orig_show, out, diff_show, info, wm_state, id_state])
    attack.change(update_slider, attack, level)
    btn2.click(do_attack, [wm_state, id_state, attack, level], [attacked, result])
    btn3.click(do_detect, det_in, det_out)

if __name__ == "__main__":
    demo.launch()
