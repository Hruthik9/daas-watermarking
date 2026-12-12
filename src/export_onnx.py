"""Export the trained DAAS model to ONNX for the in-browser demo (docs/).

    python src/export_onnx.py      # writes docs/models/encoder.onnx and docs/models/decoder.onnx
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import wm_core as W  # noqa: E402


class EncoderWrapper(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc

    def forward(self, image, bits):
        return self.enc(image, bits)


def main():
    out = os.path.join(ROOT, "docs", "models")
    os.makedirs(out, exist_ok=True)
    enc, dec = W.load_model(os.path.join(ROOT, "models", "daas_32bit.pt"))
    x, m = torch.rand(1, 3, 128, 128), torch.randint(0, 2, (1, 32)).float()
    # The dynamo exporter reproduces the encoder exactly (the legacy exporter does not).
    torch.onnx.export(EncoderWrapper(enc), (x, m), dynamo=True, input_names=["image", "bits"],
                      output_names=["residual"]).save(os.path.join(out, "encoder.onnx"))
    torch.onnx.export(dec, (x,), os.path.join(out, "decoder.onnx"), input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamic_axes={"image": {2: "h", 3: "w"}}, dynamo=False)
    try:  # optional parity check
        import onnxruntime as ort
        se = ort.InferenceSession(os.path.join(out, "encoder.onnx"))
        sd = ort.InferenceSession(os.path.join(out, "decoder.onnx"))
        with torch.no_grad():
            e = np.abs(enc(x, m).numpy() - se.run(None, {"image": x.numpy(), "bits": m.numpy()})[0]).max()
            d = np.abs(dec(x).numpy() - sd.run(None, {"image": x.numpy()})[0]).max()
        print(f"max difference vs PyTorch: encoder {e:.2e}, decoder {d:.2e}")
    except ImportError:
        print("onnxruntime not installed; skipped parity check")


if __name__ == "__main__":
    main()
