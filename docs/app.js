// DAAS watermarking demo: runs fully in the browser with ONNX Runtime Web (no server).
// Pipeline matches the Python demo: the residual is computed at 128x128 and upsampled onto a 512x512 image;
// decoding downsamples by the same factor, then a Reed-Muller RM(2,5) code is decoded by soft correlation.
"use strict";

const WORK = 512, BASE = 128, THRESHOLD = 0.72;
ort.env.wasm.wasmPaths = new URL("./ort/", window.location.href).href;
ort.env.wasm.numThreads = 1;

let encSession = null, decSession = null;

// ------------------------------------------------------------------ Reed-Muller RM(2,5)
const G = (() => {
  const rows = [];
  const pt = (i, k) => (i >> k) & 1;
  rows.push(Array.from({ length: 32 }, () => 1));
  for (let a = 0; a < 5; a++) rows.push(Array.from({ length: 32 }, (_, i) => pt(i, a)));
  for (let a = 0; a < 5; a++)
    for (let b = a + 1; b < 5; b++) rows.push(Array.from({ length: 32 }, (_, i) => pt(i, a) * pt(i, b)));
  return rows; // 16 x 32
})();

function encodeId(n) {
  const c = new Float32Array(32);
  for (let j = 0; j < 32; j++) {
    let s = 0;
    for (let k = 0; k < 16; k++) s += ((n >> k) & 1) * G[k][j];
    c[j] = s % 2;
  }
  return c;
}

const CODEBOOK = (() => {           // 65536 x 32 entries of +-1
  const cb = new Int8Array(65536 * 32);
  for (let n = 0; n < 65536; n++) {
    const c = encodeId(n);
    for (let j = 0; j < 32; j++) cb[n * 32 + j] = c[j] ? 1 : -1;
  }
  return cb;
})();

function decodeLogits(logits) {     // soft-decision correlation decoding
  const soft = new Float32Array(32);
  for (let j = 0; j < 32; j++) soft[j] = Math.tanh(logits[j] / 2);
  let best = -1e9, bestId = 0;
  for (let n = 0; n < 65536; n++) {
    let s = 0;
    const o = n * 32;
    for (let j = 0; j < 32; j++) s += CODEBOOK[o + j] * soft[j];
    if (s > best) { best = s; bestId = n; }
  }
  return { id: bestId, score: best / 32 };
}

// ------------------------------------------------------------------ canvas helpers
function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}

function ctx2d(c) { return c.getContext("2d", { willReadFrequently: true }); }

function squareFromImage(img, size) {   // resize short side to `size`, center crop
  const c = makeCanvas(size, size), g = ctx2d(c);
  const s = size / Math.min(img.width, img.height);
  const w = Math.max(size, Math.round(img.width * s)), h = Math.max(size, Math.round(img.height * s));
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.drawImage(img, Math.floor((size - w) / 2), Math.floor((size - h) / 2), w, h);
  return c;
}

function resizeCanvas(src, w, h) {
  const c = makeCanvas(w, h), g = ctx2d(c);
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.drawImage(src, 0, 0, w, h);
  return c;
}

function toCHW(canvas) {
  const { width: w, height: h } = canvas;
  const d = ctx2d(canvas).getImageData(0, 0, w, h).data;
  const out = new Float32Array(3 * w * h), hw = w * h;
  for (let i = 0; i < hw; i++) {
    out[i] = d[4 * i] / 255; out[hw + i] = d[4 * i + 1] / 255; out[2 * hw + i] = d[4 * i + 2] / 255;
  }
  return out;
}

function fromCHW(chw, w, h) {
  const c = makeCanvas(w, h), g = ctx2d(c), im = g.createImageData(w, h), hw = w * h;
  for (let i = 0; i < hw; i++) {
    im.data[4 * i] = Math.round(Math.min(1, Math.max(0, chw[i])) * 255);
    im.data[4 * i + 1] = Math.round(Math.min(1, Math.max(0, chw[hw + i])) * 255);
    im.data[4 * i + 2] = Math.round(Math.min(1, Math.max(0, chw[2 * hw + i])) * 255);
    im.data[4 * i + 3] = 255;
  }
  g.putImageData(im, 0, 0);
  return c;
}

// bicubic upsampling (a = -0.75, align_corners = false), same as torch.nn.functional.interpolate
function cubicW(t) {
  const a = -0.75, x = Math.abs(t);
  if (x <= 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  return 0;
}

function bicubicUpsample(src, sw, sh, dw, dh) {   // src: CHW float, 3 channels
  const tmp = new Float32Array(3 * sh * dw), out = new Float32Array(3 * dh * dw);
  const sx = sw / dw, sy = sh / dh;
  const prep = (d, s, scale) => {
    const idx = new Int32Array(d * 4), wt = new Float32Array(d * 4);
    for (let i = 0; i < d; i++) {
      const f = (i + 0.5) * scale - 0.5, i0 = Math.floor(f), t = f - i0;
      for (let k = -1; k <= 2; k++) {
        idx[i * 4 + k + 1] = Math.min(s - 1, Math.max(0, i0 + k));
        wt[i * 4 + k + 1] = cubicW(k - t);
      }
    }
    return [idx, wt];
  };
  const [ix, wx] = prep(dw, sw, sx), [iy, wy] = prep(dh, sh, sy);
  for (let c = 0; c < 3; c++)
    for (let y = 0; y < sh; y++)
      for (let x = 0; x < dw; x++) {
        let v = 0;
        for (let k = 0; k < 4; k++) v += src[c * sh * sw + y * sw + ix[x * 4 + k]] * wx[x * 4 + k];
        tmp[c * sh * dw + y * dw + x] = v;
      }
  for (let c = 0; c < 3; c++)
    for (let y = 0; y < dh; y++)
      for (let x = 0; x < dw; x++) {
        let v = 0;
        for (let k = 0; k < 4; k++) v += tmp[c * sh * dw + iy[y * 4 + k] * dw + x] * wy[y * 4 + k];
        out[c * dh * dw + y * dw + x] = v;
      }
  return out;
}

// ------------------------------------------------------------------ model wrappers
async function loadModels() {
  if (encSession) return;
  encSession = await ort.InferenceSession.create("./models/encoder.onnx", { executionProviders: ["wasm"] });
  decSession = await ort.InferenceSession.create("./models/decoder.onnx", { executionProviders: ["wasm"] });
}

async function embed(canvas512, id, alpha) {
  const x = toCHW(canvas512);
  const small = toCHW(resizeCanvas(canvas512, BASE, BASE));
  const out = await encSession.run({
    image: new ort.Tensor("float32", small, [1, 3, BASE, BASE]),
    bits: new ort.Tensor("float32", encodeId(id), [1, 32]),
  });
  const r = bicubicUpsample(out.residual.data, BASE, BASE, WORK, WORK);
  const xw = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) xw[i] = x[i] + alpha * r[i];
  const wm = fromCHW(xw, WORK, WORK);               // 8-bit, as saved
  const q = toCHW(wm);
  let mse = 0;
  const diff = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) { const d = q[i] - x[i]; mse += d * d; diff[i] = Math.abs(d) * 10; }
  mse /= x.length;
  return { canvas: wm, diff: fromCHW(diff, WORK, WORK), psnr: 10 * Math.log10(1 / Math.max(mse, 1e-10)) };
}

async function readAny(canvas, workSize) {
  const f = workSize / BASE;
  const w = Math.max(16, Math.round(canvas.width / f)), h = Math.max(16, Math.round(canvas.height / f));
  const small = resizeCanvas(canvas, w, h);
  const out = await decSession.run({ image: new ort.Tensor("float32", toCHW(small), [1, 3, h, w]) });
  return Array.from(out.logits.data);
}

async function detect(canvas) {
  let best = null;
  for (const ws of [512, 384, 256, 768, 1024, 128]) {
    const r = decodeLogits(await readAny(canvas, ws));
    if (!best || r.score > best.score) best = { ...r, workSize: ws };
  }
  return best;
}

// ------------------------------------------------------------------ attacks (real)
function loadImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
}

async function jpeg(canvas, q) {
  const im = await loadImage(canvas.toDataURL("image/jpeg", q / 100));
  const c = makeCanvas(canvas.width, canvas.height);
  ctx2d(c).drawImage(im, 0, 0);
  return c;
}

function centerCrop(canvas, keep) {
  const h = Math.max(16, Math.round(canvas.width * keep)), o = Math.floor((canvas.width - h) / 2);
  const c = makeCanvas(h, h);
  ctx2d(c).drawImage(canvas, o, o, h, h, 0, 0, h, h);
  return c;
}

function resizeAttack(canvas, scale) {
  const s = Math.max(8, Math.round(canvas.width * scale));
  return resizeCanvas(resizeCanvas(canvas, s, s), canvas.width, canvas.height);
}

function blur(canvas, sigma) {
  const c = makeCanvas(canvas.width, canvas.height), g = ctx2d(c);
  g.drawImage(canvas, 0, 0);
  if (sigma > 0) { g.filter = `blur(${sigma}px)`; g.drawImage(canvas, 0, 0); g.filter = "none"; }
  return c;
}

function noise(canvas, sigma, seed = 1) {
  let s = seed >>> 0;
  const rnd = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const c = makeCanvas(canvas.width, canvas.height), g = ctx2d(c);
  g.drawImage(canvas, 0, 0);
  const im = g.getImageData(0, 0, c.width, c.height);
  for (let i = 0; i < im.data.length; i += 4)
    for (let k = 0; k < 3; k++) {
      const n = Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
      im.data[i + k] = Math.min(255, Math.max(0, Math.round(im.data[i + k] + n * sigma * 255)));
    }
  g.putImageData(im, 0, 0);
  return c;
}

function brightness(canvas, factor) {
  const c = makeCanvas(canvas.width, canvas.height), g = ctx2d(c);
  g.drawImage(canvas, 0, 0);
  const im = g.getImageData(0, 0, c.width, c.height), add = (factor - 1) * 0.5 * 255;
  for (let i = 0; i < im.data.length; i += 4)
    for (let k = 0; k < 3; k++) im.data[i + k] = Math.min(255, Math.max(0, Math.round(im.data[i + k] + add)));
  g.putImageData(im, 0, 0);
  return c;
}

const ATTACKS = {
  jpeg:     { label: "JPEG compression", unit: "quality", min: 10, max: 100, value: 30,
              run: (c, v) => jpeg(c, v), desc: v => `JPEG quality ${v}` },
  crop:     { label: "Crop (keep center)", unit: "% of side kept", min: 30, max: 100, value: 50,
              run: (c, v) => centerCrop(c, v / 100), desc: v => `kept the central ${v}% of the side` },
  resize:   { label: "Resize down and up", unit: "% size", min: 25, max: 100, value: 50,
              run: (c, v) => resizeAttack(c, v / 100), desc: v => `resized to ${v}% and back` },
  blur:     { label: "Gaussian blur", unit: "sigma (px)", min: 0, max: 16, value: 8,
              run: (c, v) => blur(c, v), desc: v => `Gaussian blur, sigma ${v}px` },
  noise:    { label: "Gaussian noise", unit: "sigma x100", min: 0, max: 20, value: 8,
              run: (c, v) => noise(c, v / 100), desc: v => `Gaussian noise, sigma ${(v / 100).toFixed(2)}` },
  bright:   { label: "Brightness", unit: "%", min: 50, max: 150, value: 130,
              run: (c, v) => brightness(c, v / 100), desc: v => `brightness x${(v / 100).toFixed(2)}` },
  combined: { label: "Combined: crop 80% + resize 75% + JPEG 60", unit: null,
              run: async c => jpeg(resizeAttack(centerCrop(c, 0.8), 0.75), 60),
              desc: () => "crop 80% + resize 75% + JPEG 60" },
  none:     { label: "No attack", unit: null, run: async c => c, desc: () => "no attack" },
};

// expose for automated tests
window.DAAS = { loadModels, embed, readAny, detect, decodeLogits, encodeId, squareFromImage, loadImage,
                ATTACKS, jpeg, centerCrop, resizeAttack, blur, noise, brightness, WORK, THRESHOLD };

// ------------------------------------------------------------------ UI
const $ = id => document.getElementById(id);
const state = { original: null, watermarked: null, id: null };

function show(target, canvas) {
  const el = $(target);
  el.innerHTML = "";
  canvas.className = "preview";
  el.appendChild(canvas);
}

function setStatus(msg, kind = "") { const s = $("status"); s.textContent = msg; s.className = "status " + kind; }

async function fileToImage(file) {
  const url = URL.createObjectURL(file);
  try { return await loadImage(url); } finally { setTimeout(() => URL.revokeObjectURL(url), 1000); }
}

function initTabs() {
  document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === b));
    document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === b.dataset.panel));
  }));
}

function setupDrop(zoneId, inputId, onFile) {
  const zone = $(zoneId), input = $(inputId);
  zone.addEventListener("click", () => input.click());
  input.addEventListener("change", () => input.files[0] && onFile(input.files[0]));
  zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", e => { e.preventDefault(); zone.classList.remove("over");
    e.dataTransfer.files[0] && onFile(e.dataTransfer.files[0]); });
}

function updateAttackControls() {
  const a = ATTACKS[$("attack").value];
  const row = $("levelRow");
  if (a.unit) {
    row.style.display = "";
    const s = $("level");
    s.min = a.min; s.max = a.max; s.value = a.value;
    $("levelLabel").textContent = a.unit;
    $("levelValue").textContent = a.value;
  } else row.style.display = "none";
}

async function main() {
  initTabs();
  const sel = $("attack");
  for (const [k, a] of Object.entries(ATTACKS)) { const o = document.createElement("option"); o.value = k; o.textContent = a.label; sel.appendChild(o); }
  sel.value = "jpeg"; updateAttackControls();
  sel.addEventListener("change", updateAttackControls);
  $("level").addEventListener("input", e => $("levelValue").textContent = e.target.value);
  $("strength").addEventListener("input", e => $("strengthValue").textContent = (+e.target.value).toFixed(2));

  setStatus("Loading model (about 10 MB, first visit only)...");
  try { await loadModels(); setStatus("Model ready. Everything runs in your browser; images never leave your device.", "ok"); }
  catch (e) { setStatus("Could not load the model: " + e.message, "err"); return; }

  setupDrop("drop", "file", async f => {
    const img = await fileToImage(f);
    state.original = squareFromImage(img, WORK);
    show("origView", state.original);
    $("embedBtn").disabled = false;
    $("drop").classList.add("has");
    $("dropText").textContent = f.name + " loaded. Click to change.";
  });

  $("randomId").addEventListener("click", () => $("wmId").value = Math.floor(Math.random() * 65536));

  $("embedBtn").addEventListener("click", async () => {
    const id = parseInt($("wmId").value, 10);
    if (!(id >= 0 && id <= 65535)) { $("embedInfo").innerHTML = '<span class="bad">ID must be 0 to 65535.</span>'; return; }
    $("embedBtn").disabled = true; $("embedBtn").textContent = "Embedding...";
    const r = await embed(state.original, id, +$("strength").value);
    state.watermarked = r.canvas; state.id = id;
    show("wmView", r.canvas); show("diffView", r.diff);
    $("embedInfo").innerHTML = `<b>Hidden ID:</b> ${id} &nbsp;·&nbsp; <b>PSNR:</b> ${r.psnr.toFixed(1)} dB ` +
      `<span class="muted">(35 dB or more is very hard to see)</span>`;
    $("download").href = r.canvas.toDataURL("image/png");
    $("download").style.display = "";
    $("attackHint").style.display = "none";
    $("attackBtn").disabled = false;
    show("attackSource", (() => { const c = makeCanvas(WORK, WORK); ctx2d(c).drawImage(r.canvas, 0, 0); return c; })());
    $("embedBtn").disabled = false; $("embedBtn").textContent = "Embed watermark";
  });

  $("attackBtn").addEventListener("click", async () => {
    if (!state.watermarked) return;
    $("attackBtn").disabled = true; $("attackBtn").textContent = "Working...";
    const key = $("attack").value, a = ATTACKS[key], v = +$("level").value;
    const attacked = await a.run(state.watermarked, v);
    show("attackedView", attacked);
    const logits = await readAny(attacked, WORK);
    const d = decodeLogits(logits);
    const code = encodeId(state.id);
    let ok = 0; for (let j = 0; j < 32; j++) ok += ((logits[j] > 0 ? 1 : 0) === code[j]) ? 1 : 0;
    const good = d.id === state.id;
    $("attackResult").innerHTML =
      `<div class="kv"><span>Attack</span><b>${a.desc(v)}</b></div>` +
      `<div class="kv"><span>Decoded ID</span><b>${d.id}</b></div>` +
      `<div class="kv"><span>Confidence</span><b>${d.score.toFixed(2)}</b></div>` +
      `<div class="kv"><span>Raw bits correct</span><b>${ok} / 32</b></div>` +
      `<div class="verdict ${good ? "good" : "bad"}">${good ? "Correct ID recovered" : "ID not recovered"} (true ID ${state.id})</div>`;
    $("attackBtn").disabled = false; $("attackBtn").textContent = "Attack and decode";
  });

  setupDrop("drop2", "file2", async f => {
    const img = await fileToImage(f);
    const side = Math.min(img.width, img.height);
    const c = makeCanvas(side, side);
    ctx2d(c).drawImage(img, 0, 0, side, side, 0, 0, side, side);
    show("detectView", c);
    $("detectResult").innerHTML = '<span class="muted">Searching...</span>';
    const r = await detect(c);
    $("detectResult").innerHTML = r.score >= THRESHOLD
      ? `<div class="verdict good">Watermark detected</div><div class="kv"><span>ID</span><b>${r.id}</b></div>` +
        `<div class="kv"><span>Confidence</span><b>${r.score.toFixed(2)}</b></div><div class="muted small">Threshold ${THRESHOLD}. Estimated embedding size ${r.workSize}px.</div>`
      : `<div class="verdict bad">No watermark found</div><div class="kv"><span>Confidence</span><b>${r.score.toFixed(2)}</b></div>` +
        `<div class="muted small">Unmarked photos usually score 0.3 to 0.6; watermarked ones 0.85 to 1.0 (threshold ${THRESHOLD}).</div>`;
  });
}

window.addEventListener("DOMContentLoaded", main);
