import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from scipy import signal as scipy_signal
from speechbrain.inference.interfaces import foreign_class

# ── Config ────────────────────────────────────────────────────────────────────

BEST_FOLD   = 0          # change to whichever fold had highest test accuracy
TARGET_SR   = 16_000
LABEL_NAMES = ["angry", "happy", "sad"]
device      = "cuda" if torch.cuda.is_available() else "cpu"

# ── Classifier ────────────────────────────────────────────────────────────────

class Classifier(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=256, n_classes=3, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x):
        return self.net(x)

# ── Model loading ─────────────────────────────────────────────────────────────

def load_model():
    print(f"Loading wav2vec2 from results_aug/fold_{BEST_FOLD}/ on {device}...")
    base = foreign_class(
        source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
        pymodule_file="custom_interface.py",
        classname="CustomEncoderWav2vec2Classifier",
        run_opts={"device": device},
    )
    _wav2vec2 = base.mods.wav2vec2
    _avg_pool  = base.mods.avg_pool
    del base

    fold_dir = Path("results_aug") / f"fold_{BEST_FOLD}"
    _wav2vec2.load_state_dict(
        torch.load(fold_dir / "wav2vec2_best.pt", map_location=device, weights_only=True)
    )

    _clf = Classifier().to(device)
    _clf.load_state_dict(
        torch.load(fold_dir / "classifier_best.pt", map_location=device, weights_only=True)
    )

    _wav2vec2.eval()
    _avg_pool.eval()
    _clf.eval()
    print("Model ready.")
    return _wav2vec2, _avg_pool, _clf


_wav2vec2 = None
_avg_pool  = None
_clf       = None

def _ensure_model():
    global _wav2vec2, _avg_pool, _clf
    if _wav2vec2 is None:
        _wav2vec2, _avg_pool, _clf = load_model()

# ── Inference ─────────────────────────────────────────────────────────────────

def infer(audio_tuple):
    _ensure_model()

    if audio_tuple is None:
        return None

    sample_rate, audio = audio_tuple

    if np.issubdtype(audio.dtype, np.integer):
        int_max = np.iinfo(audio.dtype).max
        audio = audio.astype(np.float32) / int_max
    else:
        audio = audio.astype(np.float32)
    if audio.ndim == 2:          # (T, C) stereo → mono
        audio = audio.mean(axis=1)

    if len(audio) == 0:
        return None

    if sample_rate != TARGET_SR:
        target_len = int(len(audio) * TARGET_SR / sample_rate)
        audio = scipy_signal.resample(audio, target_len)

    wav  = torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0).to(device)
    lens = torch.tensor([1.0]).to(device)

    with torch.no_grad():
        feats  = _wav2vec2(wav)
        pooled = _avg_pool(feats, lens).view(1, -1)
        logits = _clf(pooled).squeeze(0)
        probs  = torch.softmax(logits, dim=-1).cpu().numpy()

    return {label: float(p) for label, p in zip(LABEL_NAMES, probs)}

import gradio as gr

# ── CSS (global Gradio overrides) ─────────────────────────────────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+Pro:wght@400;600;700&family=IBM+Plex+Mono&display=swap');
body, .gradio-container { font-family: 'Source Sans Pro', system-ui, sans-serif !important; }
.gradio-container { background: #f3f4f6 !important; padding: 0 !important; max-width: 100% !important; }
.main { padding: 0 !important; }
footer { display: none !important; }
.moodio-body { max-width: 900px; margin: 0 auto; padding: 40px 56px 80px; }
.moodio-section-label {
    font-size: 11px; font-weight: 700; color: #6a7282;
    text-transform: uppercase; letter-spacing: 1px;
    display: flex; align-items: center; gap: 8px; margin-bottom: 16px;
}
.moodio-section-label::after {
    content: ''; flex: 1; height: 1px; background: #e5e7eb;
}
"""

# ── Hero HTML ─────────────────────────────────────────────────────────────────

HERO_HTML = """
<style>
.moodio-hero {
    background: linear-gradient(135deg, #101828 0%, #0b0f19 60%, #0d1a3a 100%);
    padding: 52px 56px 44px;
    color: #fff;
    position: relative;
    overflow: hidden;
    font-family: 'Source Sans Pro', system-ui, sans-serif;
}
.moodio-hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse 60% 80% at 80% 50%, rgba(21,93,252,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.moodio-waveform {
    position: absolute; right: 56px; top: 50%; transform: translateY(-50%);
    display: flex; align-items: center; gap: 4px; opacity: 0.15;
}
.moodio-waveform .wb {
    width: 4px; border-radius: 2px; background: #fff;
    animation: moodioWave 1.4s ease-in-out infinite alternate;
}
@keyframes moodioWave { 0% { transform: scaleY(0.15); } 100% { transform: scaleY(1); } }
.moodio-hero-logo { font-size: 13px; color: #6a7282; margin-bottom: 20px; display: flex; align-items: center; gap: 8px; }
.moodio-hero h1 {
    font-size: 52px; font-weight: 700; line-height: 1.1;
    letter-spacing: -1px; margin-bottom: 12px;
    background: linear-gradient(to right, #fff 0%, #a5b4fc 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    font-family: 'Source Sans Pro', system-ui, sans-serif;
}
.moodio-hero h1 em { font-style: normal; -webkit-text-fill-color: #ffd210; }
.moodio-hero p { font-size: 16px; color: #9ca3af; max-width: 440px; line-height: 1.6; margin-bottom: 24px; }
.moodio-hero-tags { display: flex; gap: 8px; flex-wrap: wrap; }
.moodio-tag {
    background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.1);
    color: #9ca3af; font-size: 12px; padding: 4px 12px; border-radius: 4px;
    font-family: 'IBM Plex Mono', monospace;
}
.moodio-tag.accent { border-color: rgba(21,93,252,0.5); color: #93b4ff; }
</style>
<div class="moodio-hero">
  <div class="moodio-waveform" aria-hidden="true">
    <div class="wb" style="height:40px;animation-delay:0.00s"></div>
    <div class="wb" style="height:60px;animation-delay:0.07s"></div>
    <div class="wb" style="height:90px;animation-delay:0.14s"></div>
    <div class="wb" style="height:120px;animation-delay:0.21s"></div>
    <div class="wb" style="height:150px;animation-delay:0.28s"></div>
    <div class="wb" style="height:180px;animation-delay:0.35s"></div>
    <div class="wb" style="height:160px;animation-delay:0.28s"></div>
    <div class="wb" style="height:130px;animation-delay:0.21s"></div>
    <div class="wb" style="height:100px;animation-delay:0.14s"></div>
    <div class="wb" style="height:70px;animation-delay:0.07s"></div>
    <div class="wb" style="height:50px;animation-delay:0.00s"></div>
    <div class="wb" style="height:70px;animation-delay:0.07s"></div>
    <div class="wb" style="height:100px;animation-delay:0.14s"></div>
    <div class="wb" style="height:130px;animation-delay:0.21s"></div>
    <div class="wb" style="height:160px;animation-delay:0.28s"></div>
    <div class="wb" style="height:180px;animation-delay:0.35s"></div>
    <div class="wb" style="height:150px;animation-delay:0.28s"></div>
    <div class="wb" style="height:120px;animation-delay:0.21s"></div>
    <div class="wb" style="height:90px;animation-delay:0.14s"></div>
    <div class="wb" style="height:60px;animation-delay:0.07s"></div>
  </div>
  <div class="moodio-hero-logo"><span>🎙</span> Speech Emotion Recognition &nbsp;·&nbsp; Hebrew</div>
  <h1><em>Mood</em>io</h1>
  <p>Detect emotion in Hebrew speech using a fine-tuned wav2vec2 model. Record your voice or upload an audio file.</p>
  <div class="moodio-hero-tags">
    <span class="moodio-tag accent">wav2vec2-IEMOCAP</span>
    <span class="moodio-tag">Hebrew SER</span>
    <span class="moodio-tag">64.1% accuracy</span>
    <span class="moodio-tag">SpeechBrain</span>
  </div>
</div>
"""

with gr.Blocks(css=CSS, title="Moodio") as demo:
    gr.HTML(HERO_HTML)

    with gr.Column(elem_classes="moodio-body"):
        gr.HTML('<div class="moodio-section-label">Try it</div>')
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="numpy",
            label="Record or upload Hebrew speech (3–10 seconds)",
        )
        classify_btn = gr.Button("🎙 Classify Emotion", variant="primary", size="lg")
        label_output = gr.Label(num_top_classes=3, label="Prediction")

    classify_btn.click(fn=infer, inputs=audio_input, outputs=label_output)

if __name__ == "__main__":
    demo.launch()
