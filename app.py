import warnings
warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from pathlib import Path
from scipy import signal as scipy_signal
from speechbrain.inference.interfaces import foreign_class

# ── Config ────────────────────────────────────────────────────────────────────

BEST_FOLD   = 0          # change to whichever fold had highest test accuracy
TARGET_SR   = 16_000
LABEL_NAMES = ["angry", "happy", "sad"]
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"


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

# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess_audio(sample_rate: int, audio: np.ndarray) -> np.ndarray:
    """Match the preprocessing applied to Records_16k/ before training:
    float32 in [-1, 1], mono, 16 kHz."""
    # Normalize to float32 in [-1, 1] — same as sf.read(..., dtype="float32")
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)

    # Stereo → mono
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample to 16 kHz
    if sample_rate != TARGET_SR:
        target_len = int(len(audio) * TARGET_SR / sample_rate)
        audio = scipy_signal.resample(audio, target_len)

    return audio

# ── Inference ─────────────────────────────────────────────────────────────────

def infer(audio_path: str | None):
    _ensure_model()

    if audio_path is None:
        return None

    audio, sample_rate = sf.read(audio_path, dtype="float32")
    audio = preprocess_audio(sample_rate, audio)

    if len(audio) == 0:
        return None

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
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

/* ── Canvas ──────────────────────────────────────────────────────────────── */
body, .gradio-container {
    font-family: system-ui, -apple-system, sans-serif !important;
    color: #15171c;
}
.gradio-container {
    background: #f6f5f2 !important;
    background-image:
        radial-gradient(ellipse 70% 45% at 50% -6%, rgba(59,130,246,0.06), transparent 60%);
    padding: 0 !important;
    max-width: 100% !important;
}
.main { padding: 0 !important; }
footer { display: none !important; }

#moodio-app { max-width: 560px; margin: 0 auto; padding: 84px 28px 120px; }

/* ── Header / signature ──────────────────────────────────────────────────── */
.moodio-eyebrow {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px; font-weight: 500; letter-spacing: 3.5px;
    text-transform: uppercase; color: #8a8d93; margin-bottom: 18px;
}
.moodio-wordmark {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 64px; font-weight: 700; line-height: 1;
    letter-spacing: -2.5px; color: #15171c; margin: 0;
}
.moodio-wordmark .dot { color: #f5a312; }
.moodio-spectrum {
    position: relative; height: 4px; border-radius: 2px; margin: 26px 0 14px;
    background: linear-gradient(90deg, #2563eb 0%, #f5a312 50%, #dc2626 100%);
    overflow: hidden;
}
.moodio-spectrum::after {
    content: ''; position: absolute; inset: 0;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.7), transparent);
    transform: translateX(-100%);
    animation: moodioSheen 4.5s ease-in-out infinite;
}
@keyframes moodioSheen { 0% { transform: translateX(-100%); } 55%,100% { transform: translateX(200%); } }
.moodio-scale {
    display: flex; justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace; font-size: 10px;
    letter-spacing: 2px; text-transform: uppercase; font-weight: 500;
    margin-bottom: 30px;
}
.moodio-scale span:nth-child(1) { color: #2563eb; }
.moodio-scale span:nth-child(2) { color: #c47e0a; }
.moodio-scale span:nth-child(3) { color: #dc2626; }
.moodio-lede {
    font-size: 15px; line-height: 1.6; color: #5b6068; max-width: 420px; margin: 0 0 40px;
}

/* ── Gradio component overrides (scoped) ─────────────────────────────────── */
#moodio-app .block, #moodio-app .form,
#moodio-app .gr-group, #moodio-app .gradio-group {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
#moodio-app label, #moodio-app .label-wrap span,
#moodio-app span[data-testid="block-info"] {
    color: #6b7078 !important; font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important; letter-spacing: 0.5px !important;
}
#moodio-audio {
    background: #ffffff !important;
    border: 1px solid #e4e2dc !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03) !important;
    transition: border-color .25s ease, box-shadow .25s ease;
}
#moodio-audio:hover { border-color: #cfccc3 !important; box-shadow: 0 4px 16px -8px rgba(0,0,0,0.12) !important; }

#moodio-btn {
    background: #15171c !important; color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 700 !important; font-size: 15px !important; letter-spacing: -0.2px;
    border: none !important; border-radius: 12px !important;
    box-shadow: 0 8px 22px -12px rgba(0,0,0,0.5) !important;
    transition: transform .15s ease, box-shadow .25s ease, background .2s ease;
}
#moodio-btn:hover {
    transform: translateY(-1px); background: #000 !important;
    box-shadow: 0 12px 28px -10px rgba(245,163,18,0.4), 0 0 0 1px rgba(245,163,18,0.5) !important;
}

#moodio-out {
    background: #ffffff !important;
    border: 1px solid #e4e2dc !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03) !important;
    margin-top: 8px;
}
/* Top predicted class (large heading inside the Label) */
#moodio-out .output-class, #moodio-out .label-wrap > span:first-child {
    color: #15171c !important; font-family: 'Space Grotesk', sans-serif !important;
}
/* Per-class confidence rows */
#moodio-out .bar { background: linear-gradient(90deg, #2563eb, #f5a312) !important; opacity: 1 !important; }
#moodio-out .label-wrap .label, #moodio-out .label-wrap span {
    color: #15171c !important; font-weight: 500 !important;
}

@media (prefers-reduced-motion: reduce) {
    .moodio-spectrum::after { animation: none; }
}
@media (max-width: 600px) {
    #moodio-app { padding: 56px 20px 80px; }
    .moodio-wordmark { font-size: 48px; }
}
"""

# ── Header HTML (signature: the three-emotion spectrum) ───────────────────────

HEADER_HTML = """
<div class="moodio-eyebrow">Hebrew · Speech Emotion</div>
<h1 class="moodio-wordmark">Moodio<span class="dot">.</span></h1>
<div class="moodio-spectrum" aria-hidden="true"></div>
<div class="moodio-scale"><span>Sad</span><span>Happy</span><span>Angry</span></div>
<p class="moodio-lede">Record or upload a short Hebrew clip. A fine-tuned wav2vec2 model reads the feeling carried in the voice.</p>
"""


with gr.Blocks(css=CSS, title="Moodio") as demo:
    with gr.Column(elem_id="moodio-app"):
        gr.HTML(HEADER_HTML)
        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Record or upload Hebrew speech (3–10 seconds)",
            elem_id="moodio-audio",
        )
        classify_btn = gr.Button(
            "Read the emotion", variant="primary", size="lg", elem_id="moodio-btn"
        )
        label_output = gr.Label(
            num_top_classes=3, label="Prediction", elem_id="moodio-out"
        )

    classify_btn.click(fn=infer, inputs=audio_input, outputs=label_output)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share=True)
