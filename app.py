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

REPORT_HTML = """
<style>
.moodio-report { font-family: 'Source Sans Pro', system-ui, sans-serif; margin-top: 8px; }
/* Divider */
.moodio-divider { border: none; border-top: 1px solid #e5e7eb; margin: 40px 0; }
/* Stat grid */
.moodio-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 32px; }
.moodio-stat {
    background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
    padding: 18px 16px; box-shadow: rgba(0,0,0,0.04) 0px 1px 2px;
    position: relative; overflow: hidden;
}
.moodio-stat::after {
    content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(to right, #155dfc, #4f7dff); border-radius: 0 0 10px 10px;
}
.moodio-stat.green::after { background: linear-gradient(to right, #16a34a, #4ade80); }
.moodio-stat-val { font-size: 26px; font-weight: 700; font-family: 'IBM Plex Mono', monospace; color: #000; line-height: 1; }
.moodio-stat-key { font-size: 12px; color: #6a7282; margin-top: 6px; }
.moodio-stat-sub { font-size: 11px; color: #99a1af; margin-top: 2px; }
.moodio-stat-gain { font-size: 12px; color: #16a34a; font-weight: 700; margin-top: 4px; }
/* Progression chart */
.moodio-prog-card {
    background: #fff; border: 1px solid #e5e7eb; border-radius: 12px;
    box-shadow: rgba(0,0,0,0.04) 0px 1px 2px; overflow: hidden; margin-bottom: 32px;
}
.moodio-prog-head {
    padding: 16px 20px; border-bottom: 1px solid #f3f4f6;
    display: flex; align-items: center; justify-content: space-between;
}
.moodio-prog-head-title { font-size: 14px; font-weight: 600; }
.moodio-prog-head-sub { font-size: 12px; color: #6a7282; }
.moodio-prog-row { display: flex; align-items: center; gap: 12px; padding: 10px 20px; }
.moodio-prog-row:hover { background: #fafafa; }
.moodio-prog-row.best { background: #f0f5ff; }
.moodio-prog-num { width: 20px; font-size: 11px; color: #99a1af; text-align: center; font-family: 'IBM Plex Mono', monospace; }
.moodio-prog-num.best-num { color: #155dfc; font-weight: 700; }
.moodio-prog-name { width: 220px; font-size: 13px; color: #4a5565; }
.moodio-prog-name.best-name { color: #155dfc; font-weight: 600; }
.moodio-prog-bar-bg { flex: 1; height: 10px; background: #f3f4f6; border-radius: 5px; overflow: hidden; }
.moodio-prog-bar { height: 100%; border-radius: 5px; background: #d1d5dc; animation: moodioGrow 0.7s cubic-bezier(0.22,1,0.36,1) both; }
.moodio-prog-bar.best-bar { background: linear-gradient(to right, #155dfc, #4f7dff); }
@keyframes moodioGrow { from { width: 0 !important; } }
.moodio-prog-acc { width: 48px; text-align: right; font-family: 'IBM Plex Mono', monospace; font-size: 13px; color: #6a7282; }
.moodio-prog-acc.best-acc { color: #155dfc; font-weight: 700; }
.moodio-best-badge {
    background: #155dfc; color: #fff; font-size: 10px; font-weight: 700;
    padding: 2px 7px; border-radius: 4px; margin-left: 6px;
}
/* Per-emotion table */
.moodio-emo-card {
    background: #fff; border: 1px solid #e5e7eb; border-radius: 12px;
    box-shadow: rgba(0,0,0,0.04) 0px 1px 2px; overflow: hidden;
}
.moodio-emo-head {
    display: grid; grid-template-columns: 130px 1fr 90px 70px;
    padding: 10px 20px; background: #f9fafb;
    border-bottom: 1px solid #e5e7eb;
    font-size: 11px; font-weight: 700; color: #6a7282;
    text-transform: uppercase; letter-spacing: 0.7px;
}
.moodio-emo-row {
    display: grid; grid-template-columns: 130px 1fr 90px 70px;
    padding: 14px 20px; border-bottom: 1px solid #f3f4f6; align-items: center;
}
.moodio-emo-row:last-child { border-bottom: none; background: #fafafa; }
.moodio-emo-name { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 14px; }
.moodio-mini-bars { display: flex; flex-direction: column; gap: 5px; }
.moodio-mini-row { display: flex; align-items: center; gap: 8px; font-size: 11px; }
.moodio-mini-lbl { width: 56px; color: #6a7282; }
.moodio-mini-bg { flex: 1; height: 6px; background: #f3f4f6; border-radius: 3px; overflow: hidden; }
.moodio-mini-fill { height: 100%; border-radius: 3px; background: linear-gradient(to right, #155dfc, #4f7dff); animation: moodioGrow 0.6s cubic-bezier(0.22,1,0.36,1) both; }
.moodio-mini-val { width: 30px; text-align: right; font-family: 'IBM Plex Mono', monospace; color: #6a7282; }
.moodio-f1-ring {
    width: 40px; height: 40px; border-radius: 50%;
    background: conic-gradient(var(--clr) var(--pct), #f3f4f6 0);
    display: flex; align-items: center; justify-content: center;
    font-size: 9px; font-weight: 700; font-family: 'IBM Plex Mono', monospace;
    color: var(--clr); box-shadow: inset 0 0 0 7px #fff;
}
.moodio-f1-wrap { display: flex; align-items: center; gap: 8px; }
.moodio-f1-val { font-family: 'IBM Plex Mono', monospace; font-size: 14px; font-weight: 700; }
.moodio-samples { font-family: 'IBM Plex Mono', monospace; font-size: 13px; color: #99a1af; }
</style>

<div class="moodio-report">
  <hr class="moodio-divider">

  <div class="moodio-section-label">Model Performance</div>

  <!-- Stat boxes -->
  <div class="moodio-stats">
    <div class="moodio-stat">
      <div class="moodio-stat-val">64.1%</div>
      <div class="moodio-stat-key">Mean Accuracy</div>
      <div class="moodio-stat-sub">± 0.071 · 5 folds</div>
    </div>
    <div class="moodio-stat">
      <div class="moodio-stat-val">0.631</div>
      <div class="moodio-stat-key">Macro F1</div>
      <div class="moodio-stat-sub">± 0.077 · 5 folds</div>
    </div>
    <div class="moodio-stat">
      <div class="moodio-stat-val">77.8%</div>
      <div class="moodio-stat-key">Best Single Fold</div>
      <div class="moodio-stat-sub">Macro F1: 0.777</div>
    </div>
    <div class="moodio-stat green">
      <div class="moodio-stat-val">+18.1</div>
      <div class="moodio-stat-key">Gain vs Zero-shot</div>
      <div class="moodio-stat-gain">46% → 64.1%</div>
    </div>
  </div>

  <!-- Progression chart -->
  <div class="moodio-prog-card">
    <div class="moodio-prog-head">
      <span class="moodio-prog-head-title">Development Progression</span>
      <span class="moodio-prog-head-sub">Mean Accuracy across 5 folds</span>
    </div>
    <div class="moodio-prog-row">
      <span class="moodio-prog-num">1</span>
      <span class="moodio-prog-name">Zero-shot (no fine-tuning)</span>
      <div class="moodio-prog-bar-bg"><div class="moodio-prog-bar" style="width:46%"></div></div>
      <span class="moodio-prog-acc">46.0%</span>
    </div>
    <div class="moodio-prog-row">
      <span class="moodio-prog-num">2</span>
      <span class="moodio-prog-name">Fine-tune head only</span>
      <div class="moodio-prog-bar-bg"><div class="moodio-prog-bar" style="width:55.8%"></div></div>
      <span class="moodio-prog-acc">55.8%</span>
    </div>
    <div class="moodio-prog-row">
      <span class="moodio-prog-num">3</span>
      <span class="moodio-prog-name">+ last 2 Transformer layers</span>
      <div class="moodio-prog-bar-bg"><div class="moodio-prog-bar" style="width:57.2%"></div></div>
      <span class="moodio-prog-acc">57.2%</span>
    </div>
    <div class="moodio-prog-row">
      <span class="moodio-prog-num">4</span>
      <span class="moodio-prog-name">+ augmentation ×2 (speed + drop)</span>
      <div class="moodio-prog-bar-bg"><div class="moodio-prog-bar" style="width:58%"></div></div>
      <span class="moodio-prog-acc">58.0%</span>
    </div>
    <div class="moodio-prog-row best">
      <span class="moodio-prog-num best-num">5</span>
      <span class="moodio-prog-name best-name">
        + augmentation ×3 + label smoothing
        <span class="moodio-best-badge">BEST</span>
      </span>
      <div class="moodio-prog-bar-bg"><div class="moodio-prog-bar best-bar" style="width:64.1%"></div></div>
      <span class="moodio-prog-acc best-acc">64.1%</span>
    </div>
  </div>

  <!-- Per-emotion table -->
  <div class="moodio-section-label" style="margin-top:32px;">Per-Emotion Breakdown</div>
  <div class="moodio-emo-card">
    <div class="moodio-emo-head">
      <span>Emotion</span><span>Precision / Recall</span><span>F1 Score</span><span>Samples</span>
    </div>

    <!-- Angry -->
    <div class="moodio-emo-row">
      <div class="moodio-emo-name">😠 Angry</div>
      <div class="moodio-mini-bars">
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Precision</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:69%;animation-delay:0.05s"></div></div>
          <span class="moodio-mini-val">0.69</span>
        </div>
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Recall</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:55%;animation-delay:0.10s;opacity:0.5"></div></div>
          <span class="moodio-mini-val">0.55</span>
        </div>
      </div>
      <div class="moodio-f1-wrap">
        <div class="moodio-f1-ring" style="--clr:#f59e0b;--pct:61%">0.61</div>
        <span class="moodio-f1-val" style="color:#f59e0b;">0.61</span>
      </div>
      <span class="moodio-samples">87</span>
    </div>

    <!-- Happy -->
    <div class="moodio-emo-row">
      <div class="moodio-emo-name">😄 Happy</div>
      <div class="moodio-mini-bars">
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Precision</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:56%;animation-delay:0.15s"></div></div>
          <span class="moodio-mini-val">0.56</span>
        </div>
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Recall</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:63%;animation-delay:0.20s;opacity:0.5"></div></div>
          <span class="moodio-mini-val">0.63</span>
        </div>
      </div>
      <div class="moodio-f1-wrap">
        <div class="moodio-f1-ring" style="--clr:#ef4444;--pct:59%">0.59</div>
        <span class="moodio-f1-val" style="color:#ef4444;">0.59</span>
      </div>
      <span class="moodio-samples">86</span>
    </div>

    <!-- Sad -->
    <div class="moodio-emo-row">
      <div class="moodio-emo-name">😢 Sad</div>
      <div class="moodio-mini-bars">
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Precision</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:70%;animation-delay:0.25s"></div></div>
          <span class="moodio-mini-val">0.70</span>
        </div>
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Recall</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:75%;animation-delay:0.30s;opacity:0.5"></div></div>
          <span class="moodio-mini-val">0.75</span>
        </div>
      </div>
      <div class="moodio-f1-wrap">
        <div class="moodio-f1-ring" style="--clr:#16a34a;--pct:72%">0.72</div>
        <span class="moodio-f1-val" style="color:#16a34a;">0.72</span>
      </div>
      <span class="moodio-samples">87</span>
    </div>

    <!-- Macro Avg -->
    <div class="moodio-emo-row">
      <div class="moodio-emo-name" style="color:#6a7282;font-size:13px;">Macro Avg</div>
      <div class="moodio-mini-bars">
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Precision</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:65%;animation-delay:0.35s"></div></div>
          <span class="moodio-mini-val">0.65</span>
        </div>
        <div class="moodio-mini-row">
          <span class="moodio-mini-lbl">Recall</span>
          <div class="moodio-mini-bg"><div class="moodio-mini-fill" style="width:64%;animation-delay:0.40s;opacity:0.5"></div></div>
          <span class="moodio-mini-val">0.64</span>
        </div>
      </div>
      <div class="moodio-f1-wrap">
        <div class="moodio-f1-ring" style="--clr:#155dfc;--pct:64%">0.64</div>
        <span class="moodio-f1-val" style="color:#155dfc;">0.64</span>
      </div>
      <span class="moodio-samples" style="color:#4a5565;font-weight:700;">260</span>
    </div>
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
        gr.HTML(REPORT_HTML)

    classify_btn.click(fn=infer, inputs=audio_input, outputs=label_output)

if __name__ == "__main__":
    demo.launch()
