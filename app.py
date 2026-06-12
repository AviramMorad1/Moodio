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
