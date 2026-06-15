import json
import random
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from pathlib import Path
from scipy import signal as scipy_signal
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, f1_score
from speechbrain.inference.interfaces import foreign_class, Pretrained

# Monkeypatch Pretrained to support "mps" (and other devices like "xpu", "npu") on speechbrain 1.1.0+
@property
def device_type_prop(self):
    if hasattr(self, "_device_type"):
        return self._device_type
    dev = getattr(self, "device", "cpu")
    if dev is None:
        return "cpu"
    if "cuda" in dev:
        return "cuda"
    if "mps" in dev:
        return "mps"
    return "cpu"

@device_type_prop.setter
def device_type_prop(self, val):
    self._device_type = val

Pretrained.device_type = device_type_prop


DATA_ROOT    = "Records_16k"
N_FOLDS      = 5
EPOCHS       = 40
BATCH_SIZE   = 16
LR_WAV2VEC   = 1e-5
LR_HEAD      = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE     = 8
MIN_EPOCHS   = 20
GRAD_CLIP    = 1.0
DROPOUT          = 0.3
UNFREEZE_LAYERS  = 2
RESULTS_DIR      = Path("results_test")
APPROACH_A_DIR   = Path("results")

LABEL_MAP    = {"ang": 0, "hap": 1, "sad": 2}
LABEL_NAMES  = ["angry", "happy", "sad"]


USE_SPEED_PERTURB = True   # resample to 0.9× or 1.1× speed then trim/pad
USE_DROP_CHUNK    = True   # zero out a random contiguous waveform segment
LABEL_SMOOTHING   = 0.1   # set to 0.0 to disable
CLASS_WEIGHTS     = torch.tensor([1.0, 1.5, 1.0])  # upweight happy (weakest class)

TARGET_SR = 16_000

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print(f"Device: {device}\n")

# Data augmentation functions

def speed_perturb(audio: np.ndarray, factor: float) -> np.ndarray:
    orig_len  = len(audio)
    new_len   = int(orig_len / factor)
    resampled = scipy_signal.resample(audio, new_len)
    if len(resampled) >= orig_len:
        return resampled[:orig_len]
    return np.pad(resampled, (0, orig_len - len(resampled)))

def drop_chunk(audio: np.ndarray, min_ms: int = 50, max_ms: int = 400) -> np.ndarray:
    min_s = int(TARGET_SR * min_ms / 1000)
    max_s = int(TARGET_SR * max_ms / 1000)
    chunk = random.randint(min_s, min(max_s, len(audio)))
    start = random.randint(0, max(0, len(audio) - chunk))
    audio = audio.copy()
    audio[start : start + chunk] = 0.0
    return audio

def augment_audio(audio: np.ndarray) -> np.ndarray:
    if USE_SPEED_PERTURB and random.random() < 0.5:
        audio = speed_perturb(audio, random.choice([0.9, 1.1]))
    if USE_DROP_CHUNK and random.random() < 0.5:
        audio = drop_chunk(audio)
    return audio

# Loading model

print("Loading wav2vec2 encoder...")
_base = foreign_class(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    pymodule_file="custom_interface.py",
    classname="CustomEncoderWav2vec2Classifier",
    run_opts={"device": device},
)
wav2vec2 = _base.mods.wav2vec2
avg_pool  = _base.mods.avg_pool
del _base

def set_trainable_layers(model, n_top_layers):
    for param in model.parameters():
        param.requires_grad_(False)
    encoder_layers = model.model.encoder.layers
    for layer in encoder_layers[-n_top_layers:]:
        for param in layer.parameters():
            param.requires_grad_(True)
    for param in model.model.encoder.layer_norm.parameters():
        param.requires_grad_(True)

set_trainable_layers(wav2vec2, UNFREEZE_LAYERS)
n_frozen    = sum(not p.requires_grad for p in wav2vec2.parameters())
n_trainable = sum(p.requires_grad     for p in wav2vec2.parameters())
print(f"wav2vec2 — frozen: {n_frozen:,}  trainable: {n_trainable:,}  (top {UNFREEZE_LAYERS} transformer layers)\n")

# Dataset 

class SERDataset(Dataset):
    def __init__(self, json_path: str, data_root: str, augment: bool = False):
        with open(json_path) as f:
            raw = json.load(f)
        self.samples = [
            (info["wav"].replace("{data_root}", data_root), LABEL_MAP[info["emo"]])
            for info in raw.values()
        ]
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        audio, _ = sf.read(path, dtype="float32")
        if self.augment:
            audio = augment_audio(audio)
        return torch.from_numpy(np.ascontiguousarray(audio)), label


def collate_fn(batch):
    waveforms, labels = zip(*batch)
    lengths = torch.tensor([w.shape[0] for w in waveforms])
    max_len = int(lengths.max())
    padded  = torch.zeros(len(waveforms), max_len)
    for i, (wav, length) in enumerate(zip(waveforms, lengths)):
        padded[i, :length] = wav
    rel_lengths = lengths.float() / max_len
    return padded, rel_lengths, torch.tensor(labels)


# Classifier 

class Classifier(nn.Module):
    def __init__(self, input_dim: int = 768, hidden_dim: int = 256,
                 n_classes: int = 3, dropout: float = DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)

    def forward(self, x):
        return self.net(x)


#  Helpers 

def extract(wavs, lens, no_grad=False):
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        feats = wav2vec2(wavs)
    pooled = avg_pool(feats, lens)
    return pooled.view(pooled.shape[0], -1)

def train_epoch(clf, loader, optimizer, criterion):
    wav2vec2.train()
    clf.train()
    total_loss, correct, total = 0.0, 0, 0
    for wavs, lens, labels in loader:
        wavs, lens, labels = wavs.to(device), lens.to(device), labels.to(device)
        feats  = extract(wavs, lens, no_grad=False)
        logits = clf(feats)
        loss   = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(wav2vec2.parameters()) + list(clf.parameters()), GRAD_CLIP
        )
        optimizer.step()
        total_loss += loss.item()
        correct    += (logits.argmax(-1) == labels).sum().item()
        total      += len(labels)
    return total_loss / len(loader), correct / total

@torch.no_grad()
def evaluate(clf, loader):
    wav2vec2.eval()
    clf.eval()
    all_preds, all_targets = [], []
    for wavs, lens, labels in loader:
        feats = extract(wavs.to(device), lens.to(device), no_grad=True)
        preds = clf(feats).argmax(-1).cpu()
        all_preds.append(preds)
        all_targets.append(labels)
    return torch.cat(all_preds).numpy(), torch.cat(all_targets).numpy()


# Training loop

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
criterion     = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING,
                                    weight=CLASS_WEIGHTS.to(device))
all_test_accs = []
fold_results  = []   # (preds, targets) per fold for pooled summary

for fold in range(N_FOLDS):
    print(f"\n{'='*55}\n  FOLD {fold}\n{'='*55}")

    train_ds = SERDataset(f"fold_{fold}_train.json", DATA_ROOT, augment=True)
    valid_ds = SERDataset(f"fold_{fold}_valid.json", DATA_ROOT, augment=False)
    test_ds  = SERDataset(f"fold_{fold}_test.json",  DATA_ROOT, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    valid_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    clf = Classifier().to(device)
    ckpt_a = APPROACH_A_DIR / f"fold_{fold}" / "classifier_best.pt"
    if ckpt_a.exists():
        clf.load_state_dict({k: v.to(device) for k, v in torch.load(ckpt_a, map_location=device).items()})
    else:
        print(f"No checkpoint found, starting from random init.")

    _base = foreign_class(
        source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
        pymodule_file="custom_interface.py",
        classname="CustomEncoderWav2vec2Classifier",
        run_opts={"device": device},
    )
    wav2vec2.load_state_dict(_base.mods.wav2vec2.state_dict())
    del _base
    set_trainable_layers(wav2vec2, UNFREEZE_LAYERS)

    optimizer = torch.optim.AdamW([
        {"params": [p for p in wav2vec2.parameters() if p.requires_grad],
         "lr": LR_WAV2VEC, "weight_decay": WEIGHT_DECAY},
        {"params": clf.parameters(),
         "lr": LR_HEAD, "weight_decay": WEIGHT_DECAY},
    ])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=4)

    best_val_acc   = 0.0
    best_clf_state = None
    best_w2v_state = None
    best_epoch     = 0
    no_improve     = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc        = train_epoch(clf, train_loader, optimizer, criterion)
        val_preds, val_targets = evaluate(clf, valid_loader)
        val_acc                = (val_preds == val_targets).mean()

        scheduler.step(1 - val_acc)
        print(f"  Ep {epoch:2d}/{EPOCHS}  loss={tr_loss:.4f}  train_acc={tr_acc:.3f}  val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            best_epoch     = epoch
            best_clf_state = {k: v.cpu().clone() for k, v in clf.state_dict().items()}
            best_w2v_state = {k: v.cpu().clone() for k, v in wav2vec2.state_dict().items()}
            no_improve     = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE and epoch >= MIN_EPOCHS:
                print(f"  Early stopping at epoch {epoch}.")
                break

    clf.load_state_dict({k: v.to(device) for k, v in best_clf_state.items()})
    wav2vec2.load_state_dict({k: v.to(device) for k, v in best_w2v_state.items()})

    test_preds, test_targets = evaluate(clf, test_loader)
    test_acc  = (test_preds == test_targets).mean()
    test_f1   = f1_score(test_targets, test_preds, average="macro")
    all_test_accs.append(test_acc)
    fold_results.append((test_preds, test_targets))

    fold_dir = RESULTS_DIR / f"fold_{fold}"
    fold_dir.mkdir(exist_ok=True)
    torch.save(best_clf_state, fold_dir / "classifier_best.pt")
    torch.save(best_w2v_state, fold_dir / "wav2vec2_best.pt")

    print(f"\n  Test accuracy : {test_acc:.3f}  macro F1: {test_f1:.3f}  "
          f"(best val: {best_val_acc:.3f} at epoch {best_epoch})")
    print(f"\n  Classification Report — Fold {fold}:")
    print(classification_report(test_targets, test_preds, target_names=LABEL_NAMES))

#  Summary 

all_f1s          = [f1_score(r[1], r[0], average="macro") for r in fold_results]
all_preds_flat   = np.concatenate([r[0] for r in fold_results])
all_targets_flat = np.concatenate([r[1] for r in fold_results])
best_fold        = int(np.argmax(all_test_accs))

print("\n" + "="*55)
print("CROSS-VALIDATION SUMMARY")
print("="*55)
for i, (acc, f1) in enumerate(zip(all_test_accs, all_f1s)):
    marker = "  ← best" if i == best_fold else ""
    print(f"  Fold {i}: acc={acc:.3f}  macro_f1={f1:.3f}{marker}")

print(f"\n  Mean ± Std (acc) : {np.mean(all_test_accs):.3f} ± {np.std(all_test_accs):.3f}")
print(f"  Mean ± Std (f1)  : {np.mean(all_f1s):.3f} ± {np.std(all_f1s):.3f}")
print(f"  Best fold        : Fold {best_fold} — acc={all_test_accs[best_fold]:.3f}  macro_f1={all_f1s[best_fold]:.3f}")

print(f"\n  Pooled classification report (all {N_FOLDS} folds):")
print(classification_report(all_targets_flat, all_preds_flat, target_names=LABEL_NAMES))
