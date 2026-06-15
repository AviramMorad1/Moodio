import os
import platform

# Only add ffmpeg DLL path on Windows
if platform.system() == "Windows":
    ffmpeg_bin_path = r"C:\ffmpeg\ffmpeg-8.0.1-full_build-shared\bin"
    if os.path.exists(ffmpeg_bin_path):
        os.add_dll_directory(ffmpeg_bin_path)

import json
import random
import shutil
import torch
import torchaudio


AUDIO_DIR = "Records"
TARGET_SAMPLE_RATE = 16000
EMOTION_MAP = {
    "angry": "ang",
    "happy": "hap",
    "sad": "sad"
}


def convert_and_get_duration(file_path):
    """Resample to 16kHz, convert to mono, save as .wav, return (path, duration)."""
    try:
        waveform, sample_rate = torchaudio.load(file_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        if sample_rate != TARGET_SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=TARGET_SAMPLE_RATE
            )
            waveform = resampler(waveform)
        new_path = os.path.splitext(file_path)[0] + ".wav"
        torchaudio.save(new_path, waveform, TARGET_SAMPLE_RATE)
        if file_path != new_path:
            os.remove(file_path)
        duration = waveform.shape[1] / TARGET_SAMPLE_RATE
        return new_path, duration
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None, None


def build_manifest():
    """Scan AUDIO_DIR, convert files if needed, return manifest dict.

    Paths are stored as '{data_root}/filename.wav' so the JSON works on
    both Windows and Colab regardless of where the script is executed.
    """
    manifest = {}
    print(f"Scanning '{AUDIO_DIR}'...")
    for filename in os.listdir(AUDIO_DIR):
        if filename.lower().endswith(('.opus', '.wav', '.mp3', '.flac')):
            parts = filename.lower().split("_")
            if len(parts) >= 3 and parts[2] in EMOTION_MAP:
                label = EMOTION_MAP[parts[2]]
                full_path = os.path.join(AUDIO_DIR, filename)
                wav_path, duration = convert_and_get_duration(full_path)
                if wav_path:
                    utt_id = os.path.splitext(os.path.basename(wav_path))[0]
                    manifest[utt_id] = {
                        "wav": "{data_root}/" + os.path.basename(wav_path),
                        "length": duration,
                        "emo": label,
                    }
    return manifest


def create_speaker_folds(manifest, n_folds=5, seed=28):
    """Create n_folds speaker-independent train/test JSON splits.

    Each fold holds out a disjoint group of speakers as the test set,
    so no speaker appears in both train and test within a fold.
    With 29 speakers x 9 recordings each, every fold produces a
    perfectly class-balanced test set (3 emotions x N speakers samples).
    """
    # Group utterances by speaker ID (first token before the first '_')
    speakers = {}
    for utt_id, info in manifest.items():
        speaker_id = utt_id.split("_")[0]
        speakers.setdefault(speaker_id, []).append((utt_id, info))

    # Sort numerically, then shuffle once for reproducible fold assignment
    speaker_list = sorted(speakers.keys(), key=lambda x: int(x) if x.isdigit() else x)
    rng = random.Random(seed)
    rng.shuffle(speaker_list)

    # Round-robin assignment so each fold gets roughly the same number of speakers
    folds = [[] for _ in range(n_folds)]
    for i, spk in enumerate(speaker_list):
        folds[i % n_folds].append(spk)

    print(f"\n{n_folds}-Fold Speaker-Independent Split:")
    for i, fold in enumerate(folds):
        print(f"  Fold {i} test speakers : {fold}  ({len(fold) * 9} samples)")

    # Use the NEXT fold's speakers as the validation set for each fold
    # so valid speakers are always disjoint from both train and test speakers.
    for fold_idx in range(n_folds):
        test_speakers  = set(folds[fold_idx])
        valid_speakers = set(folds[(fold_idx + 1) % n_folds])
        train_data, valid_data, test_data = {}, {}, {}

        for spk, utterances in speakers.items():
            if spk in test_speakers:
                target = test_data
            elif spk in valid_speakers:
                target = valid_data
            else:
                target = train_data
            for utt_id, info in utterances:
                target[utt_id] = info

        with open(f"fold_{fold_idx}_train.json", "w", encoding="utf-8") as f:
            json.dump(train_data, f, indent=4)
        with open(f"fold_{fold_idx}_valid.json", "w", encoding="utf-8") as f:
            json.dump(valid_data, f, indent=4)
        with open(f"fold_{fold_idx}_test.json", "w", encoding="utf-8") as f:
            json.dump(test_data, f, indent=4)

        print(f"  fold_{fold_idx}_train.json : {len(train_data)} samples  |  "
              f"fold_{fold_idx}_valid.json : {len(valid_data)} samples  |  "
              f"fold_{fold_idx}_test.json : {len(test_data)} samples")

    # Default train.json / test.json point to fold 0 for backward compatibility
    shutil.copy("fold_0_train.json", "train.json")
    shutil.copy("fold_0_test.json", "test.json")
    print("\nDefault train.json / test.json = fold 0.")


def create_manifests():
    #print("Starting audio conversion and fold manifest generation...")
    manifest = build_manifest()
    #print(f"Total utterances found: {len(manifest)}")
    create_speaker_folds(manifest, n_folds=5)
    print("\nAll fold manifests created successfully.")


if __name__ == "__main__":
    create_manifests()
