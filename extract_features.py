import os
import numpy as np
from app.config import DATASET_DIR, FEATURES_DIR, FEATURES_FILE, COMMANDS
from utils.audio_features import extract_mfcc_sequence, get_speaker_id

def build_dataset():
    os.makedirs(FEATURES_DIR, exist_ok=True)
    X, y, speakers = [], [], []

    print("Extracting sequential MFCC features from dataset...")
    for label_idx, command in enumerate(COMMANDS):
        cmd_dir = os.path.join(DATASET_DIR, command)
        if not os.path.isdir(cmd_dir):
            continue

        files = [f for f in os.listdir(cmd_dir) if f.endswith(".wav")]
        print(f"Processing '{command}' ({len(files)} files)...")

        for fname in files:
            fpath = os.path.join(cmd_dir, fname)
            try:
                mfcc_seq = extract_mfcc_sequence(fpath)
                X.append(mfcc_seq)
                y.append(label_idx)
                speakers.append(get_speaker_id(fname))
            except Exception as e:
                print(f"Skipped {fname}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    speakers = np.array(speakers)

    np.savez_compressed(FEATURES_FILE, X=X, y=y, speakers=speakers)
    print(f"\nDone! Saved features to {FEATURES_FILE}")
    print(f"X shape: {X.shape}, y shape: {y.shape}, Unique speakers: {len(np.unique(speakers))}")

if __name__ == "__main__":
    build_dataset()