import os
import numpy as np
import librosa
from app.config import (
    SAMPLE_RATE, SAMPLES_PER_TRACK, N_MFCC, N_FFT, HOP_LENGTH, MAX_PAD_LEN
)

def extract_mfcc_sequence(file_path):
    """
    Loads an audio file, standardizes its length to 1 second,
    and returns sequential MFCCs of shape (MAX_PAD_LEN, N_MFCC).
    """
    signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    # Ensure exact 1-second length (pad with zeros or trim)
    if len(signal) < SAMPLES_PER_TRACK:
        signal = np.pad(signal, (0, SAMPLES_PER_TRACK - len(signal)), mode="constant")
    else:
        signal = signal[:SAMPLES_PER_TRACK]

    # Extract MFCCs -> shape: (N_MFCC, time_steps)
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    # Transpose to (time_steps, N_MFCC) for RNN sequential input
    mfcc = mfcc.T

    # Pad or truncate time_steps to MAX_PAD_LEN (32)
    if mfcc.shape[0] < MAX_PAD_LEN:
        pad_width = MAX_PAD_LEN - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)), mode="constant")
    else:
        mfcc = mfcc[:MAX_PAD_LEN, :]

    return mfcc.astype(np.float32)

def get_speaker_id(filename):
    """
    Extracts the unique speaker hash from filenames like '0a7c2a8d_nohash_0.wav'.
    """
    return os.path.basename(filename).split("_")[0]