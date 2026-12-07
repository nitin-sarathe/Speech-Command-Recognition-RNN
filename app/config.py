import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folder paths
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

# Saved model & data file paths
MODEL_PATH = os.path.join(MODELS_DIR, "speech_rnn_model.keras")
FEATURES_FILE = os.path.join(FEATURES_DIR, "mfcc_data.npz")

# Audio & MFCC parameters
SAMPLE_RATE = 16000        # 16 kHz standard for speech commands
DURATION = 1.0             # 1 second audio clips
SAMPLES_PER_TRACK = int(SAMPLE_RATE * DURATION)
N_MFCC = 40                # Number of MFCC features per frame
N_FFT = 2048
HOP_LENGTH = 512
MAX_PAD_LEN = 32           # Fixed time-steps for sequential RNN input

# Target commands (sorted alphabetically)
COMMANDS = ['down', 'go', 'left', 'no', 'right', 'stop', 'up', 'yes']