import os
import shutil
import urllib.request
import zipfile

URL = "http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"
ZIP_PATH = "mini_speech_commands.zip"
EXTRACT_DIR = "temp_data"
TARGET_DIR = "dataset"

print("Downloading mini_speech_commands dataset (~180 MB)...")
urllib.request.urlretrieve(URL, ZIP_PATH)
print("Download complete! Extracting...")

with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
    zip_ref.extractall(EXTRACT_DIR)

extracted_sub = os.path.join(EXTRACT_DIR, "mini_speech_commands")
os.makedirs(TARGET_DIR, exist_ok=True)

for item in os.listdir(extracted_sub):
    s = os.path.join(extracted_sub, item)
    d = os.path.join(TARGET_DIR, item)
    if os.path.isdir(s):
        if os.path.exists(d):
            shutil.rmtree(d)
        shutil.move(s, d)

os.remove(ZIP_PATH)
shutil.rmtree(EXTRACT_DIR)
print("Dataset ready inside 'dataset/' folder! Commands:", os.listdir(TARGET_DIR))