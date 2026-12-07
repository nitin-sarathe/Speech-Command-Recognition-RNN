# 🎙️ Speech Command Recognition (RNN + Flask)

A speaker-independent **Speech Command Recognition** web application built using **MFCC audio feature extraction**, a **Bidirectional LSTM (RNN)** model in **TensorFlow/Keras**, and a **Flask** web interface.

---

## 🚀 Features
- **Audio Feature Extraction:** Extracts Mel-Frequency Cepstral Coefficients (MFCCs) from raw `.wav` audio files.
- **Deep Learning Model:** Trained Bidirectional LSTM network (`speech_rnn_model.keras`) for accurate voice command classification.
- **Web Interface:** Interactive Flask web app to upload/record audio and get real-time command predictions.
- **Training Visuals:** Includes model accuracy/loss training history and confusion matrix plots.

---

## 📂 Project Structure
```text
Speech_Command_Recognition/
├── app/
│   ├── __init__.py
│   ├── config.py              # App paths and supported voice commands
│   └── main.py                # Flask routes and model inference logic
├── models/
│   └── speech_rnn_model.keras # Pre-trained Bidirectional LSTM model
├── static/
│   ├── confusion_matrix.png
│   └── training_history.png
├── templates/
│   └── index.html             # Frontend UI
├── utils/
│   ├── __init__.py
│   └── audio_features.py      # MFCC sequence extraction utilities
├── download_data.py           # Script to download speech dataset
├── extract_features.py        # Script to extract MFCC features
├── train_model.py             # Script to train and evaluate the RNN model
├── requirements.txt           # Python dependencies
└── .gitignore