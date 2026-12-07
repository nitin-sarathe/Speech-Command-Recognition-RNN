import os
import uuid
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from app.config import MODEL_PATH, UPLOADS_DIR, COMMANDS
from utils.audio_features import extract_mfcc_sequence

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

os.makedirs(UPLOADS_DIR, exist_ok=True)

print("Loading trained RNN model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", commands=COMMANDS)

@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    # Save temporary wav file
    temp_filename = f"{uuid.uuid4().hex}.wav"
    temp_path = os.path.join(UPLOADS_DIR, temp_filename)
    file.save(temp_path)

    try:
        # Extract sequential MFCCs: shape (32, 40) -> add batch dim (1, 32, 40)
        mfcc_seq = extract_mfcc_sequence(temp_path)
        input_data = np.expand_dims(mfcc_seq, axis=0)

        probs = model.predict(input_data, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        predicted_command = COMMANDS[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        all_probs = {COMMANDS[i]: round(float(probs[i]) * 100, 2) for i in range(len(COMMANDS))}

        return jsonify({
            "command": predicted_command.upper(),
            "confidence": round(confidence, 2),
            "probabilities": all_probs
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    app.run(debug=True, port=5000)