"""
This script is a web app for audio analysis using machine learning models.
"""

from flask import Flask, render_template, request, redirect, url_for, session
import os
import librosa
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import joblib
import soundfile as sf
import json
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = 'supersecretkey'  # for session

UPLOAD_DIR = "C:/CLG/CLG Codes/DSP Project/web_app/static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

MODEL_PATH = "C:/CLG/CLG Codes/DSP Project/models/cnn_model.h5"
LABEL_ENCODER_PATH = "C:/CLG/CLG Codes/DSP Project/models/label_encoder.pkl"

model = load_model(MODEL_PATH)
le = joblib.load(LABEL_ENCODER_PATH)

# ----------------------
# Preprocess NSynth audio with noise
# ----------------------
def preprocess_nsynth_with_noise(audio_path, duration=4, sr=22050, noise_factor=0.005):
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    noise = np.random.normal(0, noise_factor, y.shape)
    y_noisy = y + noise
    y_noisy = np.clip(y_noisy, -1.0, 1.0)
    y_noisy = librosa.util.normalize(y_noisy)
    target_len = sr * duration
    if len(y_noisy) > target_len:
        y_noisy = y_noisy[:target_len]
    else:
        y_noisy = np.pad(y_noisy, (0, max(0, target_len - len(y_noisy))))
    temp_path = os.path.join(UPLOAD_DIR, "temp_nsynth.wav")
    sf.write(temp_path, y_noisy, sr)
    return temp_path, y, y_noisy  # return also original and noisy arrays

# ----------------------
# Extract spectrograms
# ----------------------
def save_spectrogram(y_array, filename):
    plt.figure(figsize=(4,4))
    S = librosa.feature.melspectrogram(y=y_array, sr=22050, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    plt.imshow(S_db, aspect='auto', origin='lower', cmap='viridis')
    plt.axis('off')
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    plt.close()
    return np.resize(S_db, (128,128))[np.newaxis, ..., np.newaxis]

# ----------------------
# Routes
# ----------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["GET","POST"])
def upload():
    if request.method == "POST":
        f = request.files["audio_file"]
        filename = secure_filename(f.filename)
        file_path = os.path.join(UPLOAD_DIR, filename)
        f.save(file_path)
        session['uploaded_file'] = filename
        return redirect(url_for('analysis'))
    return render_template("upload.html")

@app.route("/analysis", methods=["GET","POST"])
def analysis():
    if 'uploaded_file' not in session:
        return redirect(url_for('upload'))

    filename = session['uploaded_file']
    file_path = os.path.join(UPLOAD_DIR, filename)
    noise_val = 0.005
    if request.method == "POST":
        noise_val = float(request.form.get("noise", 0.005))

    noisy_path, y_orig, y_noisy = preprocess_nsynth_with_noise(file_path, noise_factor=noise_val)
    spec_orig_path = os.path.join(UPLOAD_DIR, "spec_original.png")
    spec_noisy_path = os.path.join(UPLOAD_DIR, "spec_noisy.png")
    
    # Save original and noisy spectrograms
    save_spectrogram(y_orig, spec_orig_path)
    X_input = save_spectrogram(y_noisy, spec_noisy_path)
    
    # Prediction
    pred = model.predict(X_input)[0]
    idx = np.argmax(pred)
    prediction = le.inverse_transform([idx])[0]
    confidence = round(pred[idx]*100,2)
    all_conf = pred.tolist()
    labels = le.classes_.tolist()
    
    # Predicted NSynth spectrogram (closest sample)
    predicted_sample_path = os.path.join(UPLOAD_DIR, f"spec_predicted_{prediction}.png")
    if not os.path.exists(predicted_sample_path):
        # For demo, use first NSynth sample with that instrument family
        # You can improve by finding closest MFCC match
        predicted_sample_wav = file_path  # placeholder, later: closest sample
        save_spectrogram(librosa.load(predicted_sample_wav, sr=22050)[0], predicted_sample_path)

    return render_template(
        "analysis.html",
        prediction=prediction,
        confidence=confidence,
        all_conf=json.dumps(all_conf),
        labels=json.dumps(labels),
        noise_val=noise_val,
        spec_orig=os.path.basename(spec_orig_path),
        spec_noisy=os.path.basename(spec_noisy_path),
        spec_pred=os.path.basename(predicted_sample_path)
    )

if __name__ == "__main__":
    app.run(debug=True)
