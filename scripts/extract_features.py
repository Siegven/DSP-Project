import os
import json
import librosa
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib

JSON_PATH = "C:/CLG/CLG Codes/DSP Project/datasets/nsynth-test/examples.json"
AUDIO_DIR = "C:/CLG/CLG Codes/DSP Project/datasets/nsynth-test/audio"
PROCESSED_DIR = "C:/CLG/CLG Codes/DSP Project/processed_data"
os.makedirs(PROCESSED_DIR, exist_ok=True)

X = []
y = []

def preprocess_nsynth_style(y_audio, sr, duration=4):
    y_audio = librosa.util.normalize(y_audio)
    target_len = sr * duration
    if len(y_audio) > target_len:
        y_audio = y_audio[:target_len]
    else:
        y_audio = np.pad(y_audio, (0, max(0, target_len - len(y_audio))))
    return y_audio

# Load examples.json
with open(JSON_PATH, 'r') as f:
    data = json.load(f)

for key, val in data.items():
    file_path = os.path.join(AUDIO_DIR, key + ".wav")
    if not os.path.isfile(file_path):
        continue
    y_audio, sr = librosa.load(file_path, sr=22050, mono=True)
    y_audio = preprocess_nsynth_style(y_audio, sr)
    S = librosa.feature.melspectrogram(y=y_audio, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db_resized = np.resize(S_db, (128, 128))
    X.append(S_db_resized)
    y.append(val["instrument_family_str"])  # use instrument family as label

X = np.array(X)[..., np.newaxis]
y = np.array(y)

# Encode labels
le = LabelEncoder()
y_enc = le.fit_transform(y)

np.save(os.path.join(PROCESSED_DIR, "X.npy"), X)
np.save(os.path.join(PROCESSED_DIR, "y.npy"), y_enc)
joblib.dump(le, os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
print("✅ Features and label encoder saved.")