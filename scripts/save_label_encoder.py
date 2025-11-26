import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import os

DATA_DIR = "C:/CLG/CLG Codes/DSP Project/processed_data"
MODEL_DIR = "C:/CLG/CLG Codes/DSP Project/models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Load labels
y = np.load(os.path.join(DATA_DIR, "y.npy"))

# Create label encoder
le = LabelEncoder()
le.fit(y)

# Save label encoder
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
print("✅ Label encoder saved!")
