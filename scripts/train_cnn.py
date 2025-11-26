import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import joblib
import os

PROCESSED_DIR = "C:/CLG/CLG Codes/DSP Project/processed_data"
MODEL_DIR = "C:/CLG/CLG Codes/DSP Project/models"
os.makedirs(MODEL_DIR, exist_ok=True)

X = np.load(os.path.join(PROCESSED_DIR, "X.npy"))
y = np.load(os.path.join(PROCESSED_DIR, "y.npy"))
le = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))

y_cat = to_categorical(y, num_classes=len(le.classes_))

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,1)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(len(le.classes_), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()
model.fit(X, y_cat, epochs=30, batch_size=32, validation_split=0.1)

model.save(os.path.join(MODEL_DIR, "cnn_model.h5"))
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
print("✅ CNN model trained and saved.")
