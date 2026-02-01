import os
import numpy as np
import librosa
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# -------------------------
# SETTINGS
# -------------------------
DATA_DIR = "data"
SAMPLE_RATE = 16000
N_MFCC = 13
EPOCHS = 20
BATCH_SIZE = 8

COMMANDS = ["up", "down", "left", "right", "go", "stop", "yes", "no"]
label_map = {cmd: i for i, cmd in enumerate(COMMANDS)}

# -------------------------
# FEATURE EXTRACTION
# -------------------------
def extract_mfcc(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    return mfcc.T

# -------------------------
# LOAD DATA
# -------------------------
X = []
y = []

for command in COMMANDS:
    folder = os.path.join(DATA_DIR, command)
    if not os.path.exists(folder):
        print(f"Missing folder: {folder}")
        continue

    for file in os.listdir(folder):
        if file.endswith(".wav"):
            path = os.path.join(folder, file)
            try:
                mfcc = extract_mfcc(path)
                X.append(mfcc)
                y.append(label_map[command])
            except Exception as e:
                print(f"Error loading {path}: {e}")

# SAFETY CHECK
if len(X) == 0:
    raise ValueError("No audio files loaded. Check your data folders.")

# -------------------------
# PREPROCESS
# -------------------------
X = pad_sequences(X, padding="post", dtype="float32")
y = to_categorical(y, num_classes=len(COMMANDS))

print("Data shape:", X.shape)
print("Labels shape:", y.shape)

# -------------------------
# BUILD MODEL
# -------------------------
model = Sequential([
    Masking(mask_value=0.0, input_shape=(None, N_MFCC)),
    LSTM(64),
    Dense(64, activation="relu"),
    Dense(len(COMMANDS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------
# TRAIN
# -------------------------
model.fit(
    X,
    y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# -------------------------
# SAVE MODEL
# -------------------------
model.save("command_lstm_model.h5")
print("✅ Model saved as command_lstm_model.h5")
