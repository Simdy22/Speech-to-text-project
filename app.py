import os
import numpy as np
import librosa
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------
# SETTINGS
# -----------------------
UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "command_lstm_model.h5"
SAMPLE_RATE = 16000
N_MFCC = 13

COMMANDS = ["up", "down", "left", "right", "go", "stop", "yes", "no"]

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = load_model(MODEL_PATH)

# -----------------------
# AUDIO PROCESSING
# -----------------------
def extract_mfcc(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    return mfcc.T

# -----------------------
# ROUTES
# -----------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        file = request.files["audio"]

        if file:
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)

            mfcc = extract_mfcc(file_path)
            mfcc = pad_sequences([mfcc], padding="post", dtype="float32")

            probs = model.predict(mfcc)
            predicted_index = np.argmax(probs)
            prediction = COMMANDS[predicted_index]

    return render_template("index.html", prediction=prediction)

# -----------------------
if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)
