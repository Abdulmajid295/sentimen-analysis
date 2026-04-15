import os
# 🔥 Hindari error OpenBLAS (memory)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# Load model & vectorizer
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# 🔥 Preprocessing (HARUS SAMA dengan training)
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    return " ".join(tokens)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""

    if request.method == "POST":
        text = request.form["text"]

        # preprocessing sebelum prediksi
        text = preprocess_text(text)

        vec = vectorizer.transform([text])
        pred = model.predict(vec)

        prediction = pred[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=False)