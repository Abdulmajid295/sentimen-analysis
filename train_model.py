import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import os

# 🔥 Preprocessing function
def preprocess_text(text):
    text = str(text).lower()  # lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # hapus selain huruf
    tokens = text.split()  # tokenization
    return " ".join(tokens)

# Load dataset
data = pd.read_csv("dataset.csv")

# Bersihkan nama kolom
data.columns = data.columns.str.strip()

# Terapkan preprocessing
data["text"] = data["text"].apply(preprocess_text)

X = data["text"]
y = data["label"]

# Vectorization
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# Model
model = MultinomialNB()
model.fit(X_vec, y)

# Buat folder model jika belum ada
os.makedirs("model", exist_ok=True)

# Simpan model & vectorizer
joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("Model berhasil disimpan!")