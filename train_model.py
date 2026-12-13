"""Melatih pipeline TF-IDF + Logistic Regression dan menyimpannya (.joblib).

Jalankan: python train_model.py
"""
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/dataset_ulasan.csv")
X_tr, X_te, y_tr, y_te = train_test_split(
    df["ulasan"], df["sentimen"], test_size=0.2, random_state=42, stratify=df["sentimen"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ("clf", LogisticRegression(C=4.0, max_iter=1000)),
])
model.fit(X_tr, y_tr)

pred = model.predict(X_te)
kelas = list(model.classes_)
print(classification_report(y_te, pred))
cm = confusion_matrix(y_te, pred, labels=kelas)
metrik = {
    "akurasi": round(float(accuracy_score(y_te, pred)), 4),
    "f1_macro": round(float(f1_score(y_te, pred, average="macro")), 4),
    "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    "kelas": kelas,
    "confusion": cm.tolist(),
    "n_fitur": int(len(model.named_steps["tfidf"].vocabulary_)),
}
joblib.dump(model, "model/model_sentimen.joblib", compress=3)
with open("model/metrik.json", "w", encoding="utf-8") as f:
    json.dump(metrik, f, indent=2)
print("Tersimpan.", metrik["akurasi"], metrik["f1_macro"], metrik["n_fitur"])
