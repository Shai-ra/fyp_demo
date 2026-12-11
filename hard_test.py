"""Step 9: compare both models on a HARD test set (sentences without obvious keywords).
Usage:  python hard_test.py            (uses data/hard_test.csv)
These sentences are never used for training. Do not add them to dataset.csv.
"""
import os
import sys
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

path = sys.argv[1] if len(sys.argv) > 1 else "data/hard_test.csv"
df = pd.read_csv(path, encoding="utf-8-sig")
texts, gold = df["text"].tolist(), df["label"].tolist()
results = {}

base = joblib.load("models/baseline.joblib")
results["TF-IDF + LogReg"] = list(base.predict(texts))

if os.path.isdir("models/distilbert-webtasks"):
    from transformers import pipeline
    clf = pipeline("text-classification", model="models/distilbert-webtasks")
    results["DistilBERT"] = [r["label"] for r in clf(texts)]
else:
    print("(DistilBERT folder not found, showing baseline only)\n")

print(f"Hard test set: {len(df)} sentences\n")
print(f"{'Model':<18}{'Accuracy':>10}{'Macro F1':>10}")
for name, pred in results.items():
    print(f"{name:<18}{accuracy_score(gold, pred):>10.3f}{f1_score(gold, pred, average='macro'):>10.3f}")

print("\nSentences where at least one model was wrong:")
for i, t in enumerate(texts):
    preds = {n: p[i] for n, p in results.items()}
    if any(p != gold[i] for p in preds.values()):
        shown = "  ".join(f"{n}={p}" for n, p in preds.items())
        print(f"- [{gold[i]}] {t}\n    {shown}")
