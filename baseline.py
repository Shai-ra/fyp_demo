"""Step 2: TF-IDF + Logistic Regression baseline.
Usage:  python baseline.py
Prints accuracy, macro F1 and a confusion matrix on the TEST set,
and saves the model to models/baseline.joblib
"""
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)
model.fit(train["text"], train["label"])
pred = model.predict(test["text"])

labels = sorted(train["label"].unique())
print("Accuracy:", round(accuracy_score(test["label"], pred), 3))
print("Macro F1:", round(f1_score(test["label"], pred, average="macro"), 3))
print(classification_report(test["label"], pred, digits=3, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted):", labels)
print(confusion_matrix(test["label"], pred, labels=labels))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/baseline.joblib")
print("Saved models/baseline.joblib")
