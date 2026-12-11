"""Step 3: fine-tune DistilBERT. Run this in Google Colab with a GPU
(Runtime > Change runtime type > T4 GPU). Upload the data/ folder first.
In a Colab cell:
    !pip install -q transformers datasets accelerate scikit-learn
    !python train_distilbert.py
Saves the model to models/distilbert-webtasks/ . Zip and download it afterwards:
    !zip -r distilbert-webtasks.zip models/distilbert-webtasks
"""
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

BASE = "distilbert-base-uncased"
OUT = "models/distilbert-webtasks"

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/val.csv")
test_df = pd.read_csv("data/test.csv")

labels = sorted(train_df["label"].unique())
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}

tok = AutoTokenizer.from_pretrained(BASE)

def to_ds(df):
    ds = Dataset.from_pandas(df.assign(label=df["label"].map(label2id))[["text", "label"]])
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=64), batched=True)

train_ds, val_ds, test_ds = to_ds(train_df), to_ds(val_df), to_ds(test_df)

model = AutoModelForSequenceClassification.from_pretrained(
    BASE, num_labels=len(labels), id2label=id2label, label2id=label2id)

def metrics(p):
    preds = np.argmax(p.predictions, axis=-1)
    return {"accuracy": accuracy_score(p.label_ids, preds),
            "macro_f1": f1_score(p.label_ids, preds, average="macro")}

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=4,
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    save_total_limit=1,
    logging_steps=10,
    report_to="none",
    seed=42,
)

trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()

# Final score on the held-out TEST set (never used during training)
out = trainer.predict(test_ds)
preds = np.argmax(out.predictions, axis=-1)
print("TEST accuracy:", round(accuracy_score(out.label_ids, preds), 3))
print("TEST macro F1:", round(f1_score(out.label_ids, preds, average="macro"), 3))
print(classification_report(out.label_ids, preds, target_names=labels, digits=3, zero_division=0))
print("Confusion matrix (rows = true, columns = predicted):", labels)
print(confusion_matrix(out.label_ids, preds))

trainer.save_model(OUT)
tok.save_pretrained(OUT)
print("Saved", OUT)
