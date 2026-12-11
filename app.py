"""Step 5: the demo web page.
Usage:  python app.py   then open the http://127.0.0.1:7860 link it prints.
Uses the DistilBERT model in models/distilbert-webtasks if present,
otherwise falls back to the baseline in models/baseline.joblib.
"""
import os
import gradio as gr
import joblib
import pandas as pd
from planner import build_plan, split_request

MODEL_DIR = "models/distilbert-webtasks"

if os.path.isdir(MODEL_DIR):
    from transformers import pipeline
    clf = pipeline("text-classification", model=MODEL_DIR, tokenizer=MODEL_DIR)
    MODEL_NAME = "Fine-tuned DistilBERT"
    def classify(sentences):
        return [(r["label"], r["score"]) for r in clf(sentences)]
else:
    base = joblib.load("models/baseline.joblib")
    MODEL_NAME = "TF-IDF + Logistic Regression (baseline)"
    def classify(sentences):
        probs = base.predict_proba(sentences)
        return [(base.classes_[p.argmax()], float(p.max())) for p in probs]


def run(request):
    sentences = split_request(request)
    if not sentences:
        return pd.DataFrame(), "Type a website requirement first."
    preds = classify(sentences)
    items = [(s, l, c) for s, (l, c) in zip(sentences, preds)]
    table = pd.DataFrame([{"Task sentence": s, "Category": l, "Confidence": round(c, 2)}
                          for s, l, c in items])
    return table, build_plan(items)


EXAMPLE = ("Users should sign up and log in with email. "
           "Store each user's orders in a database. "
           "Provide an endpoint that returns a user's order history. "
           "Show the order history on a profile page that works on mobile.")

with gr.Blocks(title="Website Planning Agent") as demo:
    gr.Markdown(f"# AI Website Planning Agent\nModel in use: **{MODEL_NAME}**")
    inp = gr.Textbox(label="Describe the website or feature", lines=5, value=EXAMPLE)
    btn = gr.Button("Classify and plan", variant="primary")
    table = gr.Dataframe(label="How the model classified each task")
    plan = gr.Markdown()
    btn.click(run, inputs=inp, outputs=[table, plan])

if __name__ == "__main__":
    demo.launch()
