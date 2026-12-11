import sys
import pandas as pd
from sklearn.model_selection import train_test_split

src = sys.argv[1] if len(sys.argv) > 1 else "data/dataset.csv"
df = pd.read_csv(src, encoding="utf-8-sig", skip_blank_lines=True)
df.columns = [str(c).strip().lower() for c in df.columns]
if "text" not in df.columns or "label" not in df.columns:
    sys.exit(f"Line 1 of {src} must be the header 'text,label,source' but it is: {list(df.columns)}")
df = df.dropna(subset=["text", "label"])
df["text"] = df["text"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()
before = len(df)
df = df[df["text"] != ""].drop_duplicates(subset="text")
print(f"Loaded {before} rows, {len(df)} after removing duplicates")
print(df["label"].value_counts(), "\n")

# 70% train, 15% validation, 15% test, keeping the same class balance in each
train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=42)
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(f"data/{name}.csv", index=False)
    print(f"{name}: {len(part)} rows -> data/{name}.csv")
