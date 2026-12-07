"""Train the clickbait critic.   python train_critic.py --data data/clickbait_data.csv"""
import argparse, os, joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from app.critic import load_nlp, embed

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/clickbait_data.csv")
p.add_argument("--out", default="models/critic.joblib")
args = p.parse_args()

df = pd.read_csv(args.data).dropna()
df.columns = [c.strip().lower() for c in df.columns]
df = df[["headline", "clickbait"]].astype({"clickbait": int})
print(f"Loaded {len(df)} headlines. Clickbait share: {df.clickbait.mean():.2f}")

X_tr, X_te, y_tr, y_te = train_test_split(
    df.headline.tolist(), df.clickbait.values, test_size=0.2,
    random_state=42, stratify=df.clickbait.values)

nlp = load_nlp()
E_tr = embed(nlp, X_tr)
E_te = embed(nlp, X_te)

clf = LogisticRegression(max_iter=2000, C=2.0).fit(E_tr, y_tr)
pred = clf.predict(E_te)
acc, f1 = accuracy_score(y_te, pred), f1_score(y_te, pred)
print(f"Test accuracy: {acc:.4f}  F1: {f1:.4f}")

os.makedirs(os.path.dirname(args.out), exist_ok=True)
joblib.dump(clf, args.out)
with open("results/critic_metrics.txt", "w") as f:
    f.write(f"accuracy={acc:.4f}\nf1={f1:.4f}\nn_test={len(y_te)}\n")
print("Saved", args.out)
