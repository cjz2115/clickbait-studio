"""Fine-tune distilgpt2 to write headlines in a given style.

   python train_generator.py --data data/clickbait_data.csv --max-samples 12000 --epochs 2

Training text:  Style: <clickbait|news>\nTopic: <keywords>\nHeadline: <headline><eos>
Loss is computed only on the headline part (prompt tokens are masked).
"""
import argparse, os, random
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from app.text_utils import extract_topic, build_prompt
from app.generator import pick_device

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/clickbait_data.csv")
p.add_argument("--base", default="distilgpt2")
p.add_argument("--out", default="models/generator")
p.add_argument("--max-samples", type=int, default=12000)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--lr", type=float, default=5e-5)
args = p.parse_args()

random.seed(42); torch.manual_seed(42)
df = pd.read_csv(args.data).dropna()
df.columns = [c.strip().lower() for c in df.columns]
if len(df) > args.max_samples:
    df = df.sample(args.max_samples, random_state=42)

tok = AutoTokenizer.from_pretrained(args.base)
tok.pad_token = tok.eos_token
device = pick_device()
print("Device:", device, "| samples:", len(df))
model = AutoModelForCausalLM.from_pretrained(args.base).to(device)

examples = []
for h, c in zip(df.headline, df.clickbait):
    h = str(h).strip()
    prompt = build_prompt("clickbait" if int(c) == 1 else "news", extract_topic(h))
    p_ids = tok(prompt)["input_ids"]
    f_ids = tok(prompt + " " + h)["input_ids"][:64] + [tok.eos_token_id]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    examples.append((f_ids, labels))


def collate(batch):
    m = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), m), tok.eos_token_id)
    lab = torch.full((len(batch), m), -100)
    att = torch.zeros((len(batch), m), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, att, lab


loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
total = len(loader) * args.epochs
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))

model.train()
step = 0
for epoch in range(args.epochs):
    for ids, att, lab in loader:
        ids, att, lab = ids.to(device), att.to(device), lab.to(device)
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        if step % 50 == 0:
            print(f"epoch {epoch+1} step {step}/{total} loss {loss.item():.3f}")

os.makedirs(args.out, exist_ok=True)
model.save_pretrained(args.out)
tok.save_pretrained(args.out)
print("Saved generator to", args.out)
