"""Compare: (A) base distilgpt2, (B) fine-tuned, (C) fine-tuned + critic reranking.
Writes results/eval.md.   python evaluate.py"""
import os, statistics, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from app.critic import Critic
from app.generator import Generator, pick_device
from app.text_utils import build_prompt, clean_headline

TOPICS = ["tennis elbow", "new iphone", "celebrity wedding", "stock market", "climate change",
          "pizza recipe", "football transfer", "election results", "weight loss", "movie trailer",
          "cat videos", "job interview", "electric cars", "space mission", "college students",
          "sleep habits", "airline delays", "social media", "coffee prices", "online dating"]
N = 10  # candidates per topic

critic = Critic.load()
gen = Generator()

# (A) base model, same prompt format, no fine-tuning
dev = pick_device()
btok = AutoTokenizer.from_pretrained("distilgpt2"); btok.pad_token = btok.eos_token
bmodel = AutoModelForCausalLM.from_pretrained("distilgpt2").to(dev).eval()


def base_generate(topic, n):
    enc = btok(build_prompt("clickbait", topic), return_tensors="pt").to(dev)
    with torch.no_grad():
        out = bmodel.generate(**enc, do_sample=True, temperature=0.9, top_p=0.95,
                              max_new_tokens=32, num_return_sequences=n,
                              pad_token_id=btok.eos_token_id)
    texts = btok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [clean_headline(t) for t in texts if len(clean_headline(t)) >= 8]


rows = {"A) Base distilgpt2": [], "B) Fine-tuned (1 sample)": [], "C) Fine-tuned + critic rerank (best of 10)": []}
examples = []
for t in TOPICS:
    a = base_generate(t, N); b = gen.generate(t, "clickbait", N)
    if not a or not b:
        continue
    sa, sb = critic.score_many(a), critic.score_many(b)
    rows["A) Base distilgpt2"].append(statistics.mean(sa))
    rows["B) Fine-tuned (1 sample)"].append(statistics.mean(sb))
    rows["C) Fine-tuned + critic rerank (best of 10)"].append(max(sb))
    best = b[sb.index(max(sb))]
    examples.append((t, a[0], b[0], best, max(sb)))

os.makedirs("results", exist_ok=True)
with open("results/eval.md", "w") as f:
    f.write("# Evaluation: mean clickbait-critic score (higher = more clickbait)\n\n")
    f.write("| Setup | Mean critic score | Topics |\n|---|---|---|\n")
    for k, v in rows.items():
        f.write(f"| {k} | {statistics.mean(v):.3f} | {len(v)} |\n")
    f.write("\n## Example outputs\n\n| Topic | Base | Fine-tuned | Fine-tuned + rerank (score) |\n|---|---|---|---|\n")
    for t, a, b, c, s in examples:
        f.write(f"| {t} | {a} | {b} | {c} ({s:.2f}) |\n")
print(open("results/eval.md").read())
