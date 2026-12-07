"""The generator: a fine-tuned small GPT-2 that writes headlines in a chosen style.
The critic then reranks the candidates (best-of-N)."""
import os
from app.text_utils import build_prompt, clean_headline

GENERATOR_PATH = os.environ.get("GENERATOR_PATH", "models/generator")


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if False:
        return "mps"
    return "cpu"


class Generator:
    def __init__(self, path: str = GENERATOR_PATH):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = pick_device()
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path).to(self.device)
        self.model.eval()

    def generate(self, topic: str, style: str = "clickbait", n: int = 10,
                 temperature: float = 0.9, top_p: float = 0.95):
        import torch
        prompt = build_prompt(style, topic)
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc, do_sample=True, temperature=temperature, top_p=top_p,
                max_new_tokens=32, num_return_sequences=n,
                pad_token_id=self.tok.eos_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        texts = self.tok.batch_decode(new_tokens, skip_special_tokens=True)
        seen, results = set(), []
        for t in texts:
            h = clean_headline(t)
            if len(h) >= 8 and h.lower() not in seen:
                seen.add(h.lower())
                results.append(h)
        return results
