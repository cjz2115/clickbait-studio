"""FastAPI server: /score, /generate, /rewrite."""
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.critic import Critic, CRITIC_PATH
from app.generator import Generator, GENERATOR_PATH
from app.rewrite import rewrite as run_rewrite

app = FastAPI(title="Clickbait Headline Studio",
              description="A clickbait critic + a fine-tuned headline generator.")

_state = {"critic": None, "generator": None}


def get_critic():
    if _state["critic"] is None:
        if not os.path.exists(CRITIC_PATH):
            raise HTTPException(503, f"Critic not found at {CRITIC_PATH}. Run train_critic.py first.")
        _state["critic"] = Critic.load()
    return _state["critic"]


def get_generator():
    if _state["generator"] is None:
        if not os.path.isdir(GENERATOR_PATH):
            raise HTTPException(503, f"Generator not found at {GENERATOR_PATH}. Run train_generator.py first.")
        _state["generator"] = Generator()
    return _state["generator"]


class ScoreIn(BaseModel):
    headline: str = Field(..., min_length=1, examples=["You won't believe what happened next"])


class GenerateIn(BaseModel):
    topic: str = Field(..., min_length=1, examples=["tennis elbow"])
    style: str = Field("clickbait", pattern="^(clickbait|news)$")
    n_candidates: int = Field(10, ge=1, le=30)
    top_k: int = Field(3, ge=1, le=10)


class RewriteIn(BaseModel):
    headline: str = Field(..., min_length=1)
    target_score: float = Field(0.9, ge=0.0, le=1.0)


@app.get("/")
def root():
    return {"app": "Clickbait Headline Studio", "docs": "/docs",
            "endpoints": ["/health", "/score", "/generate", "/rewrite"]}


@app.get("/health")
def health():
    return {"status": "ok",
            "critic_present": os.path.exists(CRITIC_PATH),
            "generator_present": os.path.isdir(GENERATOR_PATH)}


@app.post("/score")
def score(body: ScoreIn):
    s = get_critic().score(body.headline)
    return {"headline": body.headline, "clickbait_score": s,
            "clickbait_percent": round(s * 100, 1)}


@app.post("/generate")
def generate(body: GenerateIn):
    critic = get_critic()
    gen = get_generator()
    cands = gen.generate(body.topic, style=body.style, n=body.n_candidates)
    if not cands:
        raise HTTPException(500, "Generator produced no usable headlines. Try again.")
    scores = critic.score_many(cands)
    ranked = sorted(zip(cands, scores), key=lambda p: p[1], reverse=(body.style == "clickbait"))
    return {"topic": body.topic, "style": body.style,
            "headlines": [{"headline": h, "clickbait_score": s} for h, s in ranked[:body.top_k]],
            "n_generated": len(cands)}


@app.post("/rewrite")
def rewrite(body: RewriteIn):
    critic = get_critic()
    return run_rewrite(body.headline, body.target_score, critic, get_generator())
