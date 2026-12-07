"""Tests with fake models so they run without downloading anything.  pytest -q"""
from fastapi.testclient import TestClient
import app.main as m
from app.text_utils import extract_topic, build_prompt


class FakeCritic:
    def score(self, h): return 0.9 if "won't believe" in h.lower() else 0.1
    def score_many(self, hs): return [self.score(h) for h in hs]


class FakeGen:
    def generate(self, topic, style="clickbait", n=10, **kw):
        return [f"You won't believe this {topic} trick", f"{topic.title()} report released"]


def setup_module():
    m._state["critic"], m._state["generator"] = FakeCritic(), FakeGen()


def test_topic():
    assert extract_topic("Fix your tennis elbow using this one weird trick") == "tennis elbow weird"
    assert build_prompt("news", "x").endswith("Headline:")


def test_score():
    r = TestClient(m.app).post("/score", json={"headline": "You won't believe it"})
    assert r.status_code == 200 and r.json()["clickbait_score"] == 0.9


def test_generate_ranked():
    r = TestClient(m.app).post("/generate", json={"topic": "cats", "style": "clickbait", "top_k": 2})
    hs = r.json()["headlines"]
    assert hs[0]["clickbait_score"] >= hs[1]["clickbait_score"]


def test_rewrite():
    r = TestClient(m.app).post("/rewrite", json={"headline": "Stocks fall", "target_score": 0.9})
    assert r.status_code == 200 and r.json()["final_score"] == 0.9


def test_bad_input():
    assert TestClient(m.app).post("/generate", json={"topic": "x", "style": "bad"}).status_code == 422
