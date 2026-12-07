"""Critic-guided rewriting (no outside LLM needed).

Take the topic of the user's headline, generate many candidates in the target
style, score them all with the critic, and return the one closest to the target score.
"""
from app.text_utils import extract_topic


def rewrite(headline, target, critic, generator, n=15):
    start_score = critic.score(headline)
    style = "clickbait" if target > 0.5 else "news"
    cands = generator.generate(extract_topic(headline), style=style, n=n)
    if not cands:
        return {"final_headline": headline, "final_score": start_score, "target": target,
                "candidates": [], "note": "Generator produced nothing; returning original."}
    scores = critic.score_many(cands)
    ranked = sorted(zip(cands, scores), key=lambda p: abs(p[1] - target))
    return {"original_headline": headline, "original_score": start_score,
            "target": target,
            "final_headline": ranked[0][0], "final_score": ranked[0][1],
            "candidates": [{"headline": h, "clickbait_score": s} for h, s in ranked[:5]]}
