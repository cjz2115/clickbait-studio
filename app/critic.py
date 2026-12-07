"""The critic: scores a headline from 0.0 (normal news) to 1.0 (clickbait).

spaCy word vectors (en_core_web_md) -> one vector per headline -> logistic regression.
"""
import os
import joblib
import numpy as np

SPACY_MODEL = "en_core_web_md"
CRITIC_PATH = os.environ.get("CRITIC_PATH", "models/critic.joblib")


def load_nlp():
    import spacy
    # We only need the word vectors, so turn off the other pipeline parts (faster).
    return spacy.load(SPACY_MODEL, disable=["parser", "ner", "lemmatizer"])


def embed(nlp, headlines):
    """Average word vector of each headline (spaCy does the averaging)."""
    return np.vstack([doc.vector for doc in nlp.pipe(list(headlines), batch_size=256)])


class Critic:
    def __init__(self, clf, nlp=None):
        self.clf = clf
        self.nlp = nlp or load_nlp()

    @classmethod
    def load(cls, path: str = CRITIC_PATH):
        return cls(joblib.load(path))

    def score_many(self, headlines):
        return [float(p) for p in self.clf.predict_proba(embed(self.nlp, headlines))[:, 1]]

    def score(self, headline: str) -> float:
        return self.score_many([headline])[0]
