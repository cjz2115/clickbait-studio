"""Small helpers shared by training, the API, and evaluation."""
import re

STOPWORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been
being it its this that these those you your we our they their he she his her
i me my not no yes do does did done have has had will would can could should
may might must just so than then too very about into out up down over after using use
before here there what which who whom whose why how when where all any each
more most other some such only own same s t
""".split())


def extract_topic(headline: str, max_words: int = 3) -> str:
    """Pick up to `max_words` longest non-stopwords, kept in original order.

    This turns a headline into a short 'topic' string. We use it to build
    training prompts, and to get a topic out of a headline the user gives us.
    """
    words = re.findall(r"[A-Za-z][A-Za-z'-]+", headline)
    cands = [(i, w) for i, w in enumerate(words) if w.lower() not in STOPWORDS]
    if not cands:
        return headline.strip()[:40]
    top = sorted(cands, key=lambda p: len(p[1]), reverse=True)[:max_words]
    top.sort(key=lambda p: p[0])
    return " ".join(w.lower() for _, w in top)


def build_prompt(style: str, topic: str) -> str:
    """Prompt format used in BOTH training and generation. Keep them identical."""
    return f"Style: {style}\nTopic: {topic}\nHeadline:"


def clean_headline(text: str) -> str:
    text = text.split("\n")[0].strip()
    return re.sub(r"\s+", " ", text)
