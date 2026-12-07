# Clickbait Headline Studio

A generative AI app that **scores**, **generates**, and **rewrites** headlines.

- **Critic**: spaCy word vectors (`en_core_web_md`) + logistic regression trained on the Kaggle clickbait dataset (score 0-1).
- **Generator**: `distilgpt2` fine-tuned on the same headlines with style/topic control prompts.
- **Critic-guided generation**: sample N headlines, score each with the critic, return the best (GAN-style critic, via best-of-N reranking).
- **Rewrite**: takes the topic of a headline, generates candidates in the target style, and returns the one whose critic score is closest to the target.

## Setup (Terminal)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

## 1. Get the data
Download `clickbait_data.csv` from https://www.kaggle.com/datasets/amananandrai/clickbait-dataset
and put it at `data/clickbait_data.csv` (columns: `headline`, `clickbait`).

## 2. Train (models are saved to `models/`)
```bash
python train_critic.py --data data/clickbait_data.csv
python train_generator.py --data data/clickbait_data.csv --max-samples 12000 --epochs 2
python evaluate.py          # writes results/eval.md
```
Short on time? Use `--max-samples 5000 --epochs 1` for the generator.

## 3. Run the API locally
```bash
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000/docs

## 4. Run in Docker (train first, so `models/` is filled)
```bash
docker build -t clickbait-studio .
docker run -p 8000:8000 clickbait-studio
```

## Example calls
```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" \
  -d '{"headline": "You will not believe what this cat did next"}'

curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"topic": "tennis elbow", "style": "clickbait", "n_candidates": 15, "top_k": 3}'

curl -X POST localhost:8000/rewrite -H "Content-Type: application/json" \
  -d '{"headline": "City council approves new budget", "target_score": 0.9}'
```

## Tests
```bash
pip install pytest httpx && pytest -q
```

## Note for graders
Model files are stored with Git LFS. Run `git lfs install` before cloning (or `git lfs pull` after cloning), then follow the Docker steps above.
