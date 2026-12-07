# Final report outline (fill in with your numbers from results/)

1. **Introduction**: why clickbait matters; what the app does (score / generate / rewrite).
2. **Data**: Kaggle clickbait dataset (size, 50/50 balance, example headlines), train/test split.
3. **Methods**
   - Critic: spaCy word vectors (average per headline) + logistic regression. Accuracy/F1 from `results/critic_metrics.txt`.
   - Generator: distilgpt2 fine-tuned with `Style / Topic / Headline` prompts, loss on headline only.
   - Critic-guided selection (best-of-N) and why not a true GAN (text sampling is not differentiable).
   - Rewrite: generate candidates for the headline's topic, keep the one closest to the target score.
4. **System**: FastAPI endpoints, Docker deployment (diagram: user -> API -> critic + generator).
5. **Results**: table from `results/eval.md` (base vs fine-tuned vs fine-tuned + rerank), example outputs.
6. **Limitations and ethics**: critic bias to dataset style, small model fluency, misuse for misleading headlines.
7. **Future work**: DPO/PPO with the critic as reward, bigger model, topic-conditioned on article text.
