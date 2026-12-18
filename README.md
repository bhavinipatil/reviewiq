# ReviewIQ – AI Shopping Assistant for Review-Based Product Decisions

**Answers product questions from customer reviews, with counted evidence and verified quotes.**

ReviewIQ reads every review that mentions a topic (price, durability, installation, noise and more), counts the praise and complaints, and answers with quotes that are checked word for word against the original reviews. It can also compare products and recommend one based on what the shopper cares about.

Built on the Amazon Reviews 2023 dataset (Appliances): **137,074 reviews across 1,908 products**.

```
Q: Is it worth the price?
Price and value: mixed. 84 reviewers praise it and 72 complain, out of 178 who mention it.
Weighted by helpful votes, recency and verified purchases, 60% of opinions are positive.
   "The water tastes good and saves time and money vs. getting plastic water bottles all the time." [1]
   Other side: "These are terribly expensive." [2]
```

## Features

- **Ask**: answers any question about a product, citing real review quotes that are verified against the source.
- **Pros and cons by aspect**: for each of 16 aspects, the number of reviews that praise it, complain about it, or just mention it, with every one of those reviews readable in its own tab (paged and sortable).
- **Compare**: side-by-side comparison of products on the aspects the user picks. A product is called better only when a significance test supports it.
- **Help me decide**: an agent that takes the shopper's needs ("quiet and easy to install, price matters most"), ranks similar products, and checks every claim in its answer before showing it.
- **No guessing**: when reviews don't cover a question, it says so instead of making up an answer.

## Results

### Aspect and sentiment tagger

A DeBERTa-v3-base model fine-tuned on 14k review sentences labelled by a local Qwen2.5-7B-Instruct model. Both were scored on the same held-out set of 300 sentences that was never used for training or tuning. Joint F1 means the aspect and the sentiment must both be correct.

| Model | Joint F1 (95% CI) | Aspect F1 |
|---|---|---|
| Word-list baseline | 48.5% (42.8–54.3) | 69.1% |
| DistilBERT | 62.6% (57.4–67.3) | 74.6% |
| Qwen2.5-7B-Instruct (teacher, 3 votes) | 73.3% (69.1–78.2) | 81.2% |
| **DeBERTa-v3-base (used)** | **73.2% (68.1–77.7)** | 78.6% |

The fine-tuned model matches its teacher's accuracy while running locally with no API cost. It tagged all 137k reviews in 89 minutes on a CPU. Full reports: [`results/tagger_vs_llm.md`](results/tagger_vs_llm.md) (teacher vs final model), [`results/tagger_comparison.md`](results/tagger_comparison.md) (baseline and DistilBERT), [`results/tagger_comparison4.md`](results/tagger_comparison4.md) (final model).

### Recommendation agent

The agent ranks product pairs using half of their reviews, then gets checked against the held-out half. Only pairs that the held-out reviews clearly separate are counted.

| Method | Random 50/50 split | Time split (older 70% → newer 30%) |
|---|---|---|
| **ReviewIQ agent** | **79%** (185/233) | **64%** (77/120) |
| Highest star rating | 70% | 60% |
| Most reviews | 63% | 52% |

Full report: [`results/decide_eval.md`](results/decide_eval.md).

### System

- **Latency**: median 0.12 s, 95th percentile 0.53 s per answer on a laptop CPU in Docker (1,200 uncached answers, no LLM call).
- **Audit**: 1,200 answers across 50 products checked against 64 rules (quotes verbatim and from the right product, counts add up, no invented numbers, cache and session isolation, odd inputs). 0 failures. Report: [`results/audit_report.md`](results/audit_report.md).
- **Tests**: 180+ automated tests, run in CI on every push.

## How it works

```
            ┌──────── index time (offline) ───────────────────────────────────────┐
 reviews ──►│ sentence split ─► DeBERTa tagger (16 aspects × sentiment) ─► index   │
            │ sentence embeddings ─► Qdrant            keyword index (BM25)       │
            └─────────────────────────────────────────────────────────────────────┘
question ─► product ─► aspects ─► answer type
               summary   : count every tagged mention, verdict, quotes
               overview  : rank all aspects by praise or complaints
               freeform  : hybrid search (BM25 + embeddings, reciprocal rank fusion)
               compare   : per-aspect comparison with a two-proportion z-test
         ─► Redis cache ─► verify quotes ─► answer + trace
```

The heavy work (tagging every review) is done once, offline. Answering a question only needs retrieval, counting the stored labels and verifying quotes, which keeps answers fast on a CPU.

**Help me decide** works in steps: read the needs → pick similar candidate products → gather evidence (opinion counts, comparisons, quotes) → rank (Bayesian average of the praise share, weighted by importance) → write the answer from numbered facts → self-check. The self-check is code, not another model: every sentence must cite facts, every number must match the cited facts, quotes must be word for word from that product's reviews, and the recommendation must be the top-ranked product.

## Tech stack

Python · PyTorch · Hugging Face Transformers (DeBERTa-v3) · sentence-transformers · Qdrant · Redis · FastAPI · Streamlit · Docker Compose · Prometheus and Grafana · GitHub Actions

## Quick start

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Full stack (API, UI, Qdrant, Redis, monitoring). Place a built index at `index/index.pkl`; without it the API serves demo data.

```bash
docker compose up --build
```

UI at `localhost:8501` · API docs at `localhost:8000/docs` · Grafana at `localhost:3000`

### API

```
POST /ask      {"question": "Is it easy to install?", "asin": "B000AST3AK"}
POST /compare  {"asins": ["A", "B"], "question": "which is easier to install?"}
POST /decide   {"needs": "quiet and easy to install", "asin": "B000AST3AK"}
GET  /health   GET /metrics
```

### Build the index from the dataset

```bash
python -m reviewqa download --category Appliances --out data --max-reviews 300000
python -m reviewqa build --reviews data/Appliances_reviews.jsonl --meta data/Appliances_meta.jsonl \
    --embedder st --tagger hf:models/tagger_base --device cuda --out index/index.pkl
```

### Train the tagger

1. Sample a held-out test set (300 sentences) and a dev set (100 sentences) for tuning.
2. Sample 14k training sentences from other reviews and label them with Qwen2.5-7B-Instruct (`python -m reviewqa label ...`).
3. Fine-tune: `python -m reviewqa finetune --labels ... --base microsoft/deberta-v3-base --out models/tagger_base`
4. Tune the confidence threshold on the dev set, then score once on the test set: `python -m reviewqa compare ...`

## Project structure

```
reviewqa/
  tagger.py, aspect_model.py, finetune.py   aspect and sentiment tagging
  labeling.py                                LLM labelling for training data
  retrieval.py                               BM25, Qdrant, reciprocal rank fusion
  aggregate.py, compare.py                   counting, verdicts, comparisons
  decide.py                                  Help me decide agent and self-check
  agent.py, router.py, answer.py             question answering pipeline
  cache.py, session.py                       Redis cache and sessions
  api.py, monitoring.py                      FastAPI service and metrics
streamlit_app.py                             web UI
tests/                                       automated tests
results/                                     evaluation reports
deploy/                                      Prometheus, Grafana, smoke test
```

## Limitations

- Aspects are a fixed list of 16; questions outside them fall back to free-form search.
- The tagger learns from LLM labels, so it can inherit some of their mistakes.
- Each product keeps up to 400 reviews in the index.

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UC San Diego), Appliances category. The dataset is not included in this repository.
