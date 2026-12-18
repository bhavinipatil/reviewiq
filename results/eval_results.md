# ReviewIQ evaluation (synthetic data with ground truth)

- products: 30, reviews: 4398, embedder: `hash:1024`, seed: 7
- **These numbers test the logic. They are NOT results on real Amazon reviews and must not be quoted as such.** Quality numbers on real reviews come from the real-index evaluations.

## 1. Retrieval modes

| retrieval mode | precision@5 (share of top-5 reviews that really mention the aspect) |
|---|---|
| bm25 | 0.996 |
| dense | 0.983 |
| hybrid | 0.996 |

210 product/aspect questions. NOTE: the offline hashing embedder is lexical, so 'dense' cannot show its real advantage on paraphrases here; rerun with a sentence-transformer.

## 2. Opinion accuracy: counting every mention vs top-5 RAG

| system | verdict accuracy | mean abs error of % praise |
|---|---|---|
| naive top-5 RAG (same classifier) | 70.5% | 0.162 |
| ReviewIQ (counts every mention) | 78.1% | 0.035 |

210 product/aspect pairs. Classifier mention recall: 100.0%. Stance accuracy on detected mentions: 86.6%. (Both systems use the SAME rule-based classifier, so the gap isolates the aggregation design. The synthetic reviews include ~15% phrases the classifier is not built for.)

## 3. Abstention and trend

- Never-mentioned aspects: 270 product/aspect pairs, wrongly answered: **0** (0.0%). The agent says 'not covered' instead of guessing.
- Trend detection on 76 products whose opinion truly drifted: flagged **28** (recall 37%), right direction on **28** of those (precision 100%).
- False trend alarms on 125 products with no real drift: **3** (2%).

## 4. Citation validity

- Citations shown to users that are verbatim review quotes: **686/686** (100.0%).
- Fabricated LLM answers (invented number + citation) caught by the validator and replaced by the grounded draft: **100/100**.

## 5. Semantic cache threshold

| threshold | paraphrases served from cache | wrong answers served (different intent) |
|---|---|---|
| 0.5 | 10.5% | 2.1% |
| 0.6 | 3.3% | 0.2% |
| 0.7 | 0.5% | 0.0% |
| 0.8 | 0.0% | 0.0% |
| 0.9 | 0.0% | 0.0% |
| 0.95 | 0.0% | 0.0% |

210 paraphrase pairs, 420 near-miss pairs. Lowest threshold with <=2% wrong answers: **0.6**.

## 6. Cost, cache and latency on a replayed workload

| configuration | cost / 1k questions (sim $) | saving vs always-large | cache hit rate | hits: exact / semantic | p50 ms | p95 ms | abstain rate |
|---|---|---|---|---|---|---|---|
| always large model, no cache | 1.6614 | 0.0% | 0.0% | 0 / 0 | 0.11 | 0.69 | 0.0% |
| + cost-aware router | 0.3130 | 81.2% | 0.0% | 0 / 0 | 0.12 | 0.91 | 0.0% |
| + semantic cache (router on) | 0.1545 | 90.7% | 59.5% | 962 / 227 | 0.23 | 1.44 | 0.0% |

2000 questions, Zipf-distributed over products, 10% detail questions. With the offline hashing embedder most cache hits are exact repeats of a normalised question; true paraphrase hits need a sentence-transformer. Cost is SIMULATED from token counts and the placeholder prices in config/pricing.json (the small/large price gap drives the router saving); latency is pipeline-only (retrieval + aggregation, no network). Quality is identical across rows here because the offline 'model' returns the grounded draft; measure the real quality change with an LLM judge on real runs.

_Generated in 3.3s._
