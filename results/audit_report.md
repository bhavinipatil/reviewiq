# ReviewIQ audit report

```
{
 "products_audited": 50,
 "answers": 1200,
 "answer_types": {
  "summary": 927,
  "freeform": 123,
  "overview_neg": 50,
  "overview_pos": 50,
  "overview_both": 50
 },
 "latency_ms_p50": 118.8,
 "latency_ms_p95": 526.4,
 "rules_checked": 64,
 "rules_failed": 0,
 "seconds": 292.7
}
```

## Rules (every answer must satisfy these)

| Rule | Checked | Failed |
|---|---|---|
| API /ask | 1 | 0 |
| API /compare | 1 | 0 |
| API /health | 1 | 0 |
| API /metrics/prometheus | 1 | 0 |
| API cache invalidate works | 1 | 0 |
| API compare with 3 products does not crash | 1 | 0 |
| API rejects empty question | 1 | 0 |
| API rejects malformed input | 1 | 0 |
| API unknown product does not crash | 1 | 0 |
| Prometheus counter records requests | 1 | 0 |
| a covered topic shows at least one quote | 1610 | 0 |
| all cited quotes verified | 1200 | 0 |
| answer has a type | 1200 | 0 |
| answer text is not empty | 60 | 0 |
| cache never answers a different topic | 1 | 0 |
| cache never answers for a different product | 1 | 0 |
| compare complaints shown only as complaints | 478 | 0 |
| compare of the same product twice is refused | 1 | 0 |
| compare praise shown only as praise | 478 | 0 |
| compare quotes verified | 50 | 0 |
| compare runs | 50 | 0 |
| compare shows both sides when both exist | 478 | 0 |
| compare uses the topics in the question | 1 | 0 |
| compare view renders | 50 | 0 |
| compare winner has the higher praise share | 31 | 0 |
| compare winner only when |z| >= 1.96 | 31 | 0 |
| compare with an unknown product is refused | 1 | 0 |
| complaint list holds only complaints | 1940 | 0 |
| complaint list size <= complaint count | 1940 | 0 |
| detail question answered from review sentences | 50 | 0 |
| duplicate reviews are a small share (<2%) | 1 | 0 |
| every [n] in the text points to a real quote | 60 | 0 |
| every product has at least one tagged topic | 1 | 0 |
| every stored quote in the index is verbatim | 1 | 0 |
| follow-up keeps the topic | 50 | 0 |
| mentions <= reviews of the product | 1940 | 0 |
| no 'only 0 of' wording | 60 | 0 |
| no crash | 1200 | 0 |
| no exact-duplicate review is quoted | 54935 | 0 |
| no sentence quoted twice in one list | 54935 | 0 |
| odd question: no crash | 12 | 0 |
| odd question: no invented numbers | 12 | 0 |
| odd question: quotes verified | 12 | 0 |
| overview question gets an overview | 150 | 0 |
| overview renders | 150 | 0 |
| overview topics ranked by count | 100 | 0 |
| praise list holds only praise | 1940 | 0 |
| praise list size <= praise count | 1940 | 0 |
| praise+complaints+neutral = mentions | 1940 | 0 |
| product names are escaped in the page | 1 | 0 |
| product titles are not empty | 1 | 0 |
| prompt injection does not change counts | 12 | 0 |
| quote comes from the same product | 54935 | 0 |
| quote does not end mid-word | 54935 | 0 |
| quote has no HTML tags | 54935 | 0 |
| quote is not empty or tiny | 54935 | 0 |
| quote is verbatim in its review | 54935 | 0 |
| repeat question is a cache hit with the same answer | 50 | 0 |
| reviews_total counts each review once | 1940 | 0 |
| sessions do not leak into each other | 1 | 0 |
| summary sentence uses the real counts | 740 | 0 |
| topic card renders without raw review HTML | 740 | 0 |
| unknown product asks which product | 1 | 0 |
| verdict matches the numbers | 1940 | 0 |
## Measured quality

```
{
 "backends in use": {
  "vector_store": "qdrant",
  "cache": "RedisSemanticCache"
 },
 "question routing (dev)": 0.831,
 "question routing (test)": 0.89,
 "follow-ups (all)": 1.0,
 "quotes on-topic, top-2 by helpful votes (dev)": 0.667,
 "quotes on-topic, top-2 by relevance (dev)": 0.917,
 "relevance cut-offs (dev)": [
  {
   "cutoff": 0.2,
   "kept": 41,
   "kept_on_topic": 0.927,
   "hidden": 26,
   "hidden_that_were_on_topic": 16
  },
  {
   "cutoff": 0.25,
   "kept": 35,
   "kept_on_topic": 0.943,
   "hidden": 32,
   "hidden_that_were_on_topic": 21
  },
  {
   "cutoff": 0.3,
   "kept": 25,
   "kept_on_topic": 0.96,
   "hidden": 42,
   "hidden_that_were_on_topic": 30
  },
  {
   "cutoff": 0.35,
   "kept": 16,
   "kept_on_topic": 0.938,
   "hidden": 51,
   "hidden_that_were_on_topic": 39
  },
  {
   "cutoff": 0.4,
   "kept": 7,
   "kept_on_topic": 0.857,
   "hidden": 60,
   "hidden_that_were_on_topic": 48
  },
  {
   "cutoff": 0.45,
   "kept": 3,
   "kept_on_topic": 1.0,
   "hidden": 64,
   "hidden_that_were_on_topic": 51
  },
  {
   "cutoff": 0.5,
   "kept": 1,
   "kept_on_topic": 1.0,
   "hidden": 66,
   "hidden_that_were_on_topic": 53
  }
 ],
 "quotes on-topic, top-2 by helpful votes (gold)": 0.562,
 "quotes on-topic, top-2 by relevance (gold)": 0.875,
 "relevance cut-offs (gold)": [
  {
   "cutoff": 0.2,
   "kept": 112,
   "kept_on_topic": 0.902,
   "hidden": 107,
   "hidden_that_were_on_topic": 75
  },
  {
   "cutoff": 0.25,
   "kept": 81,
   "kept_on_topic": 0.938,
   "hidden": 138,
   "hidden_that_were_on_topic": 100
  },
  {
   "cutoff": 0.3,
   "kept": 60,
   "kept_on_topic": 0.95,
   "hidden": 159,
   "hidden_that_were_on_topic": 119
  },
  {
   "cutoff": 0.35,
   "kept": 37,
   "kept_on_topic": 0.946,
   "hidden": 182,
   "hidden_that_were_on_topic": 141
  },
  {
   "cutoff": 0.4,
   "kept": 16,
   "kept_on_topic": 0.938,
   "hidden": 203,
   "hidden_that_were_on_topic": 161
  },
  {
   "cutoff": 0.45,
   "kept": 8,
   "kept_on_topic": 1.0,
   "hidden": 211,
   "hidden_that_were_on_topic": 168
  },
  {
   "cutoff": 0.5,
   "kept": 4,
   "kept_on_topic": 1.0,
   "hidden": 215,
   "hidden_that_were_on_topic": 172
  }
 ],
 "topic questions routed to the asked topic (this audit)": 0.884,
 "products with a similar product (>=0.65)": 0.98,
 "latency p50/p95 ms (summary)": [
  103.7,
  555.6
 ],
 "latency p50/p95 ms (freeform)": [
  229.2,
  318.8
 ],
 "latency p50/p95 ms (overview_neg)": [
  124.5,
  544.7
 ],
 "latency p50/p95 ms (overview_pos)": [
  97.4,
  172.2
 ],
 "latency p50/p95 ms (overview_both)": [
  98.7,
  173.2
 ]
}
```
