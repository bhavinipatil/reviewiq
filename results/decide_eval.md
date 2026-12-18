# 'Help me decide' agent: evaluation

> Run on the real index (1,908 products, 137,074 reviews), template writer (no LLM key).
> Made in a shell without the sentence-embedding model, so quotes in section 5 are ordered by helpful votes;
> in the app (Docker) they are ordered by relevance. No number in sections 1-3 depends on quote order.

1202 scenarios (609 dev / 593 test), 2.9 candidates each, same product type (metadata). Runtime 11s.

## 1. Understanding the needs (topic words, no LLM)

| split | topics exactly right | main need right | n |
|---|---|---|---|
| dev | 100.0% [99-100] | 100.0% [99-100] | 609 |
| test | 100.0% [99-100] | 100.0% [99-100] | 593 |

Note: these sentences are built from the topic words, so this is an upper bound for plain phrasing; paraphrases ("barely makes a sound") are what the optional LLM step is for.

## 2. Self-check: planted mistakes

Correct answers wrongly flagged: **0 / 1202** (needs given), **0 / 1202** (needs read from the shopper's sentence)

Note: the planted mistakes were designed alongside the checker, so 100% here shows the rules work as intended; the real-world test of the self-check is part 4 (real LLM drafts).

| planted mistake | caught | flagged as |
|---|---|---|
| a number changed | 1202 / 1202 (100.0% [100-100]) | number(s) not in the cited facts (1187); number 87 is not the praise share in the cited facts (4) |
| two products' numbers swapped inside one sentence | 1202 / 1202 (100.0% [100-100]) | names a product the cited facts are not about (2404) |
| a quote nobody wrote | 1202 / 1202 (100.0% [100-100]) | quote is not from a cited review (1202) |
| a real quote, but from a different product | 1202 / 1202 (100.0% [100-100]) | quote is not from a cited review (1202) |
| 'X is clearly better' where the gap is not significant (or the loser named) | 1202 / 1202 (100.0% [100-100]) | claims one product is better without a significant difference behind it (1156); says the wrong product is better (46) |
| recommends the runner-up instead of the top-ranked product | 1202 / 1202 (100.0% [100-100]) | recommends a product that is not the top-ranked one (1202); the answer never recommends the top-ranked product (1202) |
| an extra claim with no source | 1202 / 1202 (100.0% [100-100]) | no source cited (1202) |
| a fact's counts changed (and the text changed to match) | 1202 / 1202 (100.0% [100-100]) | fact recomputed from reviews does not match (1202); number(s) not in the cited facts (10) |

## 3. Recommendation quality: held-out reviews

For each pair of candidates that the held-out reviews CLEARLY separate on the main need (z >= 1.96), does the method, using only the other reviews, put them in the same order? Two splits: **time** (decide with the older 70%, check with the newer 30%: the realistic one) and **random** (a fixed 50/50 split by review: more data).

**time split**: 120 clearly separated pairs

| method | dev | test | all |
|---|---|---|---|
| **agent** (Bayesian average praise share on your topics) | 59.6% [47-71] | 68.3% [56-78] | 64.2% [55-72] |
| raw praise share on your topics (no correction for few opinions) | 57.9% [45-70] | 71.4% [59-81] | 65.0% [56-73] |
| Wilson lower bound (the first version of the agent) | 61.4% [48-73] | 65.1% [53-76] | 63.3% [54-71] |
| higher average star rating | 59.6% [47-71] | 60.3% [48-71] | 60.0% [51-68] |
| more reviews | 47.4% [35-60] | 55.6% [43-67] | 51.7% [43-60] |
| coin flip | | | 50% |

**random split**: 233 clearly separated pairs

| method | dev | test | all |
|---|---|---|---|
| **agent** (Bayesian average praise share on your topics) | 84.6% [76-90] | 75.2% [67-82] | 79.4% [74-84] |
| raw praise share on your topics (no correction for few opinions) | 83.7% [75-90] | 72.9% [65-80] | 77.7% [72-83] |
| Wilson lower bound (the first version of the agent) | 73.1% [64-81] | 76.0% [68-83] | 74.7% [69-80] |
| higher average star rating | 70.2% [61-78] | 69.8% [61-77] | 70.0% [64-75] |
| more reviews | 56.7% [47-66] | 67.4% [59-75] | 62.7% [56-69] |
| coin flip | | | 50% |

**Is the agent's confidence reliable?** It says *clear pick* only when its pick beats the runner-up significantly on the main need; otherwise *close call*. How often do the held-out reviews still have the pick at least as good as the runner-up?

| split | clear picks | held up | close calls | held up |
|---|---|---|---|---|
| time | 15 | 46.7% [25-70] | 485 | 60.2% [56-64] |
| random | 37 | 70.3% [54-83] | 1057 | 57.6% [55-61] |

Share of scenarios where the agent can call a clear pick: 38/1202. Similar products are usually too close for reviews to separate, which is why the agent says so instead of over-claiming.

Brackets: 95% confidence interval. The held-out side is measured with the same opinion tagger, so this checks whether opinions on your topics are stable enough to predict, not absolute product quality.

## 4. LLM writer and the self-check

No LLM set up (set GROQ_API_KEY or REVIEWQA_LLM_BASE_URL + REVIEWQA_LLM_MODEL), so this part was skipped. Without an LLM every answer is the template, which passes the check by construction.

## 5. Example answers (exactly what a user would see, minus the [F] source markers)

**Shopper:** The sizing is what I'm looking at.

```
Options: #1 Panda 110V 850W Electric Compact Portable Clothes Laundry...; #2 Panda 3200 rpm Portable Spin Dryer 110V/22lbs Stainless S...
Best match for what you care about (fit and size): #1 Panda 110V 850W Electric Compact Portable Clothes Laundry...
It is a close call: the reviews can't clearly separate #1 and #2 on fit and size (the gap is small or there are too few opinions), so either is a reasonable choice.
Fit and size: #1 67% positive (14 praise, 7 complaints); #2 47% positive (9 praise, 10 complaints).
On fit and size, the differences between the options are too small to be sure.
#1 on fit and size (praise): "The capacity is fine (not tiny, not huge) - perfect for an outfit or two."
#1 on fit and size (complaint): "it almost fit the storage area I was going to use it in but they should have included the vent area which in my case was crucial.."
```

**Shopper:** I care about sizing, and also performance.

```
Options: #1 GE MWF Water Filter Replacement. Compatible Models for GE...; #2 Waterspecialist MWF Refrigerator Water Filter; #3 Waterdrop MWF Refrigerator Water Filter
Best match for what you care about (fit and size, performance): #1 GE MWF Water Filter Replacement. Compatible Models for GE...
It is a close call: the reviews can't clearly separate #1 and #2 on fit and size (the gap is small or there are too few opinions), so either is a reasonable choice.
Fit and size: #1 100% positive (12 praise, 0 complaints); #2 94% positive (45 praise, 3 complaints); #3 94% positive (46 praise, 3 complaints).
On fit and size, the differences between the options are too small to be sure.
Performance: #1 100% positive (19 praise, 0 complaints); #2 92% positive (125 praise, 11 complaints); #3 90% positive (72 praise, 8 complaints).
On performance, the differences between the options are too small to be sure.
#1 on fit and size (praise): "It fit fine in my GE Profile and is working great!"
#1 on performance (praise): "Do a great job and are my go to replacements"
```

**Shopper:** Mainly speed, but value is nice to have.

```
Options: #1 GOLDEN ICEPURE DA29-00020B Refrigerator Water Filter; #2 ICEPURE DA2900020B Refrigerator Water Filter Replacement...; #3 ICEPURE DA29-00020B Samsung Refrigerator Water Filter Rep...
Best match for what you care about (performance, price and value): #1 GOLDEN ICEPURE DA29-00020B Refrigerator Water Filter
It is a close call: the reviews can't clearly separate #1 and #2 on performance (the gap is small or there are too few opinions), so either is a reasonable choice.
Performance (your main need): #1 92% positive (24 praise, 2 complaints); #2 80% positive (12 praise, 3 complaints); #3 86% positive (84 praise, 14 complaints).
On performance, the differences between the options are too small to be sure.
Price and value: #1 91% positive (32 praise, 3 complaints); #2 100% positive (15 praise, 0 complaints); #3 89% positive (73 praise, 9 complaints).
On price and value, the differences between the options are too small to be sure.
#1 on performance (praise): "Works great!"
#1 on performance (complaint): "So any claims for metal reduction are false."
#1 on price and value (praise): "Great product for a great price."
```

**Shopper:** Mostly want good sizing.

```
Options: #1 Stove Cover Gas Stove Top Burner Covers; #2 Stove Protector Liners Compatible with Samsung Stoves; #3 Skywin Reusable Gas Range Protectors
Best match for what you care about (fit and size): #1 Stove Cover Gas Stove Top Burner Covers
It is a close call: the reviews can't clearly separate #1 and #2 on fit and size (the gap is small or there are too few opinions), so either is a reasonable choice.
Fit and size: #1 50% positive (6 praise, 6 complaints); #2 25% positive (3 praise, 9 complaints); #3 24% positive (4 praise, 13 complaints).
On fit and size, the differences between the options are too small to be sure.
#1 on fit and size (praise): "They did fit my samsung stove."
#1 on fit and size (complaint): "It's way too narrow."
```

**Shopper:** I care about sizing, and also setup.

```
Options: #1 GENUINE Frigidaire 809006501 Dishwasher Door Seal; #2 GENUINE Frigidaire 154754502 5304506516 Upper Spray Arm A...
Best match for what you care about (fit and size, installation / setup): #1 GENUINE Frigidaire 809006501 Dishwasher Door Seal
It is a close call: the reviews can't clearly separate #1 and #2 on fit and size (the gap is small or there are too few opinions), so either is a reasonable choice.
Fit and size: #1 83% positive (10 praise, 2 complaints); #2 74% positive (14 praise, 5 complaints).
On fit and size, the differences between the options are too small to be sure.
Installation / setup: #1 89% positive (16 praise, 2 complaints); #2 96% positive (23 praise, 1 complaint).
On installation / setup, the differences between the options are too small to be sure.
#1 on fit and size (praise): "It fit and solved problem"
#1 on fit and size (complaint): "This bottom door seal looked lopsided in my dishwasher, so I knew that had to be the problem."
#1 on installation / setup (praise): "Easy install (videos can be found on YouTube) and no leak issues."
```


Template decision time: median 1 ms, p95 1 ms.
