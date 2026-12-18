"""Agreement between the gold labels and an LLM's labels on the same sentences."""
import json, sys
gold_f = sys.argv[1] if len(sys.argv) > 1 else "data/gold.jsonl"
qwen_f = sys.argv[2] if len(sys.argv) > 2 else "data/gold_qwen.jsonl"
show = len(sys.argv) > 3 and sys.argv[3] == "show"
NAME = {"negative": -1, "neutral": 0, "positive": 1}
INV = {-1: "neg", 0: "neu", 1: "pos"}
gold = {}
for l in open(gold_f):
    d = json.loads(l); gold[d["id"]] = (d["sentence"], d["labels"])
tp = fp = fn = dtp = dfp = dfn = same = n = 0
bad = []
for l in open(qwen_f):
    d = json.loads(l)
    if d["id"] not in gold: continue
    q = {k: NAME.get(v, v) for k, v in d["labels"].items()}
    s, g = gold[d["id"]]; n += 1
    if q == g: same += 1
    else: bad.append((s, g, q))
    for k in set(q) | set(g):
        if k in q and k in g:
            dtp += 1
            if q[k] == g[k]: tp += 1
            else: fp += 1; fn += 1
        elif k in q: fp += 1; dfp += 1
        else: fn += 1; dfn += 1
f = lambda a, b, c: round(2 * a / (2 * a + b + c), 3) if a else 0.0
print("sentences compared:", n)
print("exact same labels on whole sentence:", round(same / n, 3))
print("topic detection F1:", f(dtp, dfp, dfn))
print("topic + opinion F1:", f(tp, fp, fn))
if show:
    print("\nDISAGREEMENTS (gold | llm)")
    fmt = lambda x: {k: INV[v] for k, v in x.items()}
    for s, g, q in bad:
        print("-", s[:100], "|", fmt(g), "|", fmt(q))
