"""Merge two label files made with different prompts. Keep a topic only if BOTH give it.
Same opinion -> keep it. Different opinion -> neutral. Output has the same format as `label`."""
import json, sys
a_f, b_f, out_f = sys.argv[1], sys.argv[2], sys.argv[3]
b = {}
for l in open(b_f):
    d = json.loads(l); b[d["id"]] = d
n = kept = 0
with open(out_f, "w") as o:
    for l in open(a_f):
        a = json.loads(l)
        if a["id"] not in b: continue
        x = b[a["id"]]
        lab = {}
        for k, v in a["labels"].items():
            if k in x["labels"]:
                lab[k] = v if v == x["labels"][k] else "neutral"
        d = dict(a)
        d["labels"] = lab
        d["agreement"] = min(a.get("agreement", 1.0), x.get("agreement", 1.0))
        d["unstable"] = max(a.get("unstable", 0), x.get("unstable", 0))
        o.write(json.dumps(d) + "\n"); n += 1
print("merged", n, "sentences ->", out_f)
