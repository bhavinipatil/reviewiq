from __future__ import annotations

import argparse
import json
import os
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m reviewqa", description="ReviewIQ command line")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="write a synthetic dataset in Amazon-2023 file format")
    s.add_argument("--out", default="data")
    s.add_argument("--products", type=int, default=30)

    d = sub.add_parser("download", help="stream a slice of Amazon Reviews 2023 (needs internet access)")
    d.add_argument("--category", default="Appliances", help="e.g. Appliances, Electronics, Cell_Phones_and_Accessories")
    d.add_argument("--out", default="data")
    d.add_argument("--max-reviews", type=int, default=300000)
    d.add_argument("--max-products", type=int, default=2000)
    d.add_argument("--min-reviews", type=int, default=20)
    d.add_argument("--source", default="ucsd", choices=["ucsd", "hf"],
                   help="ucsd = McAuley Lab's own server (gzip); hf = the same files on Hugging Face (plain jsonl)")
    d.add_argument("--meta-scan-limit", type=int, default=0, help="0 = scan the whole metadata file if needed")

    b = sub.add_parser("build", help="annotate reviews, embed them and save an index")
    b.add_argument("--reviews", required=True)
    b.add_argument("--meta", required=True)
    b.add_argument("--out", default=os.path.join("index", "index.pkl"))
    b.add_argument("--embedder", default="st", help="'st' (sentence-transformers, recommended) or 'hash' (offline)")
    b.add_argument("--max-products", type=int, default=2000)
    b.add_argument("--min-reviews", type=int, default=20)
    b.add_argument("--tagger", default="rules",
                   help="who tags topics+opinions: 'rules' (baseline), 'hf:<model dir>' (recommended), "
                        "or 'llm:<backend>:<model>' e.g. llm:ollama:qwen2.5:7b-instruct")
    b.add_argument("--device", default="auto", help="auto, cpu or cuda (for an hf: tagger)")

    ls = sub.add_parser("label-sample", help="pick sentences to label (training set or gold set)")
    ls.add_argument("--reviews", required=True)
    ls.add_argument("--meta", required=True)
    ls.add_argument("--out", required=True, help="e.g. data/sentences.jsonl or data/gold_todo.jsonl")
    ls.add_argument("--n", type=int, default=4000)
    ls.add_argument("--enriched-frac", type=float, default=0.5)
    ls.add_argument("--exclude", action="append", default=[],
                    help="a labelled/sampled jsonl whose reviews and sentences must not be reused (repeatable)")
    ls.add_argument("--seed", type=int, default=13)
    ls.add_argument("--max-products", type=int, default=2000)
    ls.add_argument("--min-reviews", type=int, default=20)
    ls.add_argument("--blank", action="store_true", help='add "labels": null so a person/model can fill them in')

    gs = sub.add_parser("gold-show", help="print the gold sentences as short numbered lines (to paste into a chat)")
    gs.add_argument("--todo", required=True)

    gm = sub.add_parser("gold-merge", help="merge a numbered labels file back into the gold jsonl")
    gm.add_argument("--todo", required=True)
    gm.add_argument("--labels", required=True, help="text file: one line per sentence, e.g. '12 battery:negative,sound:positive'")
    gm.add_argument("--out", default=os.path.join("data", "gold.jsonl"))

    lb = sub.add_parser("label", help="label sampled sentences with an LLM (resumable)")
    lb.add_argument("--sentences", required=True)
    lb.add_argument("--out", required=True)
    lb.add_argument("--backend", default="hf", help="hf (runs inside your venv, no server), ollama, vllm, openai or anthropic")
    lb.add_argument("--model", required=True, help="model name as your server/provider lists it")
    lb.add_argument("--base-url", help="override the API address (or set REVIEWQA_LLM_BASE_URL)")
    lb.add_argument("--votes", type=int, default=3, help="ask this many times; keep labels a majority agree on")
    lb.add_argument("--workers", type=int, default=4, help="parallel requests (for server backends)")
    lb.add_argument("--batch-size", type=int, default=32, help="sentences per GPU call (for --backend hf)")
    lb.add_argument("--limit", type=int, help="label only this many (use 200 to test the setup cheaply)")
    lb.add_argument("--prompt", default="v3", help="which labeling prompt: v2 or v3 (use both, then merge with ensemble.py)")

    ft = sub.add_parser("finetune", help="train the small tagger model on the LLM labels")
    ft.add_argument("--labels", required=True)
    ft.add_argument("--out", default="models/tagger")
    ft.add_argument("--base", default="distilbert-base-uncased", help="any Hugging Face encoder name")
    ft.add_argument("--epochs", type=int, default=4)
    ft.add_argument("--batch-size", type=int, default=32)
    ft.add_argument("--lr", type=float, default=5e-5)
    ft.add_argument("--max-len", type=int, default=96)
    ft.add_argument("--min-agreement", type=float, default=0.66)
    ft.add_argument("--device", default="auto")
    ft.add_argument("--val-labels", help="optional separate labelled file for validation")

    cp = sub.add_parser("compare", help="score taggers on the gold set and write results/tagger_comparison.md")
    cp.add_argument("--gold", required=True)
    cp.add_argument("--tagger", action="append", required=True,
                    help="repeatable: rules | hf:<dir> | llm:<backend>:<model>")
    cp.add_argument("--device", default="auto")
    cp.add_argument("--votes", type=int, default=1)
    cp.add_argument("--workers", type=int, default=4)
    cp.add_argument("--out", default=os.path.join("results", "tagger_comparison.md"))

    tt = sub.add_parser("tune-threshold", help="pick the best confidence cut-off for a trained tagger on a DEV set")
    tt.add_argument("--model", required=True, help="model folder, e.g. models/tagger_deberta2")
    tt.add_argument("--dev", required=True, help="labelled dev file (NOT the gold set)")
    tt.add_argument("--device", default="auto")
    tt.add_argument("--no-save", action="store_true", help="only print, do not write min_conf into the model folder")

    eq = sub.add_parser("eval-questions", help="check that questions go to the right topic and answer type")
    eq.add_argument("--gold", default="data/question_eval.jsonl")
    eq.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    eq.add_argument("--tagger", default=None, help="e.g. hf:models/tagger_base (default: word list only)")
    eq.add_argument("--device", default="auto")
    eq.add_argument("--followups", default=None, help="also score follow-up turns, e.g. data/followup_eval.jsonl")
    eq.add_argument("--min-correct", type=float, default=None, help="exit with an error below this score (for CI)")

    cq = sub.add_parser("check-qdrant", help="compare Qdrant vs in-memory search on a real index")
    cq.add_argument("--index", required=True)
    cq.add_argument("--qdrant", default=":memory:", help="URL, folder, or :memory:")
    cq.add_argument("--products", type=int, default=50)

    co = sub.add_parser("compare-products", help="compare two products topic by topic")
    co.add_argument("--index", default=os.path.join("index", "index.pkl"))
    co.add_argument("--asin", action="append", required=True, help="give twice: --asin A --asin B")
    co.add_argument("--question", default="", help="optional, e.g. 'which is easier to install?'")

    qe = sub.add_parser("eval-quotes", help="are the shown quotes really about the topic? (needs labelled sentences)")
    qe.add_argument("--index", required=True)
    qe.add_argument("--labelled", default="data/dev.jsonl", help="data/dev.jsonl to check, data/gold.jsonl for the final number")
    qe.add_argument("--questions", default="data/question_eval.jsonl")

    au = sub.add_parser("audit", help="check every answer type on many products against fixed rules; writes a report")
    au.add_argument("--index", default=None, help="index path (default: synthetic demo data)")
    au.add_argument("--out", default=os.path.join("results", "audit_report.md"))
    au.add_argument("--top", type=int, default=30, help="most-reviewed products to audit")
    au.add_argument("--random", type=int, default=20, help="extra random products to audit")

    dc = sub.add_parser("decide", help="'help me decide': recommend one of a few products for your needs")
    dc.add_argument("--index", default=os.path.join("index", "index.pkl"))
    dc.add_argument("--needs", required=True, help="e.g. 'quiet and easy to install, price matters most'")
    dc.add_argument("--asin", action="append", required=True,
                    help="give once (compared with similar products) or several times (choose between these)")
    dc.add_argument("--show-reviews", action="store_true",
                    help="also print the reviews the app shows for each option and need (to check they are on topic)")

    de = sub.add_parser("eval-decide", help="evaluate the decide agent: needs, self-check, future reviews")
    de.add_argument("--index", default=None, help="index path (default: synthetic demo data)")
    de.add_argument("--meta", default=None, help="Amazon metadata file, to keep candidates the same product type")
    de.add_argument("--scenarios", type=int, default=5000, help="upper limit; every eligible product is used")
    de.add_argument("--out", default=os.path.join("results", "decide_eval.md"))
    de.add_argument("--llm-scenarios", type=int, default=40, help="how many to run through the LLM writer (if set up)")

    a = sub.add_parser("ask", help="ask one question from the terminal")
    a.add_argument("--index", default=os.path.join("index", "index.pkl"))
    a.add_argument("--question", required=True)
    a.add_argument("--asin")

    sv = sub.add_parser("serve", help="run the FastAPI service")
    sv.add_argument("--index", default=os.path.join("index", "index.pkl"))
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    e = sub.add_parser("eval", help="run the evaluation and write results/eval_results.md")
    e.add_argument("--index", help="evaluate a real index (objective metrics only); omit for synthetic ground-truth eval")
    e.add_argument("--embedder", default="hash")
    e.add_argument("--products", type=int, default=30)
    e.add_argument("--replay", type=int, default=2000)
    e.add_argument("--out", default="results")

    args = p.parse_args(argv)

    if args.cmd == "synth":
        from .synth import make_synthetic, write_amazon_jsonl
        rp, mp = write_amazon_jsonl(make_synthetic(args.products), args.out)
        print(rp, mp)
    elif args.cmd == "download":
        from .download import download_category
        from .download import DownloadError
        try:
            download_category(args.category, args.out, args.max_reviews, args.max_products, args.min_reviews,
                              args.meta_scan_limit, args.source)
        except DownloadError as e:
            print("\nDOWNLOAD FAILED:", e)
            return 2
    elif args.cmd == "build":
        from .config import Config
        from .corpus import Corpus
        from .data import load_amazon
        from .embeddings import get_embedder
        print("Loading data ...", flush=True)
        products, reviews = load_amazon(args.reviews, args.meta, args.max_products, args.min_reviews)
        from .tagger import build_tagger
        tagger = build_tagger(args.tagger, device=args.device)
        print(f"{len(products)} products, {len(reviews)} reviews. Tagging with '{tagger.name}' + embedding ...",
              flush=True)
        corpus = Corpus(products, reviews, get_embedder(args.embedder), Config(), tagger=tagger)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        corpus.save(args.out)
        print("Saved", args.out)
    elif args.cmd == "label-sample":
        from .data import load_amazon
        from .labeling import read_jsonl, review_id_of, sample_sentences, write_jsonl
        _, reviews = load_amazon(args.reviews, args.meta, args.max_products, args.min_reviews)
        ex_rows = [r for path in args.exclude for r in read_jsonl(path)]
        rows = sample_sentences(reviews, args.n, args.seed, args.enriched_frac,
                                {review_id_of(r["id"]) for r in ex_rows}, {r["sentence"] for r in ex_rows})
        if args.blank:
            rows = [{**r, "labels": None} for r in rows]
        print(f"wrote {write_jsonl(args.out, rows)} sentences to {args.out}")
    elif args.cmd == "gold-show":
        from .labeling import export_compact
        print("\n".join(export_compact(args.todo)))
    elif args.cmd == "gold-merge":
        from .labeling import merge_compact_labels
        with open(args.labels, encoding="utf-8") as f:
            print(merge_compact_labels(args.todo, f.read(), args.out))
    elif args.cmd == "label":
        from .backends import get_backend
        from .labeling import run_labeling
        from .tagger import LLMTagger
        tagger = LLMTagger(get_backend(args.backend, args.model, args.base_url, args.batch_size), votes=args.votes,
                           workers=args.workers, prompt=args.prompt)
        print(run_labeling(args.sentences, args.out, tagger, args.limit))
    elif args.cmd == "finetune":
        from .finetune import finetune
        finetune(args.labels, args.out, args.base, args.epochs, args.batch_size, args.lr, max_len=args.max_len,
                 min_agreement=args.min_agreement, device=args.device, val_path=args.val_labels)
    elif args.cmd == "compare":
        from .tagger import build_tagger
        from .tagger_eval import compare
        taggers = [build_tagger(t, device=args.device, votes=args.votes, workers=args.workers) for t in args.tagger]
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        print(compare(taggers, args.gold, args.out))
        print("written to", args.out)
    elif args.cmd == "tune-threshold":
        from .tagger_eval import tune_threshold
        r = tune_threshold(args.model, args.dev, args.device, save=not args.no_save)
        for row in r["curve"]:
            mark = "  <-- best" if row["min_conf"] == r["best"]["min_conf"] else ""
            print(f"min_conf {row['min_conf']:.2f}  joint F1 {row['joint_f1']*100:5.1f}%  detect F1 {row['detect_f1']*100:5.1f}%{mark}")
        print("best:", r["best"], "| dev sentences:", r["n_dev"], "| saved:", r["saved"])
    elif args.cmd == "eval-questions":
        from .question_eval import evaluate_questions
        tagger = None
        if args.tagger:
            from .tagger import build_tagger
            tagger = build_tagger(args.tagger, device=args.device)
        res = evaluate_questions(args.gold, args.split, tagger)
        fres = None
        if args.followups:
            from .question_eval import evaluate_followups
            fres = evaluate_followups(args.followups, args.split)
        if args.min_correct is not None:
            low = [n for n, r in (("questions", res), ("follow-ups", fres)) if r and r["correct"] < args.min_correct]
            if low:
                print(f"FAIL: {', '.join(low)} below {args.min_correct}")
                return 1
    elif args.cmd == "check-qdrant":
        import json as _json
        from .backend_check import check_qdrant
        from .corpus import Corpus
        print(_json.dumps(check_qdrant(Corpus.load(args.index), args.qdrant, n_products=args.products), indent=1))
    elif args.cmd == "compare-products":
        from .app import build_agent
        ag = build_agent(args.index, with_cache=False, with_llm=False)
        ans = ag.compare(args.question, args.asin)
        print(ans.text)
        print("\ntrace: " + " | ".join(ans.trace))
    elif args.cmd == "eval-quotes":
        from .corpus import Corpus
        from .quote_eval import evaluate_quotes
        evaluate_quotes(Corpus.load(args.index), args.labelled, args.questions)
    elif args.cmd == "audit":
        from .app import agent_from_env, build_agent
        from .audit import run_audit
        if args.index:
            os.environ["REVIEWQA_INDEX"] = args.index
            ag = agent_from_env()
        else:
            ag = build_agent(None, with_llm=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        res = run_audit(ag, args.out, n_top=args.top, n_random=args.random)
        return 1 if res["fails"] else 0
    elif args.cmd == "decide":
        from .app import build_agent
        ag = build_agent(args.index, with_cache=False)
        one = len(args.asin) == 1
        d = ag.decide(args.needs, asin=args.asin[0] if one else None, asins=None if one else args.asin)
        print(d.text, "\n")
        print("writer:", d.writer, "| self-check:", json.dumps({k: v for k, v in d.check.items() if k != "first_problems"}))
        print("trace:", " | ".join(d.trace))
        if args.show_reviews:
            emb = getattr(ag.corpus, "embedder", None)
            print("\nquote order:", "relevance to the topic (" + getattr(emb, "name", "?") + ")"
                  if ag.cfg.quote_rerank and emb is not None else "helpful votes")
            for t, per in d.reviews.items():
                print(f"\n=== {t} ===")
                for a_ in d.ranking:
                    ev = per.get(a_["asin"]) or {}
                    print(f"  {d.labels[a_['asin']]} {d.names[a_['asin']]}")
                    for side in ("pos", "neg"):
                        for q in ev.get(side) or []:
                            print(f"    {'+' if side == 'pos' else '-'} {q['quote'][:160]}")
    elif args.cmd == "eval-decide":
        from .app import build_agent
        from .decide_eval import run_decide_eval
        ag = build_agent(args.index, with_cache=False)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        res = run_decide_eval(ag, args.out, n=args.scenarios, meta=args.meta, n_llm=args.llm_scenarios)
        print(json.dumps(res["summary"], indent=1))
    elif args.cmd == "ask":
        from .app import build_agent
        ag = build_agent(args.index)
        ans = ag.ask(args.question, args.asin)
        print(ans.text, "\n")
        print("trace:", " | ".join(ans.trace))
        print(json.dumps({k: v for k, v in ans.to_dict().items() if k in ("route", "cache_hit", "latency_ms", "cost")}))
    elif args.cmd == "serve":
        import logging
        import uvicorn
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
        os.environ["REVIEWQA_INDEX"] = args.index
        uvicorn.run("reviewqa.api:create_app", factory=True, host=args.host, port=args.port)
    elif args.cmd == "eval":
        from .evaluate import run_eval, run_real_eval
        print(run_real_eval(args.index, out_dir=args.out) if args.index
              else run_eval(args.products, embedder=args.embedder, n_replay=args.replay, out_dir=args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
