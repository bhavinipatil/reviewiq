"""Demo UI.  Run:  streamlit run streamlit_app.py
Set REVIEWQA_INDEX to your saved index (otherwise it shows synthetic demo data).
Set REVIEWQA_META to the Amazon metadata file to show product types."""
import os
import re
import uuid
from collections import Counter

import numpy as np
import streamlit as st

from dataclasses import asdict

from reviewqa import ui_html as ui
from reviewqa.aggregate import all_reviews
from reviewqa.app import agent_from_env
from reviewqa.catalog import load_product_types

st.set_page_config(page_title="ReviewIQ", page_icon="🔎", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

EXAMPLES = ["Is it easy to install?", "Does it leak?", "Is it worth the price?", "How long does it last?",
            "What are the pros and cons?", "What do people complain about?"]
SIMILAR_MIN = 0.65        # product-name similarity for "same kind of product" (91% of products have a match)
DIFFERENT_BELOW = 0.60    # below this, warn that the two products look like different kinds


@st.cache_resource
def get_agent():
    return agent_from_env()


@st.cache_resource
def catalog(_agent):
    """Products by number of reviews, short names, product types, and product-name similarity."""
    counts = dict(getattr(_agent.corpus, "unique_count", None) or Counter(r.asin for r in _agent.corpus.reviews))
    types = load_product_types(os.environ.get("REVIEWQA_META", "data/Appliances_meta.jsonl"))
    short, seen = {}, Counter()
    for p in _agent.corpus.products.values():
        s = re.split(r"\s[|,(\-–]\s?|,", p.title, maxsplit=1)[0].strip() or p.title
        short[p.asin] = s if len(s) <= 70 else s[:67].rstrip() + "..."
        seen[short[p.asin]] += 1
    names = {a: (f"{s} ({a})" if seen[s] > 1 else s) for a, s in short.items()}
    labels = {a: f"{names[a]}  ·  {counts.get(a, 0)} reviews" for a in names}
    order = sorted(names, key=lambda a: -counts.get(a, 0))
    plist = [p.asin for p in _agent.corpus._plist]          # row order of the product-title embeddings
    E = np.asarray(_agent.corpus.product_index.E, dtype=np.float32)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    row = {a: i for i, a in enumerate(plist)}
    return order, labels, names, types, plist, E, row, counts


agent = get_agent()
order, labels, names, types, plist, E, row, counts = catalog(agent)


def similar_products(asin):
    """Other products ranked by how similar their names are (same kind of product first)."""
    if asin not in row:
        return [], {}
    sims = E @ E[row[asin]]
    ranked = [(plist[j], float(sims[j])) for j in np.argsort(-sims) if plist[j] != asin]
    close = [(a, s) for a, s in ranked if s >= SIMILAR_MIN][:20]
    if len(close) < 3:                                          # rare product: still offer its nearest ones
        close = ranked[:10]
    return [a for a, _ in close], dict(ranked)


def meta(review_id):
    i = agent.corpus.rid_to_idx.get(review_id)
    if i is None:
        return None
    r = agent.corpus.reviews[i]
    return {"rating": r.rating, "ts": r.ts, "verified": r.verified, "helpful": r.helpful,
            "text": r.text, "title": r.title}


def _fact_text(f, dec):
    """One source fact in plain words, for the 'How this answer was made' box."""
    lab = lambda a: f"{dec['labels'].get(a, a)} {names.get(a, dec['names'].get(a, a))}"
    d, t = f["data"], ui.label(f.get("topic") or "").lower()
    if f["kind"] == "pick":
        return f"[{f['id']}] pick: {lab(d['pick'])} ({'clear winner' if d.get('confidence') == 'clear' else 'close call'})"
    if f["kind"] == "topic":
        if not d.get("enough"):
            return f"[{f['id']}] {lab(f['asins'][0])} on {t}: too few opinions ({d['mentions']} mention it)"
        return (f"[{f['id']}] {lab(f['asins'][0])} on {t}: {d['pct']}% praise "
                f"({d['positive']} praise, {d['negative']} complaints)")
    if f["kind"] == "compare":
        a, b = f["asins"]
        res = (f"{lab(d['winner'])} is clearly better" if d.get("result") == "win" else
               "too close to call" if d.get("result") == "too_close" else "not enough opinions to compare")
        return f"[{f['id']}] {t}: {dec['labels'].get(a)} vs {dec['labels'].get(b)}: {res}"
    side = "praise" if d.get("stance", 0) > 0 else "complaint"
    return f"[{f['id']}] review quote, {lab(f['asins'][0])}, {t} ({side}): \"{d.get('quote', '')}\""


def html(block):
    st.markdown(block, unsafe_allow_html=True)


def footer(ans):
    n = len(ans.get("citations") or [])
    speed = ("⚡ Instant: this question was asked before, so the saved answer was reused"
             if ans["cache_hit"] else f"Answered in {ans['latency_ms']:.0f} ms")
    check = (f"all {n} quotes checked word-for-word against the original reviews" if ans["grounded"] and n
             else "no quotes" if not n else "⚠ a quote could not be verified")
    html(f"<div class='rq-foot'>{speed} · {check}</div><div class='rq-basis'>{ui.BASIS}</div>")


if "sid" not in st.session_state:                          # one id per browser session -> follow-up questions work
    st.session_state.sid = uuid.uuid4().hex
if "q" not in st.session_state:
    st.session_state.q = ""

st.title("🔎 ReviewIQ")
st.caption(f"Ask anything about a product and get an answer from **all** its reviews: counted, weighted and "
           f"quoted word-for-word. {len(order):,} appliance products · {len(agent.corpus.reviews):,} reviews.")
tab_ask, tab_cmp, tab_dec, tab_ops = st.tabs(["Ask about a product", "Compare two products", "Help me decide",
                                               "System dashboard"])


def use_example(text):
    st.session_state.q = text


SORTS = {"Most relevant": None, "Most helpful": "helpful", "Newest": "ts"}


def sort_reviews(items, how):
    """Most relevant = the order chosen by relevance to the question; others re-sort by helpful votes or date."""
    if not how:
        return list(items)
    key = lambda q: (meta(q["review_id"]) or {}).get(how, 0) or 0
    return sorted(items, key=key, reverse=True)          # stable: ties keep the relevance order


PAGE = 10                 # reviews per page in "read all reviews"


@st.cache_data(max_entries=512, show_spinner=False)
def reviews_for(asin, topic, query):
    """All distinct praise / complaint sentences for one product and topic (see aggregate.all_reviews)."""
    r = all_reviews(agent.corpus, asin, topic, query, agent.cfg)
    return {k: ([asdict(e) for e in v] if isinstance(v, list) else v) for k, v in r.items()}


def paged(items, how, key):
    """One page of quote cards with a page selector, so every review can be read."""
    items = sort_reviews(items, how)
    pages = max(1, -(-len(items) // PAGE))
    page = 1
    if pages > 1:
        # the key includes the list length: a different list (another product or answer) always starts at page 1
        page = int(st.number_input(f"Page (of {pages})", 1, pages, 1, key=f"pg-{key}-{len(items)}"))
    lo, hi = (page - 1) * PAGE, min(page * PAGE, len(items))
    st.caption(f"Showing {lo + 1}–{hi} of {len(items)}")
    html("".join(ui.quote_card(q, meta) for q in items[lo:hi]))


def all_reviews_section(asin, topic, key, query=""):
    """Every review about a topic for one product: Praise / Complaints / Just mention it tabs, a sort menu and
    pages. Each tab holds exactly the reviews behind that number on the card above. Same on every tab of the app."""
    r = reviews_for(asin, topic, query or ui.label(topic))
    if not (r["pos"] or r["neg"] or r["neu"]):
        st.caption("No reviews talk about this.")
        return
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"**Reviews about {ui.label(topic).lower()}**")
    how = SORTS[c2.selectbox("Sort", list(SORTS), key=f"sort-{key}", label_visibility="collapsed")]
    sides = ((f"👍 Praise ({r['positive']})", r["pos"], r["positive"]),
             (f"👎 Complaints ({r['negative']})", r["neg"], r["negative"]),
             (f"💬 Just mention it ({r['neutral']})", r["neu"], r["neutral"]))
    for n, (tab, (_, items, total)) in enumerate(zip(st.tabs([x[0] for x in sides]), sides)):
        with tab:
            if n == 2:
                st.caption("These reviews mention the topic without clearly praising or complaining.")
            if not items:
                st.caption("No reviews here.")
                continue
            if total > len(items):
                st.caption(f"{total} reviews: the same sentence written by several reviewers is shown once, "
                           "marked 'N reviewers wrote this'.")
            paged(items, how, f"{key}-{n}")


def product_switch(asins, label_of, key):
    """Which product's reviews to show (Compare / Help me decide)."""
    if len(asins) == 1:
        return asins[0]
    return st.radio("Show reviews of", asins, horizontal=True, key=key, format_func=label_of)


with tab_ask:
    asin = st.selectbox("Product", order, index=None, format_func=lambda a: labels[a],
                        placeholder="Click and type to search: water filter, coffee, ice maker...",
                        help="Most-reviewed products first.")
    if asin and types.get(asin):
        html(f"<div class='rq-foot'>Type: {ui._e(types[asin])}</div>")
    html("<div class='rq-foot' style='margin-top:8px'>Try a question</div>")
    cols = st.columns(len(EXAMPLES))
    for c, ex in zip(cols, EXAMPLES):
        c.button(ex, on_click=use_example, args=(ex,), width="stretch")
    q = st.text_input("Your question", key="q", placeholder="...or type your own question",
                      label_visibility="collapsed")
    if st.button("Ask", type="primary"):
        if not asin:
            st.warning("Pick a product first.")
        elif not q.strip():
            st.warning("Type a question or click one of the examples.")
        else:
            with st.spinner("Reading every review..."):
                st.session_state.ans = agent.ask(q, asin, session_id=st.session_state.sid).to_dict()
                st.session_state.ans_q = q
    ans = st.session_state.get("ans")          # kept, so changing the sort menu or a tab doesn't clear the answer
    if ans:
        kind = ans.get("kind") or ("summary" if ans["aspects"] else "freeform")
        if ans.get("needs_clarification"):
            st.info(ans["text"])
        else:
            if ans.get("product"):
                html(f"<div class='rq-foot'>Answer for: <b>{ui._e(ans['product'][:90])}</b></div>")
            if kind.startswith("overview_"):
                mode = kind.split("_")[1]
                for g, (heading, group) in enumerate(ui.overview_groups(ans["aspects"], mode)):
                    html(f"<div class='rq-score'>{ui._e(heading)}</div>")
                    if not group:
                        html("<div class='rq-sub'>Nothing to show here.</div>")
                    for i, a in enumerate(group):
                        html(ui.summary_card(a))
                        all_reviews_section(ans["asin"], a["aspect"], f"ov{g}-{ans['asin']}-{a['aspect']}")
                html(ui.all_topics(ans["aspects"]))
            elif kind == "summary" and ans["aspects"]:
                for i, a in enumerate(ans["aspects"]):
                    html(ui.summary_card(a))
                    all_reviews_section(ans["asin"], a["aspect"], f"s-{ans['asin']}-{a['aspect']}",
                                        f"{st.session_state.get('ans_q', '')} {ui.label(a['aspect'])}".strip())
            else:
                intro = ("This question isn't about one of the 16 topics we count, so here are the reviews "
                         "that match it best:") if ans["citations"] else ans["text"]
                html(ui.freeform_card(intro, ans["citations"], meta))
            footer(ans)
            with st.expander("How this answer was made"):
                for t in ans["trace"]:
                    st.write("- " + t)

with tab_cmp:
    html("<div class='rq-foot'>Pick a product, then one of the similar products suggested for it.</div>")
    c1, c2 = st.columns(2)
    with c1:
        a1 = st.selectbox("Product #1", order, index=None, format_func=lambda a: labels[a],
                          placeholder="Click and type to search...", key="cmp1")
    similar, sim_of = similar_products(a1) if a1 else ([], {})
    with c2:
        show_all = st.toggle("Show all products", value=False,
                             help="Off: only products similar to #1, most similar first.")
        pool = ([x for x in order if x != a1] if show_all else similar) if a1 else []
        a2 = st.selectbox("Product #2", pool, index=None, format_func=lambda a: labels[a],
                          placeholder=("Similar products, most similar first" if a1 else "Pick product #1 first"),
                          key="cmp2", disabled=not a1)
    topic_q = st.text_input("Optional: what to compare on", "", key="cmpt",
                            placeholder="e.g. installation and price. Leave empty for the most-discussed topics.")
    if st.button("Compare", type="primary"):
        if not (a1 and a2):
            st.warning("Pick two products.")
        else:
            warning = None
            if sim_of.get(a2, 1.0) < DIFFERENT_BELOW:
                warning = (f"{names[a1]} and {names[a2]} look like different kinds of products, "
                           f"so comparing them may not be meaningful.")
            with st.spinner("Counting both products' reviews..."):
                st.session_state.cmp = (agent.compare(topic_q, [a1, a2]).to_dict(), warning)
    if st.session_state.get("cmp"):
        res, warning = st.session_state.cmp
        c1_, c2_ = res["asin"].split(",")[:2]
        head, cards = ui.compare_parts(res, names, types, meta, warning, review_counts=counts)
        html(head)
        for topic, card in cards:
            html(card)
            who = product_switch([c1_, c2_], lambda x: f"{'#1' if x == c1_ else '#2'} {names.get(x, x)}",
                                 f"cmpw-{topic}-{c1_}-{c2_}")
            all_reviews_section(who, topic, f"cmp-{topic}-{who}", ui.label(topic))
        html(f"<div class='rq-basis'>{ui.BASIS}</div>")
        with st.expander("How this comparison was made"):
            for t in res["trace"]:
                st.write("- " + t)

with tab_dec:
    html("<div class='rq-foot'>Tell me what matters to you. I compare a product with the most similar ones, "
         "recommend one, and check every sentence against the reviews before showing it.</div>")
    d1 = st.selectbox("Start from a product", order, index=None, format_func=lambda a: labels[a],
                      placeholder="Click and type to search...", key="dec1")
    sim_d, _ = similar_products(d1) if d1 else ([], {})
    others = st.multiselect("Choose between it and", sim_d, default=sim_d[:2], format_func=lambda a: labels[a],
                            key=f"dec2_{d1}", disabled=not d1, max_selections=4,
                            help="Similar products, most similar first. Default: the two closest.")
    needs_q = st.text_input("What matters to you?", "", key="decq",
                            placeholder="e.g. quiet and easy to install, price matters most")
    if st.button("Recommend", type="primary"):
        if not d1 or not others:
            st.warning("Pick a product and at least one to compare it with.")
        elif not needs_q.strip():
            st.warning("Say what matters to you, e.g. 'easy to install and good value'.")
        else:
            with st.spinner("Reading the reviews and checking the answer..."):
                try:
                    st.session_state.dec = agent.decide(needs_q, asins=[d1] + others).to_dict()
                    st.session_state.dec_for = (d1, tuple(others), needs_q.strip())
                except Exception as e:                       # never show a stack trace to a shopper
                    st.session_state.dec = None
                    st.error(f"Sorry, something went wrong while comparing these products ({type(e).__name__}). "
                             "Try different products or wording.")
    dec = st.session_state.get("dec")
    if dec and st.session_state.get("dec_for") != (d1, tuple(others), needs_q.strip()):
        dec = None                                   # inputs changed since: don't show an answer to another question
        if d1 and needs_q.strip():
            html("<div class='rq-foot'>Press Recommend to update the answer.</div>")
    if dec:
        if dec["needs_clarification"] or not dec["pick"]:
            st.info(dec["text"])
        else:
            top_html, cards = ui.decide_parts(dec, types, meta, review_counts=counts, display_names=names)
            html(top_html)
            ok = not dec["check"].get("final_problems") and not dec["check"].get("facts_failed")
            fixed = len(dec["check"].get("first_problems") or [])
            badge = ("✅ Every sentence of the answer checked against the reviews" if ok
                     else "⚠ The self-check found a problem")
            if dec["writer"] != "template" and fixed:
                badge += f" · {fixed} unsupported claim(s) in the first draft were fixed or removed"
            html(f"<div class='rq-foot'>{badge} · written by {'the LLM' if dec['writer'] != 'template' else 'the template'}"
                 f" · {dec['latency_ms']:.0f} ms</div>"
                 "<div class='rq-basis'>Match score: for each thing you care about, the share of praise, with products "
                 "that have only a few opinions pulled toward the average of these options (so 3 out of 3 can't beat "
                 f"90 out of 100), weighted by how much it matters to you. {ui.BASIS}</div>")
            opts = [r["asin"] for r in dec["ranking"]]
            for t, card in cards:
                html(card)
                who = product_switch(opts, lambda x: f"{dec['labels'][x]} {names.get(x, dec['names'][x])}",
                                     f"decw-{t}-{'-'.join(opts)}")
                all_reviews_section(who, t, f"dec-{t}-{who}", ui.label(t))
        with st.expander("How this answer was made"):
            for t in dec["trace"]:
                st.write("- " + t)
            if dec.get("facts"):
                st.caption("The answer with its sources, then each source (every sentence must cite one):")
                st.code(dec["text"], language=None, wrap_lines=True)
                st.code("\n".join(_fact_text(f, dec) for f in dec["facts"]), language=None, wrap_lines=True)

with tab_ops:
    st.caption("How the system is doing, from the questions asked in this app. The same numbers are exported "
               "to Prometheus and shown in Grafana.")
    s = agent.metrics.summary() if agent.metrics else {}
    if not s or not s.get("requests"):
        st.info("Ask a few questions first.")
    else:
        pct = lambda v: f"{100 * v:.0f}%"
        tiles = [("Questions answered", s["requests"], "Total questions asked in this app."),
                 ("Instant answers", pct(s["cache_hit_rate"]), "Answered from the saved-answer cache."),
                 ("Typical speed", f"{s['latency_p50_ms']:.0f} ms", "Half of answers are faster than this."),
                 ("Slowest 5%", f"{s['latency_p95_ms']:.0f} ms", "95% of answers are faster than this."),
                 ("Quotes verified", pct(s["grounded_rate"]), "Answers whose quotes all matched the reviews."),
                 ("Said 'not enough info'", pct(s["abstain_rate"]), "Times it refused to guess."),
                 ("Cost saved", f"{s['savings_pct']:.0f}%",
                  "LLM cost saved by the cache and small-model routing (simulated prices)."),
                 ("Fallbacks used", pct(s["fallback_rate"]), "Times a backup model provider was needed.")]
        cols = st.columns(4)
        for i, (name, val, tip) in enumerate(tiles):
            cols[i % 4].metric(name, val, help=tip)
        recent = [{"question": r["question"], "product": names.get(r["asin"], r["asin"]),
                   "time (ms)": round(r["latency_ms"] or 0, 1), "instant": "yes" if r["cache_hit"] else "",
                   "quotes verified": "yes" if r["grounded"] else "no"} for r in agent.metrics.rows(50)]
        st.markdown("**Recent questions**")
        st.dataframe(recent, width="stretch", hide_index=True)
