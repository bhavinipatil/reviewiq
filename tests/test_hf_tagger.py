"""End-to-end test of the trained-tagger path with a TINY randomly initialised encoder built locally
(no downloads). It proves the plumbing: label -> fine-tune -> save -> load -> tag -> build an index ->
compare on a gold set. It does not say anything about accuracy of a real pretrained model."""
import json
import re

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from reviewqa.config import Config
from reviewqa.corpus import Corpus
from reviewqa.embeddings import get_embedder
from reviewqa.finetune import finetune, load_examples
from reviewqa.labeling import run_labeling, sample_sentences, write_jsonl
from reviewqa.synth import make_synthetic
from reviewqa.tagger import HFTagger, LLMTagger, RuleTagger, build_tagger
from reviewqa.tagger_eval import compare

from test_tagger import FakeBackend, rule_json


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory, ):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    data = make_synthetic(8, (60, 80), seed=21)
    words = sorted({w for r in data.reviews for w in re.findall(r"[a-z0-9']+|[^\sa-z0-9']", r.text.lower())})
    d = tmp_path_factory.mktemp("tiny_bert")
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab = {w: i for i, w in enumerate(specials + words)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.normalizer = normalizers.Lowercase()
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace()])
    t.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                     special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    assert tok.convert_ids_to_tokens(tok("The battery is great.")["input_ids"])[1] == "the"   # not [UNK]
    tok.save_pretrained(d)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=128, max_position_embeddings=128)
    BertModel(cfg).save_pretrained(d)
    return str(d), data


@pytest.fixture(scope="module")
def trained(tiny_base, tmp_path_factory):
    base, data = tiny_base
    work = tmp_path_factory.mktemp("work")
    rows = sample_sentences(data.reviews, 1200, seed=3, enriched_frac=0.6)
    sp, lp = str(work / "sent.jsonl"), str(work / "labels.jsonl")
    write_jsonl(sp, rows)
    # a fake "LLM" that answers with the rule tagger's opinion: enough to test the pipeline mechanics
    run_labeling(sp, lp, LLMTagger(FakeBackend(rule_json), workers=2), log=lambda m: None)
    out = str(work / "model")
    meta = finetune(lp, out, base=base, epochs=6, batch_size=32, lr=3e-3, max_len=48, device="cpu",
                    log=lambda m: None)
    return out, meta, lp, work


def test_finetune_learns_something_and_saves(trained):
    out, meta, lp, _ = trained
    print("val joint F1:", meta["best_val_joint_f1"])
    assert meta["best_val_joint_f1"] > 0.5                        # a model that predicts "no topic" everywhere scores 0
    assert len(load_examples(lp)) > 100
    assert [h["epoch"] for h in meta["history"]] == list(range(1, 7))


def test_loaded_model_tags_and_quotes_are_verbatim(trained, tiny_base):
    out, *_ = trained
    _, data = tiny_base
    tagger = build_tagger(f"hf:{out}", device="cpu")
    assert isinstance(tagger, HFTagger)
    texts = [r.text for r in data.reviews[:40]]
    ann = tagger.annotate_many(texts, 300)
    assert len(ann) == 40 and any(ann)
    for t, a in zip(texts, ann):
        for m in a.values():
            assert m.stance in (-1, 0, 1) and m.quote in t


def test_corpus_builds_with_model_tagger_and_survives_save_load(trained, tiny_base, tmp_path):
    out, *_ = trained
    _, data = tiny_base
    tagger = build_tagger(f"hf:{out}", device="cpu")
    c = Corpus(data.products, data.reviews[:300], get_embedder("hash"), Config(), tagger=tagger)
    assert c.tagger_name.startswith("hf:") and c.aspect_index
    p = str(tmp_path / "idx.pkl")
    c.save(p)
    c2 = Corpus.load(p)                                           # loading needs no model: tags are stored
    assert c2.tagger_name == c.tagger_name
    assert [{a: (m.stance, m.quote) for a, m in x.items()} for x in c2.annotations] == \
           [{a: (m.stance, m.quote) for a, m in x.items()} for x in c.annotations]


def test_question_tagger_hook(trained, tiny_base):
    out, *_ = trained
    _, data = tiny_base
    c = Corpus(data.products, data.reviews[:100], get_embedder("hash"), Config())
    assert c.question_aspects("How is the battery?") == ["battery"]      # lexicon fallback by default
    c.question_tagger = build_tagger(f"hf:{out}", device="cpu")
    assert isinstance(c.question_aspects("How is the battery?"), list)


def test_compare_reports_rules_vs_model(trained, tiny_base, tmp_path):
    out, _, lp, work = trained
    rows = [json.loads(l) for l in open(lp, encoding="utf-8")][:120]
    gold = str(tmp_path / "gold.jsonl")
    write_jsonl(gold, rows)                                        # labels are the fake LLM's, fine for plumbing
    md = compare([RuleTagger(), build_tagger(f"hf:{out}", device="cpu")], gold, str(tmp_path / "cmp.md"), 50)
    assert "| rules |" in md and f"| hf:{out} |" in md
    assert (tmp_path / "cmp.md").exists()


def test_local_hf_backend_batches_with_correct_padding(tmp_path):
    """A tiny random causal LM stands in for Qwen/Llama. The check that matters: answering a prompt inside a batch
    with other, longer prompts gives the same text as answering it alone (left padding handled correctly)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from reviewqa.backends import HFLocalBackend
    words = ["[PAD]", "[UNK]", "<s>", "</s>", "system", "user", "assistant", "the", "battery", "is", "great", "screen",
             "dim", "a", "very", "long", "sentence", "about", "many", "things", "json", "sentence:", "<", ">", ".", "{", "}"]
    vocab = {w: i for i, w in enumerate(words)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.normalizer = normalizers.Lowercase()
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]", eos_token="</s>",
                                  bos_token="<s>")
    tok.chat_template = ("{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
                         "{% if add_generation_prompt %}assistant {% endif %}")
    tok.save_pretrained(tmp_path)
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_embd=32, n_layer=2, n_head=2, n_positions=128)
                    ).save_pretrained(tmp_path)
    be = HFLocalBackend(str(tmp_path), batch_size=8, device="cpu")
    users = ["the battery is great", "a very long sentence about many things the screen is dim", "dim"]
    together = be.complete_many("system", users, 0.0, 6)
    alone = [be.complete("system", u, 0.0, 6) for u in users]
    assert len(together) == 3 and together == alone
    assert be.batched and be.batch_size == 8


def test_tune_threshold_saves_and_tagger_uses_it(trained, tmp_path):
    import shutil
    from reviewqa.tagger_eval import tune_threshold
    out, _, lp, _ = trained
    model = str(tmp_path / "m")
    shutil.copytree(out, model)
    dev = str(tmp_path / "dev.jsonl")
    write_jsonl(dev, [json.loads(l) for l in open(lp, encoding="utf-8")][:80])
    r = tune_threshold(model, dev, device="cpu")
    assert 0.0 <= r["best"]["min_conf"] <= 0.95 and len(r["curve"]) >= 10
    assert json.load(open(model + "/tagger_meta.json"))["min_conf"] == r["best"]["min_conf"]
    assert HFTagger(model, device="cpu").min_conf == r["best"]["min_conf"]
    assert HFTagger(model, device="cpu", min_conf=0.9).min_conf == 0.9       # an explicit value wins
    # nothing was saved for the original, so it keeps the old behaviour
    assert HFTagger(out, device="cpu").min_conf == 0.0


def test_encoder_is_float32_even_if_checkpoint_is_half(tiny_base, tmp_path):
    """Regression: newer transformers loads some checkpoints in fp16, which gave NaN loss on the server."""
    from transformers import BertModel
    from reviewqa.aspect_model import new_model
    base, _ = tiny_base
    half = str(tmp_path / "half")
    import shutil
    shutil.copytree(base, half)
    BertModel.from_pretrained(half).half().save_pretrained(half)
    model, _ = new_model(half, 16, "cpu")
    assert all(p.dtype == torch.float32 for p in model.parameters())
