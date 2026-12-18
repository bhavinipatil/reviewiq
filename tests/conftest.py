import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reviewqa.agent import ProductQAAgent
from reviewqa.cache import SemanticCache
from reviewqa.config import Config
from reviewqa.corpus import Corpus
from reviewqa.embeddings import get_embedder
from reviewqa.llm import build_tiers
from reviewqa.metrics import MetricsLog
from reviewqa.synth import make_synthetic


@pytest.fixture(scope="session")
def synth():
    return make_synthetic(12, (70, 140), seed=3)


@pytest.fixture(scope="session")
def corpus(synth):
    return Corpus(synth.products, synth.reviews, get_embedder("hash"), Config())


@pytest.fixture()
def agent(corpus):
    cache = SemanticCache(corpus.embedder, 0.9, 0.7, corpus_version=corpus.version)
    return ProductQAAgent(corpus, cache, build_tiers(offline=True), metrics=MetricsLog())
