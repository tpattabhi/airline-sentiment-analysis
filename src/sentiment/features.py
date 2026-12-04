"""Feature extraction: TF-IDF vectorizers and frozen sentence embeddings.

TF-IDF (term frequency × inverse document frequency) gives each word or character sequence a weight that
grows with how often it occurs in a tweet and shrinks with how many tweets contain it, so common words
count for little and distinctive ones for more (Sparck Jones, 1972). The
vocabulary and the IDF weights are *learned* from the data, which is why every vectorizer below is
built as a pipeline step and refit inside each cross-validation training fold.

Sentence embeddings come from a pretrained Sentence-BERT model (Reimers & Gurevych, 2019) that is not
trained further here: it maps each tweet to a fixed 384-number vector without seeing our labels or
other tweets, so it cannot leak. Vectors are cached on disk because encoding is the slow part.
"""

from __future__ import annotations

import hashlib

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from .config import CACHE_DIR, SENTENCE_MODEL, SENTENCE_REVISION
from .preprocess import TweetPreprocessor, normalize


def _normalize_lower(texts):
    """Light normalization for the character branch: masking and lower-casing only."""
    return [normalize(t).lower() for t in texts]


def word_tfidf(prep_params: dict | None = None, ngram_range=(1, 2), min_df: int = 2) -> Pipeline:
    """Cleaned text → word (and word-pair) TF-IDF.

    ``token_pattern=r"\\S+"`` keeps every token the preprocessor produced, including ``NOT_`` words,
    ``!``, ``?`` and emoticons, which scikit-learn's default pattern would drop.
    """
    return Pipeline(
        [
            ("prep", TweetPreprocessor(**(prep_params or {}))),
            (
                "tfidf",
                TfidfVectorizer(
                    token_pattern=r"\S+", lowercase=False, ngram_range=ngram_range, min_df=min_df, sublinear_tf=True
                ),
            ),
        ]
    )


def char_tfidf(ngram_range=(2, 5), min_df: int = 2) -> Pipeline:
    """Lightly normalized text → character n-gram TF-IDF (within word boundaries).

    Character n-grams are robust to misspellings, elongations and word forms ("delayed", "delays",
    "delayyy") and keep emoticons and punctuation runs such as "!!!".
    """
    return Pipeline(
        [
            ("norm", FunctionTransformer(_normalize_lower)),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=ngram_range, min_df=min_df, sublinear_tf=True, lowercase=False
                ),
            ),
        ]
    )


def union_tfidf(prep_params: dict | None = None) -> FeatureUnion:
    """Word TF-IDF and character TF-IDF side by side (their columns are concatenated)."""
    return FeatureUnion([("word", word_tfidf(prep_params)), ("char", char_tfidf())])


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Tweets → frozen Sentence-BERT vectors (``all-MiniLM-L6-v2``: 384 dimensions, unit length).

    The model is used as published (no fine-tuning), so ``fit`` does nothing. Each tweet is lightly
    normalized first (``normalize``). Vectors are cached in ``.cache/`` keyed by a hash of the model name
    and the text.
    """

    _memory: dict = {}

    def __init__(self, model_name: str = SENTENCE_MODEL, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size

    @property
    def _cache_file(self):
        tag = hashlib.sha1(self.model_name.encode()).hexdigest()[:10]
        return CACHE_DIR / f"embeddings_{tag}.npz"

    def _load(self):
        if not self._memory and self._cache_file.exists():
            with np.load(self._cache_file, allow_pickle=False) as z:
                self._memory.update(zip(z["texts"].tolist(), z["vectors"]))

    def _save(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        texts = np.array(list(self._memory.keys()))
        vectors = np.stack(list(self._memory.values())).astype(np.float32)
        np.savez(self._cache_file, texts=texts, vectors=vectors)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        self._load()
        texts = [normalize(t) for t in X]
        missing = sorted({t for t in texts if t not in self._memory})
        if missing:
            from sentence_transformers import SentenceTransformer  # imported only when needed

            model = SentenceTransformer(
                self.model_name, device="cpu", revision=SENTENCE_REVISION if self.model_name == SENTENCE_MODEL else None
            )
            vecs = model.encode(
                missing,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            self._memory.update(zip(missing, vecs.astype(np.float32)))
            self._save()
        return np.stack([self._memory[t] for t in texts])
