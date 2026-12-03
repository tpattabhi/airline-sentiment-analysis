"""Text cleaning for the classical (TF-IDF) models and light normalization for the transformer models.

Two levels:

* ``normalize`` (used by every model): decode HTML entities (``&amp;`` → ``&``), replace URLs with
  ``http`` and user mentions with ``@user``. Masking the mention hides which airline a tweet is
  addressed to, so a model has to judge the words rather than learn each airline's base rate.

* ``TweetPreprocessor`` (classical models only) adds the brief's steps: tokenization, lower-casing,
  punctuation removal, stop-word removal and lemmatization, plus **negation handling**:

  1. contractions are expanded ("didn't" → "did not"), so every negation becomes a separate word;
  2. negation words (not, no, never, …) are **kept** when stop words are removed, although the standard
     NLTK English stop-word list contains them;
  3. optionally, each word that follows a negation, up to the next punctuation mark or "but", gets a
     ``NOT_`` prefix (Pang et al., 2002, adapting Das & Chen), so "not good" yields the feature
     ``NOT_good`` instead of ``good``.

Every step works on one tweet at a time and learns nothing from other tweets, so it cannot leak
information between training and test data. It still sits inside the scikit-learn ``Pipeline`` so that
the whole model is a single object. Results are cached per process because cross-validation transforms
the same tweets many times.
"""
from __future__ import annotations

import html
import re
import string

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer
from nltk.tokenize.casual import EMOTICON_RE
from sklearn.base import BaseEstimator, TransformerMixin

from .config import NLTK_DIR

NLTK_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}

NEGATIONS = frozenset({"not", "no", "never", "nor", "nothing", "nobody", "none", "neither",
                       "nowhere", "cannot", "without"})
SCOPE_END = frozenset(".,!?;:") | {"but", "...", "…"}       # tokens that close a negation scope
KEEP_PUNCT = frozenset({"!", "?"})                           # punctuation kept as sentiment signals

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
CONTRACTIONS = [(re.compile(r"\bwon['’]t\b", re.I), "will not"),
                (re.compile(r"\bcan['’]t\b", re.I), "can not"),
                (re.compile(r"\bain['’]t\b", re.I), "is not"),
                (re.compile(r"n['’]t\b", re.I), " not")]


def ensure_nltk() -> None:
    """Download the NLTK resources into the project's .cache folder if they are missing."""
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    for package, resource in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, download_dir=str(NLTK_DIR), quiet=True)


def normalize(text: str, mask_users: bool = True) -> str:
    """Decode HTML entities, replace URLs with ``http`` and (optionally) mentions with ``@user``."""
    text = html.unescape(text)
    text = URL_RE.sub("http", text)
    if mask_users:
        text = MENTION_RE.sub("@user", text)
    return " ".join(text.split())


def expand_contractions(text: str) -> str:
    """Turn n't-contractions into a separate "not" (won't → will not, can't → can not, didn't → did not)."""
    for pattern, repl in CONTRACTIONS:
        text = pattern.sub(repl, text)
    return text


_TOOLS: dict = {}


def _tools() -> dict:
    """Tokenizer, lemmatizer and stop-word sets, built once per process."""
    if not _TOOLS:
        ensure_nltk()
        stop = frozenset(stopwords.words("english"))
        _TOOLS.update(tokenizer=TweetTokenizer(preserve_case=False, reduce_len=True),
                      lemmatizer=WordNetLemmatizer(), stop_all=stop, stop_keep_neg=stop - NEGATIONS)
    return _TOOLS


def _wordnet_pos(tag: str) -> str:
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[:1], wordnet.NOUN)


def _is_punct(token: str) -> bool:
    return all(ch in string.punctuation or ch in "…“”‘’" for ch in token)


class TweetPreprocessor(BaseEstimator, TransformerMixin):
    """scikit-learn transformer: list of raw tweets → list of cleaned, space-separated token strings.

    Parameters
    ----------
    mask_users : replace @mentions with ``@user`` (default True).
    remove_punct : drop punctuation tokens, except ``!``, ``?`` and emoticons such as ``:)``.
    remove_stopwords : drop English stop words (NLTK list).
    keep_negations : when removing stop words, keep negation words (default True).
    lemmatize : reduce words to their dictionary form with WordNet, using part-of-speech tags.
    mark_negation : prefix words in a negation's scope with ``NOT_``.
    """

    _cache: dict = {}          # shared within a process: (settings, text) -> cleaned text

    def __init__(self, mask_users: bool = True, remove_punct: bool = True, remove_stopwords: bool = True,
                 keep_negations: bool = True, lemmatize: bool = True, mark_negation: bool = True):
        self.mask_users = mask_users
        self.remove_punct = remove_punct
        self.remove_stopwords = remove_stopwords
        self.keep_negations = keep_negations
        self.lemmatize = lemmatize
        self.mark_negation = mark_negation

    def fit(self, X, y=None):          # nothing is learned from the data
        return self

    def transform(self, X):
        key = tuple(self.get_params().values())
        out = []
        for text in X:
            k = (key, text)
            if k not in self._cache:
                self._cache[k] = self._clean(text)
            out.append(self._cache[k])
        return out

    # ------------------------------------------------------------------------------------------
    def _clean(self, text: str) -> str:
        tools = _tools()
        text = expand_contractions(normalize(text, self.mask_users))
        toks = tools["tokenizer"].tokenize(text)
        toks = [t[1:] if t.startswith("#") and len(t) > 1 else t for t in toks]   # #fail -> fail

        if self.lemmatize:
            lemmatizer = tools["lemmatizer"]
            tagged = nltk.pos_tag(toks)
            toks = [lemmatizer.lemmatize(t, _wordnet_pos(tag)) if t.isalpha() else t for t, tag in tagged]

        if self.mark_negation:
            marked, in_scope = [], False
            for t in toks:
                if t in SCOPE_END or _is_punct(t):
                    in_scope = False
                    marked.append(t)
                elif t in NEGATIONS:
                    in_scope = True
                    marked.append(t)
                else:
                    marked.append("NOT_" + t if in_scope else t)
            toks = marked

        if self.remove_punct:
            toks = [t for t in toks
                    if not _is_punct(t) or t in KEEP_PUNCT or EMOTICON_RE.fullmatch(t)]

        if self.remove_stopwords:
            stop = tools["stop_keep_neg"] if self.keep_negations else tools["stop_all"]
            toks = [t for t in toks if t.removeprefix("NOT_") not in stop]

        return " ".join(toks)
