"""Candidate models and their hyperparameter grids.

Every model is a single scikit-learn ``Pipeline`` (features → classifier), so ``GridSearchCV`` refits the
TF-IDF vocabulary and IDF weights inside each training fold and scores on the held-out fold. All models
use the same five predefined folds (``cv_splitter``) and the same score (macro-F1), which keeps the
comparison consistent.

What each classifier optimizes (Week 7):
* Naive Bayes: no iterative optimization; class-conditional word weights are smoothed relative
  frequencies, computed in closed form.
* Logistic regression: minimizes the multinomial cross-entropy (log loss) plus an L2 penalty, a convex
  problem solved with L-BFGS (a quasi-Newton method); any local minimum is the global one.
* Linear SVM: minimizes the squared hinge loss plus an L2 penalty (one-vs-rest), also convex, solved by
  coordinate descent in liblinear.
* DistilBERT (``scripts/finetune_distilbert.py``): minimizes cross-entropy over 66 million weights, a
  non-convex problem, with mini-batch AdamW; there is no guarantee of a global minimum.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from .config import SEED
from .features import SentenceEmbedder, char_tfidf, union_tfidf, word_tfidf


def cv_splitter(cv_fold: np.ndarray) -> PredefinedSplit:
    """The five fixed training folds (from ``data.make_splits``), shared by every model."""
    return PredefinedSplit(np.asarray(cv_fold))


def logreg(C: float = 1.0, class_weight=None) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight=class_weight, max_iter=5000, random_state=SEED)


def model_grids(prep_params: dict | None = None) -> dict[str, tuple[Pipeline, list[dict]]]:
    """Return ``{name: (pipeline, param_grid)}`` for the five classical models."""
    features = {"word": word_tfidf(prep_params), "char": char_tfidf(), "word+char": union_tfidf(prep_params)}
    balanced = [None, "balanced"]
    return {
        "Naive Bayes": (
            Pipeline([("features", word_tfidf(prep_params)), ("clf", ComplementNB())]),
            [
                {
                    "features__tfidf__ngram_range": [(1, 1), (1, 2)],
                    "clf": [MultinomialNB(), ComplementNB()],
                    "clf__alpha": [0.03, 0.1, 0.3, 1.0],
                }
            ],
        ),
        "Logistic regression": (
            Pipeline([("features", features["word"]), ("clf", logreg())]),
            [{"features": list(features.values()), "clf__C": [0.5, 1, 2, 4, 8, 16], "clf__class_weight": balanced}],
        ),
        "Linear SVM": (
            Pipeline([("features", features["word"]), ("clf", LinearSVC(random_state=SEED, max_iter=20000))]),
            [{"features": list(features.values()), "clf__C": [0.03, 0.1, 0.3, 1.0], "clf__class_weight": balanced}],
        ),
        "LSA + logistic regression": (
            Pipeline(
                [
                    ("features", word_tfidf(prep_params)),
                    ("svd", TruncatedSVD(n_components=300, random_state=SEED)),
                    ("norm", Normalizer()),
                    ("clf", logreg()),
                ]
            ),
            [{"svd__n_components": [100, 300], "clf__C": [1, 4, 16], "clf__class_weight": balanced}],
        ),
        "Sentence embeddings + logistic regression": (
            Pipeline([("features", SentenceEmbedder()), ("clf", logreg())]),
            [{"clf__C": [0.1, 0.3, 1, 3, 10, 30], "clf__class_weight": balanced}],
        ),
    }


def feature_name(features) -> str:
    """Readable name of a fitted or unfitted feature step (for tables)."""
    if hasattr(features, "transformer_list"):
        return "word+char"
    if isinstance(features, SentenceEmbedder):
        return "sentence embeddings"
    if isinstance(features, Pipeline) and "prep" in features.named_steps:
        return "word"
    return "char"


def scores(model, X) -> np.ndarray:
    """Per-class scores for ROC / precision-recall curves: probabilities if available, else margins."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    return model.decision_function(X)
