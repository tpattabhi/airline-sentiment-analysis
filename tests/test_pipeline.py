"""Leakage and metric checks for the modelling code (run with ``pytest``)."""
import numpy as np
from sklearn.model_selection import cross_validate

from sentiment.evaluate import bootstrap_ci, classification_metrics, mcnemar, paired_bootstrap
from sentiment.models import cv_splitter, logreg
from sentiment.features import word_tfidf
from sklearn.pipeline import Pipeline

DOCS = ["great flight thanks", "lost my bag again", "flight delayed two hours", "love the crew",
        "worst service ever", "is the flight on time", "thanks for the upgrade", "never flying again",
        "zebra unique heldout", "what time is boarding"]
LABELS = ["positive", "negative", "negative", "positive", "negative", "neutral", "positive", "negative",
          "neutral", "neutral"]


def test_no_leakage_vocabulary_fitted_on_training_fold_only():
    folds = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    pipe = Pipeline([("features", word_tfidf(ngram_range=(1, 1), min_df=1)), ("clf", logreg())])
    res = cross_validate(pipe, DOCS, LABELS, cv=cv_splitter(folds), return_estimator=True,
                         return_indices=True)
    for est, train_idx, test_idx in zip(res["estimator"], res["indices"]["train"], res["indices"]["test"]):
        vocab = set(est.named_steps["features"].named_steps["tfidf"].vocabulary_)
        prep = est.named_steps["features"].named_steps["prep"]
        train_tokens = {t for i in train_idx for t in prep.transform([DOCS[i]])[0].split()}
        assert vocab <= train_tokens                      # nothing learned from the held-out fold
    held_out_only = {"zebra", "unique", "heldout"}
    fold0_model = res["estimator"][1]                     # trained on fold 0 tweets, which include doc 8
    fold1_model = res["estimator"][0]                     # trained on fold 1 tweets, which exclude doc 8
    assert held_out_only <= set(fold0_model.named_steps["features"].named_steps["tfidf"].vocabulary_)
    assert not held_out_only & set(fold1_model.named_steps["features"].named_steps["tfidf"].vocabulary_)


def test_metrics_on_known_example():
    y = ["negative", "negative", "neutral", "positive"]
    p = ["negative", "neutral", "neutral", "positive"]
    m = classification_metrics(y, p)
    assert m["accuracy"] == 0.75
    assert m["per_class"]["negative"]["recall"] == 0.5
    assert m["per_class"]["neutral"]["precision"] == 0.5
    assert abs(m["macro_f1"] - (2 / 3 + 2 / 3 + 1) / 3) < 1e-12


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    y = rng.choice(["negative", "neutral", "positive"], 300)
    p = np.where(rng.random(300) < 0.8, y, "neutral")
    est, lo, hi = bootstrap_ci(y, p, n_boot=200)
    assert lo <= est <= hi


def test_paired_comparison_and_mcnemar():
    y = np.array(["negative"] * 10)
    a = np.array(["negative"] * 10)
    b = np.array(["negative"] * 5 + ["neutral"] * 5)
    assert paired_bootstrap(y, a, a, n_boot=50)["diff"] == 0
    res = mcnemar(y, a, b)
    assert res["a_right_b_wrong"] == 5 and res["a_wrong_b_right"] == 0
    assert abs(res["p_value"] - 0.0625) < 1e-9          # exact two-sided binomial, 5 of 5 discordant
