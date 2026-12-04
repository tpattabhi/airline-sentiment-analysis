# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Sentiment Analysis for Customer Feedback: US Airline Tweets
#
# **Question.** How accurately can positive, negative and neutral customer feedback be told apart
# automatically, which text representation and model do it best, and what can an airline's customer-care
# team do with the result?
#
# **Data.** Twitter US Airline Sentiment (Figure Eight / CrowdFlower, via Kaggle; CC BY-NC-SA 4.0):
# 14,640 tweets addressed to six US airlines in February 2015, each labeled negative, neutral or positive
# by crowd annotators. The file is in `data/Tweets.csv` (see `data/README.md`).
#
# **Design.**
# * One row per tweet after removing duplicate copies; every raw row is accounted for (Section 2).
# * Stratified 80/20 train/test split, grouped so that identical texts never straddle the split. The test
#   set is used **once**, in Section 6, after every model and preprocessing choice has been made.
# * All choices (preprocessing variant, features, hyperparameters) are made by 5-fold cross-validation on
#   the training set with **macro-F1** as the score. Every learned step (TF-IDF vocabulary and weights,
#   SVD) is inside a scikit-learn `Pipeline`, so it is refit within each training fold.
# * Models: Naive Bayes, logistic regression and linear SVM on TF-IDF; LSA (truncated SVD) +
#   logistic regression; frozen sentence embeddings + logistic regression; fine-tuned DistilBERT (trained
#   by `scripts/finetune_distilbert.py`; its saved outputs are loaded in Section 6).
#
# **Running.** From the repository root: `jupyter nbconvert --to notebook --execute --inplace
# notebooks/sentiment_analysis.ipynb` (about 25 minutes on a laptop CPU). Every number quoted in the
# paper is written to `results/results.json`; figures go to `figures/`.
#
# Sections:
# 1. Setup
# 2. Data collection and audit
# 3. Preprocessing (with a cross-validated comparison of cleaning choices)
# 4. Feature extraction and the feature space
# 5. Model development (cross-validated tuning)
# 6. Test-set evaluation
# 7. Statistical comparison of models
# 8. Training behavior (what each model optimizes)
# 9. Error analysis and interpretation
# 10. Robustness checks
# 11. Business analysis
# 12. Save results

# %% [markdown]
# ## 1. Setup

# %%
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":                   # executed from notebooks/ (Jupyter default)
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from sentiment import evaluate as ev
from sentiment import plots
from sentiment.config import FIGURES_DIR, LABELS, RESULTS_DIR, SEED
from sentiment.data import describe, load_analysis_data, sha256, text_groups
from sentiment.features import SentenceEmbedder, char_tfidf, union_tfidf, word_tfidf
from sentiment.models import cv_splitter, feature_name, logreg, model_grids, scores
from sentiment.preprocess import NEGATIONS, TweetPreprocessor, ensure_nltk, normalize

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160, "display.max_colwidth", 120)
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
N_JOBS = int(os.environ.get("N_JOBS", "-1"))   # parallel CV fits; set N_JOBS=1 on small machines
np.random.seed(SEED)
ensure_nltk()
RESULTS = {}                                   # everything the paper quotes; saved in Section 12
T0 = time.time()

RESULTS["environment"] = {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                          "pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                          "seed": SEED}
RESULTS["environment"]


# %%
def r4(x):
    """Round floats (also inside dicts/lists) for compact JSON."""
    if isinstance(x, dict):
        return {str(k): r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, (np.floating, float)):
        if np.isnan(x):
            return None                                          # NaN -> null (valid JSON)
        return float(f"{x:.4g}") if 0 < abs(x) < 1e-3 else round(float(x), 4)   # keep small values (e.g. lr 3e-5)
    if isinstance(x, np.integer):
        return int(x)
    return x


# %% [markdown]
# ## 2. Data collection and audit
#
# The file is checked against its published SHA-256 before anything else. Rows that repeat a `tweet_id`
# are resolved (`sentiment.data.clean`): if the copies disagree on the label, all copies are removed; if they
# agree, one copy is kept. The accounting table below reconciles to the 14,640 raw rows.

# %%
df, accounting, raw = load_analysis_data()
print("SHA-256:", sha256(ROOT / "data" / "Tweets.csv"))
print("Raw shape:", raw.shape)
accounting

# %% [markdown]
# **A labeling error in the airline column.** Tweets whose `airline` value is "Delta" are addressed to
# @JetBlue, not @Delta. They are relabeled JetBlue for every per-airline summary.

# %%
raw_delta = raw[raw.airline == "Delta"]
airline_check = {
    "rows_labeled_delta": int(len(raw_delta)),
    "mention_jetblue": int(raw_delta.text.str.contains("@jetblue", case=False).sum()),
    "mention_delta": int(raw_delta.text.str.contains(r"@delta", case=False).sum()),
}
airline_check

# %%
summary = describe(df)
gold = raw.airline_sentiment_gold.notna().sum()
summary["gold_labels_raw"] = int(gold)
summary["retweets_raw"] = int(raw.text.str.startswith("RT ").sum())
summary["distinct_text_groups"] = int(len(np.unique(text_groups(df.text))))
summary["gold_reasons_raw"] = int(raw.negativereason_gold.notna().sum())
summary["text_length_chars_range"] = [int(df.text.str.len().min()), int(df.text.str.len().max())]
summary["confidence_min"] = float(df.airline_sentiment_confidence.min())
# Negations written without an apostrophe ("dont", "cant") are not expanded or marked (a limitation in the paper).
no_apos = r"\b(?:dont|cant|didnt|doesnt|isnt|wasnt|wont|wouldnt|couldnt|shouldnt|arent|werent|havent|hasnt|hadnt|aint)\b"
summary["negations_without_apostrophe_raw"] = int(raw.text.str.contains(no_apos, case=False, regex=True).sum())
# Repeated tweet_ids (rows involved, their airlines and dates) for the audit in Section 2.2 of the paper.
rep_rows = raw[raw.tweet_id.duplicated(keep=False)]
summary["repeated_id_rows"] = {"rows": int(len(rep_rows)), "airlines": rep_rows.airline.value_counts().to_dict(),
                               "dates": sorted(rep_rows.tweet_created.dt.strftime("%Y-%m-%d").unique().tolist())}
# Sentiment mix by airline (Table 3 of the paper).
summary["sentiment_mix_by_airline"] = (pd.crosstab(df.airline, df.airline_sentiment, normalize="index")
                                       [LABELS].round(4).to_dict("index"))
RESULTS["data"] = r4({"accounting": accounting.to_dict("records"), "airline_check": airline_check, **summary})
pd.Series({k: v for k, v in summary.items() if not isinstance(v, dict)})

# %%
pd.DataFrame({"tweets": summary["label_counts"], "share": summary["label_shares"]})

# %%
fig = plots.data_overview(df)
plots.save(fig, FIGURES_DIR / "fig1_data_overview.png")
fig

# %% [markdown]
# ### Train/test split
#
# The split is stratified by label and grouped by normalized text (`StratifiedGroupKFold`), so the class
# mix is the same in both parts and a model is never tested on a text it saw word-for-word in training
# (for example "@AmericanAir thanks!" posted by many customers).

# %%
train, test = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
X_train, y_train = train.text.tolist(), train.airline_sentiment.to_numpy()
X_test, y_test = test.text.tolist(), test.airline_sentiment.to_numpy()
CV = cv_splitter(train.cv_fold)
split_table = pd.crosstab(df.split, df.airline_sentiment, margins=True).reindex(columns=LABELS + ["All"])
grp = pd.Series(text_groups(df.text), index=df.index)
overlap = set(grp[df.split == "train"]) & set(grp[df.split == "test"])
RESULTS["split"] = {"n_train": len(train), "n_test": len(test), "test_share": round(len(test) / len(df), 4),
                    "counts": split_table.to_dict(), "text_groups_in_both": len(overlap),
                    "cv_fold_sizes": train.cv_fold.value_counts().sort_index().tolist()}
print("Text groups in both train and test:", len(overlap))
split_table

# %% [markdown]
# ## 3. Preprocessing
#
# `sentiment.preprocess` implements the brief's steps (tokenization, lower-casing, punctuation removal,
# stop-word removal, lemmatization) and three negation safeguards: contractions are expanded ("didn't"
# → "did not"), negation words are kept when stop words are removed, and words inside a negation's scope
# get a `NOT_` prefix. The table shows each step on example tweets.

# %%
examples = [
    "@united the service was not good, but the crew was great!",
    "@SouthwestAir I didn't get my bags... AGAIN. #fail http://t.co/xyz",
    "@JetBlue thanks for the upgrade :) flights were sooooo smooth",
]
steps = {
    "normalized": dict(remove_punct=False, remove_stopwords=False, lemmatize=False, mark_negation=False),
    "+ punctuation removed": dict(remove_punct=True, remove_stopwords=False, lemmatize=False, mark_negation=False),
    "+ stop words removed (standard list)": dict(remove_punct=True, remove_stopwords=True, keep_negations=False,
                                                 lemmatize=False, mark_negation=False),
    "+ stop words removed (negations kept)": dict(remove_punct=True, remove_stopwords=True, lemmatize=False,
                                                  mark_negation=False),
    "+ lemmatized": dict(remove_punct=True, remove_stopwords=True, lemmatize=True, mark_negation=False),
    "+ negation marked": dict(remove_punct=True, remove_stopwords=True, lemmatize=True, mark_negation=True),
}
example_rows = [{"step": "raw tweet", **{f"example {i + 1}": t for i, t in enumerate(examples)}}]
for name, params in steps.items():
    out = TweetPreprocessor(**params).transform(examples)
    example_rows.append({"step": name, **{f"example {i + 1}": t for i, t in enumerate(out)}})
example_table = pd.DataFrame(example_rows)
RESULTS["preprocessing_examples"] = example_table.to_dict("records")
example_table

# %% [markdown]
# ### Which cleaning steps help? A cross-validated comparison
#
# Each variant feeds the same model (word 1–2-gram TF-IDF + logistic regression, with `C` and class
# weighting tuned) and is scored by 5-fold CV macro-F1 on the training set only. The variant with the
# highest mean is used for every word-level TF-IDF model that follows. The first row uses
# scikit-learn's default tokenizer on the raw text, a no-cleaning baseline.

# %%
FULL = dict(mask_users=True, remove_punct=True, remove_stopwords=True, keep_negations=True,
            lemmatize=True, mark_negation=True)
VARIANTS = {
    "Raw text, default tokenizer (no cleaning)": None,
    "Normalized and tokenized only": dict(FULL, remove_punct=False, remove_stopwords=False, lemmatize=False,
                                          mark_negation=False),
    "Brief's steps, standard stop-word list (negations removed)": dict(FULL, keep_negations=False,
                                                                       mark_negation=False),
    "Brief's steps, negations kept": dict(FULL, mark_negation=False),
    "Brief's steps, negations kept and marked (full)": FULL,
    "Full without stop-word removal": dict(FULL, remove_stopwords=False),
    "Full without lemmatization": dict(FULL, lemmatize=False),
    "Full without punctuation removal": dict(FULL, remove_punct=False),
    "Full without stop-word removal or lemmatization": dict(FULL, remove_stopwords=False, lemmatize=False),
    "Full, airline handles not masked": dict(FULL, mask_users=False),
}
ABLATION_GRID = {"clf__C": [1, 2, 4, 8, 16], "clf__class_weight": [None, "balanced"]}


def fold_scores(cv_results, index, prefix="test"):
    return [cv_results[f"split{k}_{prefix}_score"][index] for k in range(CV.get_n_splits())]


ablation_rows = []
for name, params in VARIANTS.items():
    t = time.time()
    if params is None:
        feats = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    else:
        feats = word_tfidf(params)
    gs = GridSearchCV(Pipeline([("features", feats), ("clf", logreg())]), ABLATION_GRID, scoring="f1_macro",
                      cv=CV, n_jobs=N_JOBS)
    gs.fit(X_train, y_train)
    i = gs.best_index_
    ablation_rows.append({"variant": name, "mean": gs.cv_results_["mean_test_score"][i],
                          "std": gs.cv_results_["std_test_score"][i], "folds": fold_scores(gs.cv_results_, i),
                          "best_C": gs.best_params_["clf__C"],
                          "best_class_weight": gs.best_params_["clf__class_weight"], "seconds": time.time() - t})
ablation = pd.DataFrame(ablation_rows)
# Choose among the variants that mask airline handles (the unmasked row is a robustness check, Section 10).
candidates = ablation[ablation.variant != "Full, airline handles not masked"]
CHOSEN_VARIANT = candidates.loc[candidates["mean"].idxmax(), "variant"]
PREP = VARIANTS[CHOSEN_VARIANT]
ablation["chosen"] = ablation.variant == CHOSEN_VARIANT
final_out = TweetPreprocessor(**PREP).transform(examples)
RESULTS["preprocessing_examples"].append({"step": "final pipeline (chosen variant)",
                                          **{f"example {i + 1}": t for i, t in enumerate(final_out)}})
print("Chosen preprocessing:", CHOSEN_VARIANT, PREP)
ablation.drop(columns="folds")

# %%
fig = plots.ablation(ablation)
plots.save(fig, FIGURES_DIR / "fig2_preprocessing_ablation.png")
fig


# %% [markdown]
# The fold scores are paired (every variant uses the same five folds), so differences are judged against
# the fold-to-fold spread of the *difference*, not of each variant separately.

# %%
def paired_fold_diff(a, b):
    d = np.array(ablation.set_index("variant").loc[a, "folds"]) - np.array(ablation.set_index("variant").loc[b, "folds"])
    return {"a": a, "b": b, "mean_diff": d.mean(), "sd_diff": d.std(ddof=1), "folds_a_better": int((d > 0).sum())}


ablation_contrasts = pd.DataFrame([
    paired_fold_diff("Brief's steps, negations kept", "Brief's steps, standard stop-word list (negations removed)"),
    paired_fold_diff("Brief's steps, negations kept and marked (full)", "Brief's steps, negations kept"),
    paired_fold_diff("Full without stop-word removal", "Brief's steps, negations kept and marked (full)"),
    paired_fold_diff("Full without lemmatization", "Brief's steps, negations kept and marked (full)"),
    paired_fold_diff(CHOSEN_VARIANT, "Raw text, default tokenizer (no cleaning)"),
])
RESULTS["ablation"] = r4({"table": ablation.drop(columns="seconds").to_dict("records"),
                          "contrasts": ablation_contrasts.to_dict("records"),
                          "chosen_variant": CHOSEN_VARIANT, "chosen_params": PREP})
ablation_contrasts

# %% [markdown]
# ## 4. Feature extraction and the feature space
#
# Three representations are compared: word TF-IDF on the cleaned text (1–2-grams), character TF-IDF on
# lightly normalized text (2–5-character sequences within word boundaries), and frozen 384-dimensional
# sentence embeddings (`all-MiniLM-L6-v2`). The descriptive statistics below are computed on the training
# set only.

# %%
word_vec = word_tfidf(PREP).fit(X_train)
Xw = word_vec.transform(X_train)
char_vec = char_tfidf().fit(X_train)
Xc = char_vec.transform(X_train)
vocab = word_vec.named_steps["tfidf"].vocabulary_
feature_stats = {
    "word_features": Xw.shape[1], "word_unigrams": sum(" " not in t for t in vocab),
    "word_bigrams": sum(" " in t for t in vocab), "word_nonzero_per_tweet": Xw.getnnz(axis=1).mean(),
    "word_density": Xw.nnz / (Xw.shape[0] * Xw.shape[1]),
    "char_features": Xc.shape[1], "char_nonzero_per_tweet": Xc.getnnz(axis=1).mean(),
    "char_density": Xc.nnz / (Xc.shape[0] * Xc.shape[1]),
    "not_features": sum(t.startswith("NOT_") or " NOT_" in t for t in vocab),
    "n_train": Xw.shape[0],
}
pd.Series(feature_stats)

# %% [markdown]
# With far more features than tweets (p > n), the problem is high-dimensional (Week 6): the models rely on
# L2 regularization, and a low-rank projection (latent semantic analysis, LSA: truncated SVD of the TF-IDF
# matrix) shows how much of the variation a few hundred directions capture.

# %%
svd = TruncatedSVD(n_components=300, random_state=SEED).fit(Xw)
cum_var = np.cumsum(svd.explained_variance_ratio_)
svd_xy = svd.transform(Xw)[:, :2]
t = time.time()
emb = SentenceEmbedder().transform(X_train)
emb_seconds = time.time() - t
emb_pca = PCA(n_components=50, random_state=SEED).fit(emb)
emb_xy = emb_pca.transform(emb)[:, :2]
feature_stats.update({"svd_var_100": cum_var[99], "svd_var_300": cum_var[299],
                      "embedding_dim": emb.shape[1], "embedding_pca_var_2": emb_pca.explained_variance_ratio_[:2].sum(),
                      "embedding_pca_var_50": emb_pca.explained_variance_ratio_.sum(),
                      "embedding_seconds_train": emb_seconds})
RESULTS["features"] = r4(feature_stats)
fig = plots.feature_space(svd_xy, y_train, cum_var, emb_xy, y_train, Xw.shape[1], feature_stats["word_density"])
plots.save(fig, FIGURES_DIR / "fig3_feature_space.png")
fig

# %% [markdown]
# ## 5. Model development
#
# Each model's hyperparameters are tuned by `GridSearchCV` over the same five folds with macro-F1. The
# feature set (word, character or both) is itself a hyperparameter for logistic regression and the SVM.
# `return_train_score=True` records the training-fold score too, so over-fitting is visible.

# %%
grids = model_grids(PREP)
searches, cv_rows = {}, []
for name, (pipe, grid) in grids.items():
    t = time.time()
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=CV, n_jobs=N_JOBS, return_train_score=True,
                      error_score="raise")
    gs.fit(X_train, y_train)
    searches[name] = gs
    i = gs.best_index_
    params = {k: (feature_name(v) if k == "features" else (type(v).__name__ if k == "clf" else v))
              for k, v in gs.best_params_.items()}
    cv_rows.append({"model": name, "mean": gs.cv_results_["mean_test_score"][i],
                    "std": gs.cv_results_["std_test_score"][i], "folds": fold_scores(gs.cv_results_, i),
                    "train_mean": gs.cv_results_["mean_train_score"][i], "best_params": params,
                    "n_candidates": len(gs.cv_results_["params"]), "search_seconds": time.time() - t,
                    "refit_seconds": gs.refit_time_})
    print(f"{name}: CV macro-F1 {cv_rows[-1]['mean']:.4f} ± {cv_rows[-1]['std']:.4f}  {params}  "
          f"({time.time() - t:.0f}s)")
cv_table = pd.DataFrame(cv_rows)
cv_table.drop(columns="folds")

# %% [markdown]
# The best classical model is the one with the highest **cross-validated** macro-F1; the test set plays no
# part in this choice.

# %%
BEST_CLASSICAL = cv_table.loc[cv_table["mean"].idxmax(), "model"]
print("Best classical model by CV:", BEST_CLASSICAL)
# Best CV score per feature set for the two linear models (e.g. a word-only SVM, comparable with Naive Bayes).
by_features = {}
for name in ("Logistic regression", "Linear SVM"):
    r = pd.DataFrame(searches[name].cv_results_)
    r["feat"] = r.param_features.map(feature_name)
    best_rows = r.loc[r.groupby("feat").mean_test_score.idxmax()]
    by_features[name] = {f: {"mean": float(row.mean_test_score), "std": float(row.std_test_score),
                             "C": float(row.param_clf__C), "class_weight": str(row.param_clf__class_weight)}
                         for f, row in best_rows.set_index("feat").iterrows()}
RESULTS["cv"] = r4({"table": cv_table.to_dict("records"), "best_classical": BEST_CLASSICAL,
                    "best_by_feature_set": by_features,
                    "note": "SDs are population SDs across the five folds (scikit-learn std_test_score)"})
by_features

# %% [markdown]
# ## 6. Test-set evaluation
#
# Each tuned model was refit on the whole training set by `GridSearchCV`; here it predicts the 2,894 test
# tweets once. DistilBERT's test predictions come from `scripts/finetune_distilbert.py`
# (`results/distilbert/`), which used the same split.

# %%
DB_DIR = RESULTS_DIR / "distilbert"
db_summary = json.loads((DB_DIR / "summary.json").read_text())
db_pred = pd.read_csv(DB_DIR / "test_predictions.csv")
assert (db_pred.tweet_id.to_numpy() == test.tweet_id.to_numpy()).all(), "DistilBERT predictions are out of order"

preds, score_mats = {}, {}
for name, gs in searches.items():
    preds[name] = gs.predict(X_test)
    score_mats[name] = scores(gs.best_estimator_, X_test)
preds["DistilBERT (fine-tuned)"] = db_pred.pred.to_numpy()
score_mats["DistilBERT (fine-tuned)"] = db_pred[[f"p_{c}" for c in LABELS]].to_numpy()

test_rows, per_class_rows = [], []
for name, p in preds.items():
    m = ev.classification_metrics(y_test, p)
    f1, lo, hi = ev.bootstrap_ci(y_test, p)
    acc, alo, ahi = ev.bootstrap_ci(y_test, p, metric=lambda a, b: float(np.mean(a == b)))
    curves = ev.one_vs_rest_curves(y_test, score_mats[name])
    test_rows.append({"model": name, "accuracy": m["accuracy"], "acc_lo": alo, "acc_hi": ahi,
                      "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                      "f1": f1, "lo": lo, "hi": hi, "weighted_f1": m["weighted_f1"],
                      "mean_roc_auc": np.mean([curves[c]["roc_auc"] for c in LABELS]),
                      **{f"roc_auc_{c}": curves[c]["roc_auc"] for c in LABELS},
                      **{f"ap_{c}": curves[c]["average_precision"] for c in LABELS}})
    for c in LABELS:
        per_class_rows.append({"model": name, "class": c, **m["per_class"][c]})
test_table = pd.DataFrame(test_rows)
per_class = pd.DataFrame(per_class_rows)
test_table.round(4)

# %%
per_class.pivot(index="model", columns="class", values=["precision", "recall", "f1"]).round(3)

# %%
cv_plot = cv_table[["model", "folds", "mean", "std"]]
fig = plots.model_comparison(cv_plot, test_table[["model", "f1", "lo", "hi"]])
plots.save(fig, FIGURES_DIR / "fig4_model_comparison.png")
fig

# %%
CM_MODELS = ["Naive Bayes", BEST_CLASSICAL, "DistilBERT (fine-tuned)"]
mats = {name: ev.confusion(y_test, preds[name]) for name in dict.fromkeys(CM_MODELS)}
fig = plots.confusion_matrices(mats)
plots.save(fig, FIGURES_DIR / "fig5_confusion_matrices.png")
fig

# %%
curves = {name: ev.one_vs_rest_curves(y_test, score_mats[name]) for name in dict.fromkeys(CM_MODELS)}
fig = plots.roc_pr(curves, {})
plots.save(fig, FIGURES_DIR / "fig6_roc_curves.png")
fig

# %%
RESULTS["test"] = r4({"table": test_table.to_dict("records"), "per_class": per_class.to_dict("records"),
                      "confusion": {k: v.tolist() for k, v in mats.items()}, "labels": LABELS,
                      "distilbert_summary": db_summary})

# %% [markdown]
# ## 7. Statistical comparison of models
#
# Differences on one test set of 2,894 tweets carry sampling noise. Two paired tests are used, both
# comparing models on the *same* tweets: a paired bootstrap of the macro-F1 difference (2,000 resamples)
# and McNemar's exact test on the tweets where exactly one of the two models is right.

# %%
pairs = [("DistilBERT (fine-tuned)", BEST_CLASSICAL), (BEST_CLASSICAL, "Naive Bayes"),
         ("Logistic regression", "Linear SVM"),
         ("Sentence embeddings + logistic regression", BEST_CLASSICAL),
         ("DistilBERT (fine-tuned)", "Sentence embeddings + logistic regression")]
comp_rows = []
for a, b in pairs:
    if a == b:
        continue
    pb = ev.paired_bootstrap(y_test, preds[a], preds[b])
    mc = ev.mcnemar(y_test, preds[a], preds[b])
    comp_rows.append({"model_a": a, "model_b": b, "macro_f1_diff": pb["diff"], "ci_low": pb["ci_low"],
                      "ci_high": pb["ci_high"], "a_right_b_wrong": mc["a_right_b_wrong"],
                      "a_wrong_b_right": mc["a_wrong_b_right"], "mcnemar_p": mc["p_value"]})
comparisons = pd.DataFrame(comp_rows)
RESULTS["comparisons"] = r4(comparisons.to_dict("records"))
comparisons.round(4)

# %% [markdown]
# ## 8. Training behavior: what each model optimizes (Week 7)
#
# Logistic regression and the linear SVM minimize convex objectives (regularized log loss and squared
# hinge loss), so the solver's answer does not depend on where it starts; DistilBERT minimizes a
# non-convex cross-entropy over about 66 million weights with mini-batch AdamW. Panel C traces the logistic
# regression's training and validation macro-F1 as the L2 penalty weakens (larger C), for its chosen
# feature set and class weighting.

# %%
lr_gs = searches["Logistic regression"]
res = pd.DataFrame(lr_gs.cv_results_)
best = lr_gs.best_params_
mask = (res.param_features.map(feature_name) == feature_name(best["features"])) & \
       (res.param_clf__class_weight.astype(str) == str(best["clf__class_weight"]))
lr_gap = res[mask].sort_values("param_clf__C")
lr_gap = pd.DataFrame({"C": lr_gap.param_clf__C.astype(float), "train": lr_gap.mean_train_score,
                       "val": lr_gap.mean_test_score})
db_epochs = pd.read_csv(DB_DIR / "history_epochs.csv")
db_steps = pd.read_csv(DB_DIR / "history_steps.csv")
fig = plots.training_curves(db_steps, db_epochs, lr_gap)
plots.save(fig, FIGURES_DIR / "fig7_training_behavior.png")
lr_best = lr_gs.best_estimator_.named_steps["clf"]
RESULTS["training"] = r4({"lr_gap": lr_gap.to_dict("records"), "lr_iterations": int(np.max(lr_best.n_iter_)),
                          "distilbert_epochs": db_epochs.to_dict("records")})
fig

# %%
db_epochs

# %% [markdown]
# ## 9. Error analysis and interpretation
#
# ### Which words drive the logistic regression?
# Coefficients of the word-level logistic regression (refit on the training set with the chosen
# preprocessing and its tuned C) show the evidence the model uses for each class.

# %%
best_word_row = res[res.param_features.map(feature_name) == "word"].sort_values("mean_test_score").iloc[-1]
WORD_LR = {"C": float(best_word_row.param_clf__C), "class_weight": best_word_row.param_clf__class_weight}
lr_word = Pipeline([("features", word_tfidf(PREP)), ("clf", logreg(**WORD_LR))]).fit(X_train, y_train)
names = lr_word.named_steps["features"].named_steps["tfidf"].get_feature_names_out()
coef = lr_word.named_steps["clf"].coef_
coefs = {c: pd.Series(coef[i], index=names) for i, c in enumerate(lr_word.named_steps["clf"].classes_)}
fig = plots.top_features(coefs)
plots.save(fig, FIGURES_DIR / "fig10_top_features.png")
RESULTS["top_features"] = {"word_lr_params": r4(WORD_LR),
                           **{c: r4(s.sort_values().tail(15)[::-1].to_dict()) for c, s in coefs.items()}}
fig

# %% [markdown]
# ### Negation: does marking help on tweets that contain a negation?
# The same model is fit with and without negation marking, and both are scored on the test tweets that
# contain a negation word. This is analysis of the final models, not a choice: nothing is changed based
# on it.

# %%
def has_negation(text):
    toks = TweetPreprocessor(remove_punct=False, remove_stopwords=False, lemmatize=False,
                             mark_negation=False).transform([text])[0].split()
    return any(t in NEGATIONS for t in toks)


neg_mask = np.array([has_negation(t) for t in X_test])
neg_rows = []
for label, params in (("with negation marking", dict(PREP, mark_negation=True)),
                      ("without negation marking", dict(PREP, mark_negation=False))):
    m = Pipeline([("features", word_tfidf(params)), ("clf", logreg(**WORD_LR))]).fit(X_train, y_train)
    p = m.predict(X_test)
    neg_rows.append({"model": f"word LR {label}", "macro_f1_negation_tweets": ev.macro_f1(y_test[neg_mask], p[neg_mask]),
                     "macro_f1_other_tweets": ev.macro_f1(y_test[~neg_mask], p[~neg_mask]),
                     "macro_f1_all": ev.macro_f1(y_test, p)})
neg_table = pd.DataFrame(neg_rows)
RESULTS["negation"] = r4({"n_test_with_negation": int(neg_mask.sum()), "share": float(neg_mask.mean()),
                          "label_mix_negation": pd.Series(y_test[neg_mask]).value_counts(normalize=True).to_dict(),
                          "table": neg_table.to_dict("records")})
print(f"Test tweets containing a negation: {neg_mask.sum()} ({neg_mask.mean():.1%})")
neg_table.round(4)

# %% [markdown]
# ### Where do the best models go wrong?

# %%
best_p, db_p = preds[BEST_CLASSICAL], preds["DistilBERT (fine-tuned)"]
errors = test.assign(true=y_test, best_classical=best_p, distilbert=db_p)
pair_counts = (errors[errors.true != errors.distilbert].groupby(["true", "distilbert"]).size()
               .rename("n").reset_index().sort_values("n", ascending=False))
both_wrong = errors[(errors.true != errors.best_classical) & (errors.true != errors.distilbert)]
RESULTS["errors"] = r4({"distilbert_error_pairs": pair_counts.to_dict("records"),
                        "both_wrong": int(len(both_wrong)),
                        "distilbert_wrong": int((errors.true != errors.distilbert).sum()),
                        "best_classical_wrong": int((errors.true != errors.best_classical).sum()),
                        "both_wrong_low_confidence_share": float((both_wrong.airline_sentiment_confidence < 1).mean()),
                        "all_test_low_confidence_share": float((test.airline_sentiment_confidence < 1).mean())})
pair_counts

# %%
pd.set_option("display.max_colwidth", 160)
both_wrong.sample(12, random_state=SEED)[["text", "true", "best_classical", "distilbert",
                                          "airline_sentiment_confidence"]]

# %% [markdown]
# ## 10. Robustness checks
#
# 1. **Label confidence.** Test performance on tweets where all annotators agreed (confidence = 1) versus the
#    rest.
# 2. **Airline handles.** CV macro-F1 with handles left unmasked (from Section 3).
# 3. **Per airline.** Test macro-F1 for each airline.
# 4. **Learning curve.** Validation macro-F1 as the number of training tweets grows (CV within the training
#    set).

# %%
conf = test.airline_sentiment_confidence.to_numpy() == 1
conf_rows = []
for name in dict.fromkeys(CM_MODELS):
    p = preds[name]
    conf_rows.append({"model": name, "confidence_1": ev.macro_f1(y_test[conf], p[conf]),
                      "confidence_below_1": ev.macro_f1(y_test[~conf], p[~conf])})
conf_table = pd.DataFrame(conf_rows)
air_rows = []
for a, g in test.groupby("airline"):
    idx = g.index.to_numpy()
    air_rows.append({"airline": a, "n": len(g), **{name: ev.macro_f1(y_test[idx], preds[name][idx])
                                                   for name in dict.fromkeys(CM_MODELS)}})
air_table = pd.DataFrame(air_rows)
unmasked = ablation.set_index("variant").loc["Full, airline handles not masked"]
full_row = ablation.set_index("variant").loc["Brief's steps, negations kept and marked (full)"]
print(f"Share of test tweets with full annotator agreement: {conf.mean():.1%}")
conf_table.round(4)

# %%
air_table.round(4)

# %%
lc_models = {
    "Naive Bayes": searches["Naive Bayes"].best_estimator_,
    BEST_CLASSICAL: searches[BEST_CLASSICAL].best_estimator_,
    "Sentence embeddings + logistic regression": searches["Sentence embeddings + logistic regression"].best_estimator_,
}
fractions = [0.05, 0.1, 0.25, 0.5, 1.0]
rng = np.random.default_rng(SEED)
lc_rows = []
for name, est in lc_models.items():
    for frac in fractions:
        fold_f1 = []
        for k in range(CV.get_n_splits()):
            tr_idx = np.flatnonzero(train.cv_fold.to_numpy() != k)
            va_idx = np.flatnonzero(train.cv_fold.to_numpy() == k)
            if frac < 1:
                tr_idx = rng.choice(tr_idx, int(frac * len(tr_idx)), replace=False)
            m = clone(est).fit([X_train[i] for i in tr_idx], y_train[tr_idx])
            fold_f1.append(ev.macro_f1(y_train[va_idx], m.predict([X_train[i] for i in va_idx])))
        lc_rows.append({"model": name, "n": int(frac * np.sum(train.cv_fold.to_numpy() != 0)),
                        "mean": np.mean(fold_f1), "std": np.std(fold_f1, ddof=1)})
lc = pd.DataFrame(lc_rows)
fig = plots.learning_curve(lc)
plots.save(fig, FIGURES_DIR / "fig8_learning_curve.png")
RESULTS["robustness"] = r4({"confidence": conf_table.to_dict("records"), "share_confidence_1": float(conf.mean()),
                            "unmasked_cv": {"mean": unmasked["mean"], "std": unmasked["std"]},
                            "masked_full_cv": {"mean": full_row["mean"], "std": full_row["std"]},
                            "per_airline": air_table.to_dict("records"), "learning_curve": lc.to_dict("records")})
fig

# %% [markdown]
# ## 11. Business analysis
#
# Three uses for a customer-care team: (A) **monitoring**: does the model's estimate of each airline's
# share of negative tweets match the labeled share? (B) **what customers complain about**, from the
# labeled negative reasons (descriptive, not predicted); (C) **triage**: if tweets whose predicted
# probability of being negative exceeds a threshold are routed to an agent, how many true complaints are
# caught (recall) and how many flagged tweets are really negative (precision)?

# %%
REC_MODEL = "DistilBERT (fine-tuned)"
neg_prob = score_mats[REC_MODEL][:, LABELS.index("negative")]
shares = (test.assign(true=y_test == "negative", pred=preds[REC_MODEL] == "negative")
          .groupby("airline")[["true", "pred"]].mean().rename(columns={"true": "true_share", "pred": "pred_share"})
          .sort_values("true_share").reset_index())
reasons = pd.crosstab(df.airline, df.negativereason, normalize="index")
reasons = reasons[reasons.sum().sort_values(ascending=False).index]
reasons = reasons.loc[df[df.airline_sentiment == "negative"].airline.value_counts().index]
thresholds = np.linspace(0.05, 0.95, 91)
is_neg = y_test == "negative"
pr = {"threshold": thresholds,
      "precision": np.array([is_neg[neg_prob >= t].mean() if (neg_prob >= t).any() else np.nan for t in thresholds]),
      "recall": np.array([(is_neg & (neg_prob >= t)).sum() / is_neg.sum() for t in thresholds])}
fig = plots.business(shares, reasons, pr)
plots.save(fig, FIGURES_DIR / "fig9_business.png")
fig

# %%
def queue_at(threshold):
    flag = neg_prob >= threshold
    return {"threshold": threshold, "flagged_share": flag.mean(), "precision": is_neg[flag].mean(),
            "recall": (is_neg & flag).sum() / is_neg.sum()}


queue = pd.DataFrame([queue_at(t) for t in (0.3, 0.5, 0.7, 0.9)])
hi_prec = [t for t, p in zip(thresholds, pr["precision"]) if p >= 0.95]
queue_95 = queue_at(float(min(hi_prec))) if hi_prec else None
top_reasons = df.negativereason.value_counts(normalize=True)
# The same monitoring view for the best classical model, and the overall predicted negative share.
shares_svm = (test.assign(true=y_test == "negative", pred=preds[BEST_CLASSICAL] == "negative")
              .groupby("airline")[["true", "pred"]].mean()
              .rename(columns={"true": "true_share", "pred": "pred_share"}).reset_index())
overall_neg = {"labelled": float(np.mean(y_test == "negative")),
               REC_MODEL: float(np.mean(preds[REC_MODEL] == "negative")),
               BEST_CLASSICAL: float(np.mean(preds[BEST_CLASSICAL] == "negative"))}
RESULTS["business"] = r4({"model": REC_MODEL, "shares": shares.to_dict("records"),
                          "shares_best_classical": {"model": BEST_CLASSICAL, "shares": shares_svm.to_dict("records"),
                                                    "max_abs_share_error": float((shares_svm.true_share - shares_svm.pred_share).abs().max())},
                          "overall_negative_share": overall_neg,
                          "max_abs_share_error": float((shares.true_share - shares.pred_share).abs().max()),
                          "reasons_by_airline": reasons.to_dict("index"), "reason_shares": top_reasons.to_dict(),
                          "queue": queue.to_dict("records"), "queue_precision_95": queue_95})
queue.round(3)

# %%
shares.round(3)

# %% [markdown]
# ## 12. Save results

# %%
RESULTS["runtime_minutes"] = round((time.time() - T0) / 60, 1)
(RESULTS_DIR / "results.json").write_text(json.dumps(r4(RESULTS), indent=1, default=str, allow_nan=False))
cv_table.drop(columns="folds").to_csv(RESULTS_DIR / "cv_results.csv", index=False)
test_table.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
per_class.to_csv(RESULTS_DIR / "test_per_class.csv", index=False)
ablation.to_csv(RESULTS_DIR / "preprocessing_ablation.csv", index=False)
comparisons.to_csv(RESULTS_DIR / "model_comparisons.csv", index=False)
pd.DataFrame({"tweet_id": test.tweet_id, "true": y_test, **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(
    RESULTS_DIR / "test_predictions_all_models.csv", index=False)
print(f"Saved results to results/; total runtime {RESULTS['runtime_minutes']} minutes")
