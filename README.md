# Sentiment Analysis for Customer Feedback: US Airline Tweets

Code, data and results for a three-class sentiment study (negative / neutral / positive) of customer tweets
to six US airlines (Twitter US Airline Sentiment, February 2015). The study compares TF-IDF models (Naive
Bayes, logistic regression, linear SVM, LSA + logistic regression), frozen sentence embeddings with logistic
regression, and a fine-tuned DistilBERT transformer under one evaluation design, and discusses what the
results mean for an airline's customer-care team.

Written for Case Study Part 1 of *Statistics for AI* (PhDAI-730). The accompanying research paper is submitted
separately; every number it reports is produced by this repository and saved in `results/results.json`.

<!-- RESULTS-TABLE -->

## Quick start (reproduce everything)

Requirements: **Python 3.12**, about 3 GB of free disk space (PyTorch and two pretrained models), internet
access on the first run (to download the pretrained models and NLTK word lists). No GPU is needed.

```bash
git clone https://github.com/tpattabhi/airline-sentiment-analysis.git
cd airline-sentiment-analysis

python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # exact versions; requirements-lock.txt pins every dependency

pytest                                 # 18 unit tests (preprocessing, leakage, metrics): about 10 s

# Main analysis: runs every step and rewrites results/ and figures/ (about 20-40 min on a laptop CPU)
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/sentiment_analysis.ipynb
```

The notebook in the repository is already executed, so all outputs and figures can be read on GitHub without
running anything.

**Optional: retrain DistilBERT** (about 1.5-3 hours on a laptop CPU; minutes on a GPU-less cloud VM with many
cores). The notebook reads DistilBERT's saved outputs from `results/distilbert/`, so this step is not needed to
run the notebook. To reproduce them:

```bash
python scripts/finetune_distilbert.py --quick   # 2-minute smoke test on 600 tweets; writes nothing
python scripts/finetune_distilbert.py           # full run; overwrites results/distilbert/
```

then re-run the notebook. The script fixes every random seed and uses deterministic algorithms, so the run is
repeatable on the same hardware and library versions; on different hardware, floating-point differences may
change a handful of DistilBERT predictions (and therefore the third decimal of its metrics). The classical
models are exactly reproducible.

Useful settings: `N_JOBS=2 jupyter nbconvert ...` limits parallel cross-validation fits on machines with little
memory (default: all cores).

## What the analysis does

| Step | Where | Notes |
|---|---|---|
| Data loading and audit | `src/sentiment/data.py`, notebook §2 | SHA-256 check; one row per tweet; every raw row accounted for (14,640 → 14,467); airline column corrected ("Delta" rows are @JetBlue tweets) |
| Train/test split | `data.make_splits` | Stratified 80/20, grouped so identical texts never straddle the split; 5 fixed CV folds inside the training set |
| Preprocessing | `src/sentiment/preprocess.py`, notebook §3 | Tokenization, lower-casing, URL/mention masking, punctuation and stop-word removal, lemmatization, **negation handling** (contractions expanded, negations kept, `NOT_` scope marking); each step tested by cross-validation |
| Feature extraction | `src/sentiment/features.py`, notebook §4 | Word and character TF-IDF; frozen `all-MiniLM-L6-v2` sentence embeddings; LSA (truncated SVD) view of the feature space |
| Model training | `src/sentiment/models.py`, notebook §5 | `GridSearchCV` over the same 5 folds, scored by macro-F1; every learned transformation inside a `Pipeline` (refit per fold) |
| Transformer | `scripts/finetune_distilbert.py` | DistilBERT fine-tuned with AdamW; epochs chosen on a validation fold; refit on the full training set |
| Evaluation | `src/sentiment/evaluate.py`, notebook §6-7 | Accuracy, per-class precision/recall/F1, macro-F1, confusion matrices, ROC curves; bootstrap CIs, paired bootstrap and McNemar tests |
| Interpretation | notebook §8-11 | Training curves, coefficients, negation analysis, error analysis, robustness checks, business analysis |

**Leakage controls.** The test set (2,894 tweets) is used once, after all choices were made on the training set.
TF-IDF vocabularies and IDF weights, SVD components and classifier weights are fitted only on training folds
(`tests/test_pipeline.py::test_no_leakage_vocabulary_fitted_on_training_fold_only` checks this). The tweet-level
cleaning and the pretrained embedding model learn nothing from the data.

## Repository layout

```
data/Tweets.csv                   the dataset (CC BY-NC-SA 4.0; see data/README.md)
src/sentiment/                    library code used by the notebook and the script
    config.py                     paths, seed (2026), label order
    data.py                       loading, checksum, de-duplication, row accounting, splits
    preprocess.py                 normalization, tokenization, stop words, lemmatization, negation marking
    features.py                   TF-IDF builders, sentence-embedding transformer (with cache)
    models.py                     model pipelines and hyperparameter grids
    evaluate.py                   metrics, bootstrap CIs, paired tests
    plots.py                      figure functions
notebooks/sentiment_analysis.ipynb   main analysis (executed; outputs included)
notebooks/sentiment_analysis.py      the same notebook as a plain script (jupytext "percent" format)
scripts/finetune_distilbert.py    DistilBERT fine-tuning (optional rerun)
results/                          results.json (every number in the paper), CSV tables, predictions
results/distilbert/               DistilBERT summary, training history and test predictions
figures/                          PNG figures used in the paper
tests/                            pytest unit tests
requirements.txt                  direct dependencies (pinned); requirements-lock.txt: full environment
```

`notebooks/sentiment_analysis.py` and the `.ipynb` are kept in sync with
`jupytext --sync notebooks/sentiment_analysis.ipynb`.

## Where each result in the paper comes from

<!-- PAPER-MAP -->

## Data and licenses

- Data: *Twitter US Airline Sentiment*, Figure Eight (CrowdFlower), via Kaggle
  (<https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment>), CC BY-NC-SA 4.0; redistributed
  unchanged for non-commercial academic use. Details and the checksum: `data/README.md`.
- Pretrained models (downloaded automatically from the Hugging Face Hub on first use):
  `distilbert-base-uncased` (Apache-2.0) and `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0).
- Code: MIT License (`LICENSE`).

## Environment used for the reported results

macOS 15.7 on an Intel Core i5-8257U (4 cores, 8 threads, 1.4 GHz), 8 GB RAM, no GPU, Python 3.12.13, packages as in `requirements-lock.txt`.
PyTorch 2.2.2 is pinned because it is the last version with Intel-Mac builds; it requires NumPy 1.x, which in
turn fixes transformers to the 4.x series.
